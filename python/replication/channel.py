"""Continuous single-user fading, interference, sampling drift and 10 MS/s ADC."""
from functools import lru_cache
from hashlib import sha256
import numpy as np
import torch
from scipy.signal import resample

from waveform import check, CP, BINS

NFFT = 512
R = 48
RADIO = dict(period_us=1000, fs_hz=7680000, delay_samples=[0,2,5,9,16],
             path_power=[.44,.27,.16,.09,.04], rays=6, jam_rb=4, inr_db=[10,12],
             radio=[("slow",12,20),("mid",180,140),("fast",360,55),("wide",0,360)],
             jam=["clean","band","hop"])
CLOCK = dict(ppm=[0,8,32], wander_ppm=8, cycles=3)
CFO = dict(cfo_hz=[0,1200,4800])


def settings(seed, traces=36):
    return dict(dataset="main", seed=seed, traces=traces, length=27, shard=324,
                count=324*traces, ramp=3)


def configure():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)


def modulate(grid):
    check(grid.shape == (4, 144) and np.isfinite(grid).all(), "bad short grid")
    f = np.zeros((4, NFFT), np.complex128)
    f[:, BINS] = grid
    u = np.fft.ifft(f, axis=1, norm="ortho")
    return np.concatenate([part for y, n in zip(u, CP[:4]) for part in (y[-n:], y)]).astype("<c8")


def power(db):
    x = float(np.float32(10.**(-db/10)))
    check(np.isfinite(x) and x>0, "bad assumed noise")
    return x


class Taps:
    """Absolute phases are integrated in cycles, including the inter-grant gap."""
    def __init__(self,p,scene,seed):
        self.step = p["period_us"]*1e-6
        self.fs = p["fs_hz"]
        self.f = scene[:,:2]
        self.origin = np.vstack((np.zeros(2),np.cumsum(
            .5*(self.f[1:]+self.f[:-1])*self.step,axis=0)))
        rng = np.random.default_rng([seed,2])
        shape = len(p["path_power"]),p["rays"]
        self.mu = np.cos(rng.uniform(0,2*np.pi,shape))
        self.gain = np.sqrt(np.array(p["path_power"])[:,None]/p["rays"])*np.exp(
            2j*np.pi*rng.random(shape))
        self.delay = np.array(p["delay_samples"])
        self.basis = np.exp((-2j*np.pi/512)*self.delay[:,None]*np.arange(-72,72))

    def at(self,i,samples):
        t = np.asarray(samples,dtype=np.float64)[None,:]/self.fs
        f0,f1 = self.f[i:i+2]
        a,b = self.origin[i,:,None] + t*(f0[:,None]+.5*(f1-f0)[:,None]*t/self.step)
        return np.sum(self.gain[:,:,None]*np.exp(2j*np.pi*(
            a+self.mu[:,:,None]*b)),axis=1)

    def apply(self,i,x):
        h = self.at(i,np.arange(len(x)))
        y = np.zeros(x.size,np.complex128)
        for d,path in zip(self.delay,h):
            y[d:] += path[d:]*x[:len(x)-d]
        # Exact diagonal of the time-varying convolution in each FFT window.
        avg = np.stack([h[:,s:s+512].mean(axis=1) for s in (588,1136,1684)])
        return y,avg@self.basis


def profile(p,cfg,seed):
    """Balanced factorial conditions in a random continuous order, never reset at a switch."""
    rng=np.random.default_rng([seed,1])
    n=cfg["length"]
    knots=np.zeros((12*n+1,14))
    codes=np.empty((12*n,2),np.int16)
    old=None
    for i,cell in enumerate(rng.permutation(12)):
        r,b=divmod(int(cell),3)
        _,center,width=p["radio"][r]
        if cfg["dataset"] in ("train","valid"):
            center=max(0.,center+rng.uniform(-25,25))
            width*=rng.uniform(.72,1.28)
        direction=rng.choice([-1,1])
        target=np.zeros((n,14))
        target[:,:2]=direction*center,width
        # Non-overlapping frequency ranges; hopping alternates on, off and moved band.
        low,high=rng.integers(0,3),rng.integers(6,9)
        bands=[low,high] if rng.random()<.5 else [high,low]
        start=0
        part=0
        while b and start<n:
            stop=n if b==1 else min(n,start+int(rng.integers(6,17)))
            if b==1 or part%3!=1:
                rb=bands[0 if part%3==0 else 1]
                db=rng.choice(p["inr_db"])
                if cfg["dataset"] in ("train","valid"):
                    db+=rng.uniform(-2,2)
                target[start:stop,2+rb:2+rb+p["jam_rb"]]=10**(db/10)
            part+=1
            start=stop
        if old is not None:
            alpha=np.minimum(np.arange(n)/cfg["ramp"],1.)[:,None]
            target=old+alpha*(target-old)
        knots[i*n:(i+1)*n]=target
        codes[i*n:(i+1)*n]=r,b
        old=target[-1].copy()
    knots[-1]=old
    return knots,codes


def timing(c,j):
    """Return continuous start in ADC samples and instantaneous excess tick rate."""
    plan=CLOCK
    n=c["shard"]
    rep,cell=divmod(j,9)
    kind=cell//3
    base=plan["ppm"][kind]*(-1 if (rep//2)%2 else 1)
    amp=plan["wander_ppm"] if kind==2 else 0.
    omega=2*np.pi*plan["cycles"]/n
    rng=np.random.default_rng([c["seed"]+j,6])
    phase=rng.uniform(-np.pi,np.pi)
    origin=int(rng.integers(52,77))-.5*7680e-6*n*base
    t=np.arange(n)
    offset=origin+7680e-6*(base*t+amp*(np.sin(omega*t+phase)-np.sin(phase))/omega)
    rate=base+amp*np.cos(omega*t+phase)
    check(offset.min()>4 and offset.max()<124,"clock outside window")
    return kind,offset,rate


@lru_cache(maxsize=1)
def kernel():
    # 24 taps and 4096 fractional phases. Transmitter interpolation is independent
    # of the receiver's symbol-domain correction. Do not filter receiver noise.
    z=np.arange(-11,13)[None,:]-np.arange(4097)[:,None]/4096.
    w=np.sinc(z)*np.sinc(z/12)
    return w/w.sum(axis=1,keepdims=True)


def sample_burst(burst,origin,ppm):
    # Reuse the transmit interpolator, evaluated at 20 MS/s in 7.68 MHz units.
    coord=(np.arange(6052)*(96/250)-origin)/(1+1.e-6*ppm)
    left=np.floor(coord).astype(np.int32)
    phase=np.rint((coord-left)*4096).astype(np.int32)
    samples=np.lib.stride_tricks.sliding_window_view(np.pad(burst,160),24)
    return np.einsum("jk,jk->j",samples[left+149],kernel()[phase])


def adc_views(common):
    """Both ADCs integrate the same noise PSD. Guards absorb periodic FFT boundaries."""
    check(common.ndim==2 and common.shape[1]==20000 and len(common)>4,"common rate")
    direct=resample(common.ravel(),len(common)*7680)[15360:-15360].astype("<c8")
    ten=resample(common.ravel(),len(common)*10000)[20000-R:-20000+R].astype("<c8")
    return direct,ten


def synthesize(g,p,r,c,j):
    tx=g.tx
    pilot=g.coeff[:144].view("<c8").conj()*2
    seed=c["seed"]+j
    n=c["shard"]
    scene,codes=profile(r,c,seed)
    paths=Taps(r,scene,seed)
    kind,loc,ppm=timing(c,j)
    freq=p["cfo_hz"][j%3]*(-1 if (j//9)%2 else 1)
    bits=np.random.default_rng([seed,3]).integers(2,size=(n,256),dtype=np.uint8)
    def white(key,shape,scale):
        x=np.random.default_rng([seed,key]).standard_normal((*shape,2),dtype=np.float32)
        return x.view(np.complex64)[...,0]*np.float32(np.sqrt(power(r["snr_db"])*scale/2))
    x=white(4,(n+4,20000),250/96)
    jammer=white(5,(n,4,144),1)*np.sqrt(scene[:-1,None,2:].repeat(12,axis=2))
    with torch.inference_mode():
        for first in range(0,n,64):
            grid=tx(torch.from_numpy(bits[first:first+64,None]).float())[:,0,0].numpy()
            check(np.allclose(grid[:,0,::2],pilot) and not grid[:,0,1::2].any(),"grant")
            for i,g in enumerate(grid,first):
                burst=np.zeros(2196+max(paths.delay),np.complex128)
                if c["dataset"]!="blank":
                    y=modulate(g)
                    h=paths.at(i,loc[i]+np.arange(len(burst))*(1+ppm[i]*1e-6))
                    for a,tap in zip(paths.delay,h):
                        burst[a:a+len(y)]+=tap[a:a+len(y)]*y
                burst[:2196]+=modulate(jammer[i])
                y=sample_burst(burst,loc[i],ppm[i])
                x[i+2,:len(y)]+=y
    if freq:
        step=2j*np.pi*freq/20000000
        x*=np.exp(step*np.arange(20000))[None,:]
        x*=np.exp(step*20000*(np.arange(n+4)-2))[:,None]
    d,h=adc_views(x)
    truth=dict(start=np.rint(loc).astype(np.int32),exact=loc,ppm=ppm,clock=np.full(n,kind,np.int32),
               cfo=np.full(n,freq,np.int32),scene=scene[:-1],codes=codes,tb=np.packbits(bits,axis=1),
               lost=np.empty(0,np.int64),seed=np.full(n,seed))
    return d,h,truth,sha256(x).hexdigest()
