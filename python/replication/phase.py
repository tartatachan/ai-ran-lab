"""Rebuild the temporal phase gate from paired adaptive and predictive decodes."""
from pathlib import Path
import ctypes as ct
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from waveform import check
from native import Span
from .channel import Taps, profile, modulate, power, configure
from .bank import read, save

SPEC = read(Path(__file__).with_name('phase.json'))
PARAMS=12*8*3+12+4*72+4
PACK=PARAMS+2


def trajectory(grant,p,cfg,seed):
    tx=grant.tx
    pilot=grant.coeff[:144].view("<c8").conj()*2
    n = cfg["shard"]
    scene,codes = profile(p,cfg,seed)
    paths = Taps(p,scene,seed)
    bits = np.random.default_rng([seed,3]).integers(2,size=(n,256),dtype=np.uint8)
    thermal = np.random.default_rng([seed,4])
    jammer = np.random.default_rng([seed,5])
    def noise(generator,shape):
        r,s = generator.standard_normal((2,*shape))
        return (r+1j*s)*np.sqrt(power(p["snr_db"])/2)
    iq = np.empty((n,2196),"<c8")
    channel = np.empty((n,3,144),"<c8")
    with torch.inference_mode():
        for start in range(0,n,64):
            grid = tx(torch.from_numpy(bits[start:start+64,None]).float())[:,0,0].numpy()
            check(grid.shape[1:]==(4,144) and np.allclose(grid[:,0,::2],pilot)
                  and not grid[:,0,1::2].any(), "unexpected DM-RS allocation")
            for i,g in enumerate(grid,start):
                z,channel[i] = paths.apply(i,modulate(g))
                jam = noise(jammer,(4,144))*np.sqrt(scene[i,2:].repeat(12))
                iq[i] = z + modulate(jam) + noise(thermal,(2196,))
    check(np.isfinite(iq).all() and np.isfinite(channel).all(),"non-finite waveform")
    return iq,bits,channel,scene,codes


def features(trace,h,shard):
    # S5 predict telemetry and S5 unrotated adapt estimate. One trace per seed.
    n=len(h)
    check(n%shard==0 and trace.shape==(n,26) and h.shape==(n,432),"feature dimensions")
    a=trace[:,25].astype(float)
    w=trace[:,12:24].astype(float)
    mag=np.mean(np.abs(h[:,:144].astype(complex))**2,axis=1)
    change=np.mean(abs(w-np.roll(w,1,axis=0)),axis=1)
    trend=np.cos(a-np.roll(a,1))
    change[::shard]=trend[::shard]=0.
    return np.stack([trace[:,24],np.sin(a),np.cos(a),abs(a)/np.pi,
                     1-w.mean(axis=1),change,mag/(1+mag),trend],axis=1).astype(np.float32)


def targets(truth,angle,ok,cfg):
    """Offline: normalized extrapolation error from first to third data symbol."""
    check(truth.shape==(len(angle),3,144) and ok.shape==(len(angle),2),"label shape")
    a=truth[:,0].astype(complex)
    b=truth[:,2].astype(complex)
    rotation=np.exp(1j*(1096/7680)*angle.astype(float))
    err=(abs(b-rotation[:,None]*a)**2).sum(axis=1)/np.maximum(1e-12,(abs(b)**2).sum(axis=1))
    delta=ok[:,1].astype(int)-ok[:,0].astype(int)
    return (err<cfg["predictable_error"]).astype(np.float32), delta.astype(np.int64),err


def windows(x,shard):
    check(shard>0 and len(x)%shard==0 and x.shape==(len(x),8),"invalid window input")
    padded=np.pad(x.reshape(-1,shard,8),((0,0),(7,0),(0,0)))
    # [number of trajectories, time, features, lags] for Conv1d.
    return np.lib.stride_tricks.sliding_window_view(padded,8,axis=1).reshape(-1,8,8).copy()


def model():
    return nn.Sequential(nn.Conv1d(8,12,3),nn.ReLU(),nn.Flatten(),nn.Linear(72,4))


def pack(net,q,g):
    return np.concatenate([*(x.detach().numpy().reshape(-1) for x in net.parameters()),
                           np.asarray([q,g],np.float32)]).astype("<f4")


def load(weights):
    check(weights.dtype==np.float32 and weights.shape==(PACK,) and np.isfinite(weights).all()
          and 0<=weights[-2]<=1 and 0<=weights[-1]<=1,"invalid inference model")
    net=model()
    start=0
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.tensor(weights[start:start+p.numel()]).reshape(p.shape))
            start+=p.numel()
    check(start==PARAMS,"parameter mismatch")
    return net.eval()


@torch.inference_mode()
def predict(net,win):
    out=net(win)
    quality=torch.sigmoid(out[:,0])
    # Undo the 8:1:8 class weights before forming the decision score.
    p=torch.softmax(out[:,1:]-torch.log(torch.tensor([8.,1.,8.])),dim=1)
    return quality.numpy(),p.numpy()


def count(mask,delta):
    gain=int(np.count_nonzero(mask&(delta==1)))
    loss=int(np.count_nonzero(mask&(delta==-1)))
    return dict(active=int(mask.sum()),gain=gain,loss=loss,net=gain-loss,utility=gain-2*loss)


def rank(result):
    return result["utility"],-result["loss"],-result["active"]


def fit_one(train,valid,spec,seed):
    torch.manual_seed(seed)
    net=model()
    opt=torch.optim.Adam(net.parameters(),lr=spec["lr"])
    x,y,z,_=train
    epochs=[]
    for _ in range(spec["epochs"]):
        order=torch.randperm(len(x))
        losses=torch.zeros(2)
        for idx in order.split(spec["batch"]):
            out=net(x[idx])
            a=F.binary_cross_entropy_with_logits(out[:,0],y[idx])
            b=F.cross_entropy(out[:,1:],z[idx],weight=torch.tensor([8.,1.,8.]))
            opt.zero_grad(set_to_none=True)
            (.25*a+b).backward()
            opt.step()
            losses+=torch.stack([a.detach(),b.detach()])*len(idx)
        epochs.append((losses/len(x)).tolist())
    xv,yv,zv,f=valid
    q,p=predict(net.eval(),xv)
    gain=p[:,2]-spec["cost_loss"]*p[:,0]
    delta=zv.numpy()-1
    rows=[]
    for tq in spec["prob"]:
        for tg in spec["margin"]:
            active=(f[:,3]>0)&(q>=tq)&(gain>=tg)
            rows.append(dict(seed=seed,q=tq,g=tg,**count(active,delta)))
    winner=max(rows,key=rank)
    packed=pack(net,winner["q"],winner["g"])
    q2,p2=predict(load(packed),xv)
    check(np.array_equal(q,q2) and np.array_equal(p,p2),"export drift")
    return packed,dict(best=winner,grid=rows,losses=epochs,
        quality_brier=float(np.mean((q-yv.numpy())**2)),
        event_brier=float(np.mean(np.sum((p-np.eye(3)[zv.numpy()])**2,axis=1))))


def collect(g, key, count):
    check(key in ('train', 'valid'), "phase labels require a development split")
    cfg = dict(dataset=key, length=100, ramp=10, shard=1200)
    start = 211001 if key == "train" else 212001
    lib = ct.CDLL(str(Path(__file__).resolve().parents[2]/"build/replication.so"))
    fn = lib.phase_pairs
    fn.argtypes = [ct.POINTER(Span), ct.c_size_t]
    fn.restype = ct.c_int
    labels = []
    for seed in range(start, start+count):
        iq, bits, h, _, _ = trajectory(g, SPEC, cfg, seed)
        traces = np.zeros((2, 1200, 890), '<f4')
        out = np.zeros((2, 1200, 33), 'u1')
        arrays = (g.coeff, g.ptr, g.col, g.mapping, iq, traces, out)
        v = (Span*len(arrays))(*(Span(a.ctypes.data, a.nbytes) for a in arrays))
        status = fn(v, len(v))
        check(status == 0, f"phase probe failed {status}")
        ok = ((out[:, :, 0] == 1) &
              (out[:, :, 1:] == np.packbits(bits, axis=1)[None, :, :]).all(-1)).T
        a,b = traces
        x = features(b[:,864:], a[:,:864].view(np.complex64), 1200)
        q, gain, _ = targets(h, b[:,-1], ok, SPEC["train"])
        labels.append((x, q, gain))
        if len(labels)%8 == 0:
            print("Phase labels", key, len(labels), flush=True)
    return tuple(np.concatenate(v) for v in zip(*labels))


def fit(g, root, quick=False):
    configure()
    def data(key, size):
        x,q,gain = collect(g, key, size)
        np.savez(root / f"phase-{key}.npz", x=x, quality=q, gain=gain)
        return (torch.from_numpy(windows(x,1200)),torch.from_numpy(q),
                torch.from_numpy(gain+1),x)
    train = data("train", 2 if quick else 40)
    valid = data("valid", 1 if quick else 8)
    spec = SPEC["train"]
    results = [fit_one(train,valid,spec,seed) for seed in spec["seeds"]]
    m, details = max(results, key=lambda a: rank(a[1]["best"]))
    save(root/"phase-fit.json", dict(selected=details["best"], trials=[d["best"] for _,d in results]))
    return m
