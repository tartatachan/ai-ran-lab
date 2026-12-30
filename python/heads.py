"""3C admission, Chase recovery and displacement heads with a common table baseline."""
import numpy as np

from waveform import check


def buckets(x):
    return np.minimum(3,(4*x[:,15]).astype(int))*5+np.searchsorted(
        np.array([.02,.06,.15,.4],np.float32),x[:,2],side="right")


def train(x,y,opt,k):
    check(x.shape==(len(y),16) and np.isfinite(x).all() and np.all((0<=y)&(y<=1)) and len(y)>0,"labels")
    # Same rows for the table and 16x12x1 network. Fractional BCE for losses per new TB.
    idx=buckets(x)
    table=(np.bincount(idx,y,minlength=20)+8*y.mean())/(np.bincount(idx,minlength=20)+8)
    mu=x.mean(0)
    inv=1/np.maximum(x.std(0),.001)
    z=np.clip((x-mu)*inv,-5,5)
    rng=np.random.default_rng(opt["fit_seed"]+k)
    prior=np.clip(y.mean(),.001,.999)
    args=[rng.normal(0,.12,(16,12)),np.zeros(12),rng.normal(0,.05,12),
          np.array([np.log(prior/(1-prior))])]
    m=[np.zeros_like(v) for v in args]
    v=[np.zeros_like(a) for a in args]
    for t in range(1,opt["epochs"]+1):
        a,b,c,d=args
        h=np.tanh(z@a+b)
        dy=(1/(1+np.exp(-np.clip(h@c+d,-35,35)))-y)/len(y)
        back=dy[:,None]*c*(1-h*h)
        grads=(z.T@back+opt["decay"]*a,back.sum(0),h.T@dy+opt["decay"]*c,dy.sum(keepdims=True))
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            args[j]-=opt["step"]*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return np.concatenate([table,mu,inv,*(a.ravel() for a in args)]).astype("<f4")


def predict(x,w,table):
    if table:
        return w[buckets(x)]
    w=w[20:].astype(float)
    z=np.clip((x-w[:16])*w[16:32],-5,5)
    h=np.tanh(z@w[32:224].reshape(16,12)+w[224:236])
    return (1/(1+np.exp(-np.clip(h@w[236:248]+w[248],-35,35)))).astype("<f4")
