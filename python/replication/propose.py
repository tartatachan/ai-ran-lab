"""Fit one shared 16-12-3 correction network before admission training."""
import numpy as np
from waveform import check
from . import bank, replay

W=276


def train(x,y,mask,seed,front):
    check(len(x)>0 and x.shape==(len(y),16) and y.shape==mask.shape==(len(x),3)
          and (y<=mask).all() and np.isfinite(x).all() and (y.sum(0)>0).all(),'training shapes')
    x=x.astype(float)
    mu=x.mean(0)
    inv=1./np.maximum(.001,x.std(0))
    if front:
        inv[12:]=0.
        mu[12:]=0.
    z=np.clip((x-mu)*inv,-5.,5.)
    rng=np.random.default_rng(seed)
    prob=(1+y.sum(0))/(mask.sum(0)+2)
    params=[rng.normal(0,.22,(16,12)),np.zeros(12),rng.normal(0,.15,(12,3)),np.log(prob/(1.-prob))]
    if front: params[0][12:]=0
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    # Fixed epoch count, same optimizer and forward operator for both feature sets.
    for t in range(1,241):
        a,b,c,d=params
        h=np.tanh(z@a+b)
        logit=h@c+d
        g=(1./(1.+np.exp(-np.clip(logit,-35.,35.)))-y)*mask/len(x)
        delta=(g@c.T)*(1.-h*h)
        gradients=[z.T@delta+.00045*a,delta.sum(0),h.T@g+.00045*c,g.sum(0)]
        for j,grad in enumerate(gradients):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            params[j]-=.015*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1.e-8)
    w=np.concatenate([mu,inv,*[a.ravel() for a in params],[0.]]).astype('<f4')
    check(w.shape==(W,) and np.isfinite(w).all(),'weights')
    return w


def predict(x,available,policy,w):
    if policy=='Rule':
        prior=available[:,0]&(x[:,1]>np.float32(.8))
        return np.where(prior,1,np.where(x[:,3]>=1.,2,3)), -x[:,12]-np.float32(.01)*x[:,9]
    z=np.clip((x-w[:16])*w[16:32],-5.,5.)
    h=np.tanh(z@w[32:224].reshape(16,12)+w[224:236])
    logits=h@w[236:272].reshape(12,3)+w[272:275]
    logits=np.where(available,logits,-1.e30)
    return logits.argmax(1)+1,logits.max(1)


def freeze_cutoff(score,count):
    check(0<count<len(score) and np.isfinite(score).all(),'bad threshold request')
    ranking=np.sort(score)[::-1]
    return np.float32((float(ranking[count-1])+float(ranking[count]))*.5)


def interventions(root, g, gate, key, traces):
    iq = replay.samples(root, key, traces)
    with np.load(bank.folder(root,key)/"truth.npz",allow_pickle=False) as f:
        tb = f["tb"]
    trials = {k: replay.run(iq,g,gate,mode=k)[:2] for k in ("prior","undo","scale","hp")}
    r,e = trials["prior"]
    mask = (r["status"]==0) & (e["primary"]==0)
    valid, labels = [], []
    for a,b in trials.values():
        check(np.array_equal(b["primary"],e["primary"]) and np.array_equal(a["status"],r["status"]),
              "different primary path")
        valid.append(b["action"][mask]>0)
        labels.append(((a["crc"]==1)&(a["payload"]==tb).all(axis=1))[mask])
    hp = valid.pop()
    check(np.array_equal(labels.pop(),hp & labels[0]), "inconsistent prior branch")
    return e["x"][mask], np.column_stack(labels), np.column_stack(valid), int(hp.sum())


def fit(root,g,gate,traces):
    a,b,v = [interventions(root,g,gate,key,traces) for key in bank.PROPOSAL]
    x,y,enabled = [np.concatenate([p,q]) for p,q in zip(a[:3],b[:3])]
    w=train(x,y,enabled,435001,False)
    _,score=predict(v[0],v[2],"Full",w)
    w[-1]=freeze_cutoff(score,v[3])
    print("Proposal training failures",len(x),"rescues",y.sum(0),"validation quota",v[3],flush=True)
    return w
