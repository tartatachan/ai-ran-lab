"""Fit table, quadratic and MLP admission scores on observed training failures."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from waveform import check

TRAIN_SEED = 731
F=26
SIZE=1024
# Common flattened score format [kind,cut,mean(26),inv_scale(26),parameters...].
# 0 human rule, 1 lookup, 2 linear, 3 second order, 4 MLP, 5 existing MLP.
J,K=np.triu_indices(F)


def transform(x,m):
    return np.clip((x.astype(float)-m[2:28])*m[28:54],-5.,5.)


def scores(x,m):
    u=transform(x,m)
    k=int(m[0]);a=m[54:].astype(float)
    if k==0:return x.astype(float)@a[:26]
    if k==1:
        # One pair of measurements per correction type. A pair can be shared.
        act=x[:,16:20].argmax(1)
        out=np.zeros(len(x))
        for j in range(4):
            ii=act==j
            cell=a[j*80:j*80+80]
            left,right=cell[:2].astype(int)
            key=8*np.searchsorted(cell[2:9],x[ii,left],'right')+np.searchsorted(cell[9:16],x[ii,right],'right')
            out[ii]=cell[16+key]
        return out
    if k in (2,3):
        y=a[0]+u@a[1:27]
        if k==3:y+=(u[:,J]*u[:,K])@a[27:27+len(J)]
        return y
    width=int(a[0]);start=1+F*width
    hidden=np.tanh(u@a[1:start].reshape(F,width)+a[start:start+width])
    heads=int(a[start+width]);b=start+width+1
    result=hidden@a[b:b+width*heads].reshape(width,heads)+a[b+width*heads:b+width*heads+heads]
    return result[:,0] if heads==1 else (result*x[:,16:20]).sum(1)


def weights(x):
    v=np.zeros(SIZE,dtype='<f4')
    v[2:28]=x.astype(float).mean(0)
    v[28:54]=1/np.maximum(.001,x.astype(float).std(0))
    return v


def tabulate(x,y,group,m,conditional):
    # Cross-fitted squared probability loss chooses the two dimensions. One stream
    # stays in one fold across all SNRs. No random split of neighboring packets.
    m=m.copy();m[0]=1
    for act in range(4):
        mask=x[:,16+act]==1 if conditional else np.ones(len(y),bool)
        a=x[mask];b=y[mask].astype(float)
        folds=(group[mask]-1)%3
        edges=np.quantile(a,np.arange(1,8)/8,axis=0).astype('<f4').T
        keys=np.array([np.searchsorted(e,a[:,j],'right') for j,e in enumerate(edges)])
        best=None
        for i,j in zip(J,K):
            if i==j:continue
            key=8*keys[i]+keys[j]
            n=np.bincount(64*folds+key,minlength=192).reshape(3,64)
            successes=np.bincount(64*folds+key,b,minlength=192).reshape(3,64)
            count=n.sum(0);hits=successes.sum(0)
            mu=(b.sum()-successes.sum(1))/(len(b)-n.sum(1))
            prob=(hits-successes+8*mu[:,None])/(count-n+8)
            err=float((n*prob**2-2*successes*prob+successes).sum())
            if best is None or err<best[0]:
                best=(err,np.r_[i,j,edges[i],edges[j],(hits+8*b.mean())/(count+8)])
        m[54+act*80:134+act*80]=best[1]
        if not conditional:
            m[54:374]=np.tile(best[1],4)
            break
    return m


def glm(z,y,m,quad,ridge):
    design=np.c_[np.ones(len(z)),z,z[:,J]*z[:,K]] if quad else np.c_[np.ones(len(z)),z]
    def loss(w):
        pred=design@w
        return (np.logaddexp(0,pred)-y*pred).sum()+.5*ridge*(w[1:]@w[1:]),design.T@(expit(pred)-y)+ridge*np.r_[0.,w[1:]]
    result=minimize(loss,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':3000,'ftol':1e-9})
    check(result.success,str(result.message))
    v=m.copy();v[0]=3 if quad else 2
    v[54:54+len(result.x)]=result.x
    return v


def neural(z,x,y,m,heads,seed=TRAIN_SEED):
    # A shared tanh representation with either one output or one logit per proposed action.
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed+heads)
    width=24
    net=torch.nn.Sequential(torch.nn.Linear(F,width),torch.nn.Tanh(),torch.nn.Linear(width,heads))
    tx=torch.from_numpy(z.astype('<f4'));ty=torch.from_numpy(y.astype('<f4'))
    mask=torch.from_numpy(x[:,16:20].copy()) if heads==4 else torch.ones((len(x),1))
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.012)
    with torch.no_grad():net[2].bias.fill_(-3.6)
    for epoch in range(40):
        for ix in torch.randperm(len(tx)).split(1024):
            opt.zero_grad()
            logits=(net(tx[ix])*mask[ix]).sum(1)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,ty[ix])
            loss.backward()
            opt.step()
        if epoch+1 in (12,24,40):
            a,b,c,d=(t.detach().numpy() for t in net.parameters())
            p=np.r_[width,a.T.ravel(),b,heads,c.T.ravel(),d]
            w=m.copy();w[0]=4;w[54:54+len(p)]=p
            yield f'h{heads}-e{epoch+1}',w


def fit_scorers(x, y, groups, calibration):
    """Train on separate streams and set a score cutoff using only calibration features."""
    check(x.shape == (len(y), F) and y.shape == groups.shape and
          calibration.ndim == 2 and calibration.shape[1] == F and len(calibration)
          and np.isfinite(x).all() and np.isfinite(calibration).all(),
          "expected nonempty, finite failure features")
    check(set(np.unique(y)) == {0, 1} and set(np.unique((groups-1) % 3)) == {0, 1, 2},
          "need both rescue outcomes and all three stream folds")
    m = weights(x)
    z = transform(x, m)
    models = {
        "table": tabulate(x, y, groups, m, False),
        "quadratic": glm(z, y, m, True, 1.0),
        "mlp": list(neural(z, x, y, m, 1))[-1][1],
    }
    for w in models.values():
        w[1] = np.quantile(scores(calibration, w), .88)
    return models
