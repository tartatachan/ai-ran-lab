"""Paired whole-trajectory statistics, in units of original packets per run."""
from itertools import product
import numpy as np
from .order import PLAN as P


def weights(seed_count):
    rng=np.random.default_rng(P['rng'])
    w=np.zeros((P['bootstrap'],seed_count*36))
    for i in range(seed_count):
        for j in range(9):
            w[:,i*36+j:(i+1)*36:9]=rng.multinomial(4,[.25]*4,len(w))
    return w


def cases(mode):
    return list(product(P['snr'],P['cpu'],P['rounds'] if mode=='host' else [0]))


def selections(mode):
    jobs=cases(mode)
    def indices(db=None,load=None,r=None):
        return [i for i,q in enumerate(jobs)
                if all(x is None or x==y for x,y in zip((db,load,r),q))]
    all_ix=indices()
    yield 'all',all_ix,None,None
    for i,s in enumerate(P['seeds']):
        yield str(s),all_ix,None,i
    for db in P['snr']:
        yield str(db),indices(db=db),None,None
    for l in P['cpu']:
        yield l,indices(load=l),None,None
    if mode=='host':
        for r in P['rounds']:
            yield 'round'+str(r),indices(r=r),None,None
    for i,k in enumerate(P['radio']):
        yield k,all_ix,tuple(range(i*3,i*3+3)),None
    for j,k in enumerate(P['jam']):
        yield k,all_ix,tuple(range(j,12,3)),None
    for cell,(a,b) in enumerate(product(P['radio'],P['jam'])):
        yield a+'-'+b,all_ix,(cell,),None
    for db,l in product(P['snr'],P['cpu']):
        for cell,(a,b) in enumerate(product(P['radio'],P['jam'])):
            yield f'{db}-{a}-{b}-{l}',indices(db,l),(cell,),None


def common_prefix(a,b):
    k=np.minimum(a.sum(-1),b.sum(-1))[...,None]
    x=a&(a.cumsum(-1)<=k)
    y=b&(b.cumsum(-1)<=k)
    if not np.array_equal(x.sum(-1),y.sum(-1)):
        raise ValueError('unbalanced prefix')
    return x,y


def sensitivity(runs):
    """Exact matched repetition choices by convolution. No assumption of iid episodes."""
    counts={0:1}
    for a,b in np.asarray(runs).reshape(-1,2):
        new={}
        for subtotal,number in counts.items():
            for change in (int(a),int(b)):
                key=change+subtotal
                new[key]=new.get(key,0)+number
        counts=new
    return dict(minimum=min(counts),maximum=max(counts),combinations=sum(counts.values()),
                positive=sum(n for k,n in counts.items() if k>0),tie=counts.get(0,0),
                negative=sum(n for k,n in counts.items() if k<0))


def metric(v,m):
    n=int(m.sum())
    val=int(v['valid'][m].sum())
    passed=int(v['passed'][m].sum())
    good=int(v['good'][m].sum())
    on=int(v['on'][m].sum())
    rescue=int((v['on'][m]&v['fail'][m]).sum())
    elapsed=v['elapsed'][m]/1000
    p95,p99=np.quantile(elapsed,[.95,.99],method='inverted_cdf')
    late=int(v['timedout'][m].sum())
    return dict(packets=n,valid=val,correct=good,undetected=passed-good,
                on=on,rescued_on=rescue,initial_on=on-rescue,late_correct=good-on,
                fail=int(v['fail'][m].sum()),retries=int(v['take'][m].sum()),
                saved=int((v['take'][m]&v['good'][m]).sum()),
                bler_pct=100*(val-passed)/val,mean_us=float(elapsed.mean()),p95_us=p95,p99_us=p99,
                timeouts=late,timeout_pct=100*late/n,kbps=256*on/n,
                charge_ms=v['charge'][m].sum()/1e6,low_us=v['balance'][m].min()/1e3)


def compare(x,y,m,w,diagnostic=False):
    # m indexes the same arrivals in both arms. Never re-pair by completion order.
    pos=m&x['on']&~y['on']
    neg=m&y['on']&~x['on']
    d=pos.astype('i1')-neg
    runs=d.shape[0]*d.shape[1]
    per_run=d.sum(axis=(-2,-1))
    trace=d.sum(axis=(1,3))
    batches=per_run.sum(1)
    def interval(t):
        return np.percentile(w@t.ravel()/runs,[2.5,97.5])
    lo,hi=interval(trace)
    sub=(d*x['fail']).sum(axis=(1,3))
    rescue_lo,rescue_hi=interval(sub)
    first_lo,first_hi=interval(trace-sub)
    p=dict(runs=runs,packets=int(m.sum()),won=int(pos.sum()),lost=int(neg.sum()),
           total=int(batches.sum()),mean=batches.sum()/runs,lo=lo,hi=hi,
           rescue=int(sub.sum()),rescue_lo=rescue_lo,rescue_hi=rescue_hi,
           first=int((trace-sub).sum()),first_lo=first_lo,first_hi=first_hi,
           up=int((per_run>0).sum()),flat=int((per_run==0).sum()),down=int((per_run<0).sum()),
           by_batch=' '.join(map(str,batches)),by_run=' '.join(map(str,per_run.ravel())),
           trace_delta=' '.join(map(str,trace.ravel())),
           rescue_trace=' '.join(map(str,sub.ravel())))
    if diagnostic:
        # Same fixed-clock credit but potentially different numbers of retries.
        # Only an offline comparison: within each trajectory keep the first min(K1,K2).
        a,b=common_prefix(x['take'],y['take'])
        t=((a&x['on']).astype('i1')-(b&y['on'])).sum(axis=(1,3))
        l,h=interval(t)
        p.update(equal_n=int(a.sum()),equal=int(t.sum()),equal_lo=l,equal_hi=h,
                 equal_trace=' '.join(map(str,t.ravel())))
    else:
        p.update(equal_n='',equal='',equal_lo='',equal_hi='',equal_trace='')
    return p


def evaluate(mode,data,scenes):
    summaries=[]
    comparisons=[]
    runs=[]
    w={n:weights(n) for n in (1,3)}
    for group,ix,cell,s in selections(mode):
        batch=slice(None) if s is None else slice(s,s+1)
        subset={a:{k:v[batch][:,ix] for k,v in seq.items()} for a,seq in data.items()}
        valid=np.ones_like(scenes[batch],dtype=bool) if cell is None else np.isin(scenes[batch],cell)
        mask=np.broadcast_to(valid[:,None],subset['Net']['on'].shape)
        if (mask.sum(-1)!=mask.sum(-1).flat[0]).any():
            raise ValueError('unequal condition sizes')
        for arm,y in subset.items():
            summaries.append(dict(clock=mode,group=group,arm=arm,**metric(y,mask)))
        for base in ('Quad','Table'):
            u,v=subset['Net'],subset[base]
            p=compare(u,v,mask,w[len(mask)],mode=='fixed' and group=='all')
            comparisons.append(dict(clock=mode,group=group,base=base,**p))
            if group=='all' and mode=='host':
                diffs=list(map(int,p['by_run'].split()))
                runs.append(dict(base=base,**sensitivity(diffs)))
    return summaries,comparisons,runs


def opportunities(mode,data):
    """Shared action opportunities and exclusive choices. Diagnostic, no new policy."""
    result=[]
    u=data['Net']
    for base in ('Quad','Table'):
        v=data[base]
        if (not np.array_equal(u['possible'],v['possible']) or
                not np.array_equal(u['fail'],v['fail'])):
            raise ValueError('different candidate set')
        for a,b,code in [(1,1,'both'),(1,0,'net_only'),(0,1,'control_only'),(0,0,'neither')]:
            mask=u['fail']&(u['take']==a)&(v['take']==b)
            result.append(dict(clock=mode,base=base,selection=code,events=int(mask.sum()),
                               decodable=int((mask&u['possible']).sum()),
                               net_on=int((mask&u['on']).sum()),control_on=int((mask&v['on']).sum())))
    return result
