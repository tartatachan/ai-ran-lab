"""Independent post-run ledger, grant timing and counterfactual checks."""
import numpy as np

from fit import scores
from . import replay
from .bank import require, require as check
from .learn import PLAN as P, matrix, S

COMMON = ("index status segment reset cp half pilot raw_hz hz noise shift peak ratio "
          "candidates origin lost relock age confidence score margin prior_drop delay "
          "armed offered retained run point error speed correction enabled level prior_vote "
          "restored_rb transitions alarms slope benefit shadow_speed").split()


def pattern(N):
    u=np.arange(N)%81
    return np.select([(u>=8)&(u<24),(u>=40)&(u<56),u==67],[200000,350000,1350000])


def fixed_clock(failed,take,busy):
    service=np.where(failed,485000+P['policy_ns'],390000)+take*P['retry_ns']
    delay=pattern(len(failed))*busy
    end=np.empty((len(failed)//S,S),np.int64)
    prev=0
    for j in range(S):
        wait=np.maximum(delay[j::S],prev-1338000)
        end[:,j]=prev=service[j::S]+wait
    return end.ravel()


def accumulate(a):
    return a.reshape(-1,S).cumsum(1).ravel()


def inspect(r,e,ref,tb,w,busy,host):
    N=len(r)
    h,u=ref
    for a,b,fields in [(h,r,list(COMMON)+['nms','bp','llr','phase_score']),
                        (u,e,['x','feature','chosen','angle','request','candidate','primary','score','source','original'])]:
        for k in fields:
            check(np.array_equal(a[k],b[k],equal_nan=True),'different information '+k)
    valid=r['status']==0
    fail=valid & (e['primary']==0)
    take=e['action']>0
    check(np.array_equal(fail,u['action']>0) and np.array_equal(u['chosen'],u['action'])
          and np.array_equal(take,e['retry_ns']>0),'proposal coverage')
    f=matrix(e[fail])
    check(np.isfinite(f).all() and (f[:,16:20].sum(1)==1).all()
          and np.array_equal(f[:,16:20].argmax(1)+1,u['action'][fail]),'action features')
    value=scores(f,w).astype('<f4')
    check(np.allclose(value,e['probability'][fail],rtol=2e-6,atol=1e-6),'score')
    model=np.zeros(N,bool)
    model[fail]=value>=w[1]
    charge=fail*P['policy_ns']+take*P['retry_ns']
    left=P['initial_ns']+accumulate(P['credit_ns']-charge)
    before=accumulate(take)-take
    funds=left+take*P['retry_ns']>=P['reserve_ns']+P['retry_ns']
    offer=model&funds&(before<P['limit'])
    guard=e['slack']>=P['min_slack_ns']
    check(np.array_equal(e['need'],P['min_slack_ns']*fail) and np.array_equal(e['rejected'],fail&~offer)
          and np.array_equal(e['skip_time'],offer&~guard) and np.array_equal(take,offer&guard)
          and np.array_equal(e['action'],u['action']*take) and np.min(left)>=P['reserve_ns']
          and np.max(accumulate(take))<=P['limit'],'causal admission')
    if not host:
        elapsed=fixed_clock(fail,take,busy)
        check(np.array_equal(e['slack'][fail],(P['deadline_ns']-elapsed+take*P['retry_ns'])[fail]),'clock drift')
    else:
        elapsed=r['ready']-r['target']
        decision=P['deadline_ns']-e['slack']
        check((np.diff(r['target'])==1000000).all() and (r['start']-r['last']>=pattern(N)*busy).all()
              and (elapsed>=0).all() and np.all(decision[fail]>0) and (decision[fail]<=elapsed[fail]).all(),'host clock')
    passed=valid&(r['crc']==1)
    good=passed&(r['payload']==tb).all(1)
    possible=(h['crc']==1)&(h['payload']==tb).all(1)&fail
    check(np.array_equal(r['crc'],np.where(take,h['crc'],u['primary']))
          and np.array_equal(r['payload'][take|~fail],h['payload'][take|~fail])
          and np.array_equal(take&good,possible&take),'counterfactual outcome')
    late=elapsed>=P['deadline_ns']
    return dict(valid=valid,fail=fail,possible=possible,take=take,timedout=late,passed=passed,good=good,
                on=good&~late,charge=charge,balance=left,elapsed=elapsed,decision=e['us'],
                retry=e['retry_ns'],cpu=r['cpu'],proposed=model,blocked=offer&~guard)


def timings(r,f,load):
    pos=r['index']%81
    blocked=load=='blocked'
    d=dict(release=r['due']-r['target'],readlag=r['returned']-r['due'],
           assemble=r['last']-r['returned'],wait=r['start']-r['last'],
           receive=r['ready']-r['start'])
    if not (np.array_equal(sum(d.values()),f['elapsed']) and all((x>=0).all() for x in d.values())):
        raise ValueError('clock identity')
    delay=(pos==67)&blocked
    if (delay&~f['timedout']).any():
        raise ValueError('missing deliberate overload')
    d.update(fir=r['fir_ns'],head=r['head_ns'],forced=delay,following=(pos==68)&blocked)
    return d


def decompose(y,info,layout):
    if layout not in ('old','win'):
        raise ValueError('unknown layout')
    result={k+'_us':float(y[k].mean()/1000)
            for k in ('release','readlag','assemble','wait','receive','fir','head')}
    n=y['on'].size
    late=y['good']&~y['on']
    forced,following=y['forced'],y['following']
    result.update(
        initial_on=int((y['on']&~y['fail']).sum()),rescued_on=int((y['on']&y['fail']).sum()),
        late_forced=int((late&forced).sum()),late_follow=int((late&following).sum()),
        late_other=int((late&~forced&~following).sum()),
        timeouts=int(y['timedout'].sum()),following=int(following.sum()),
        following_timeouts=int((y['timedout']&following).sum()),
        over_2ms=int((y['elapsed']>=2000000).sum()),max_us=float(y['elapsed'].max()/1000),
        process_cpu_us=sum(i['cpu_ns'] for i in info)/1000/n,
        calls=sum(i['calls'] for i in info),samples=sum(i['samples'] for i in info),
        planned_fir_outputs=n*(7680 if layout=='old' else 2324))
    return result


def retry_perf(y,host):
    on=y['on']
    n=on.size
    accurate=on.sum()
    valid=int(y['valid'].sum())
    t=y['elapsed']/1e3
    p95,p99=np.quantile(t,[.95,.99],method='inverted_cdf')
    if host:
        gate=np.where(y['fail'],y['decision'].astype(float),0)
        retry=y['retry']/1e3
        cost=gate+retry
        check(np.isfinite(cost).all() and (cost>=0).all(),'timing')
        low=350+np.cumsum(4-cost,axis=-1)
    return dict(packets=n,valid=valid,on=int(accurate),correct=int(y['good'].sum()),
        retries=int(y['take'].sum()),saved=int((y['take']&y['good']).sum()),late_correct=int((y['good']&~on).sum()),
        undetected=int((y['passed']&~y['good']).sum()),bler_pct=100*(valid-y['passed'].sum())/valid,
        mean_us=t.mean(),p95_us=p95,p99_us=p99,timeout_pct=100*y['timedout'].mean(),
        kbps=256*accurate/n,cost_ms=y['charge'].sum()/1e6,low_us=y['balance'].min()/1e3,
        cpu_us=y['cpu'].mean()/1e3 if host else '',
        decision_us=y['decision'][y['fail']].mean() if host else '',
        gate_and_retry_ms=cost.sum()/1000 if host else '',
        gate_over=int((gate>2).sum()) if host else '',
        retry_over=int((retry>110).sum()) if host else '',
        actual_below_reserve=int((low.min(-1)<155).sum()) if host else '')


def matched(a,b,tb):
    """a is paced, b is fixed. Reconstruct timing-independent successful repairs."""
    def counts(v):
        r,e=v['rows'],v['events']
        require(np.array_equal(r['index'],np.arange(len(tb))),'wrong packet identity')
        fail=(r['status']==0)&(e['primary']==0)
        selected=e['action']>0
        corrected=selected&(r['crc']==1)&(r['payload']==tb).all(1)
        require(not (selected&~fail).any(),'retry without failure')
        return fail,selected,corrected,e['probability'][fail]
    f,t,u,p=counts(a)
    g,s,v,q=counts(b)
    require(np.array_equal(f,g) and np.isfinite(p).all() and np.array_equal(p,q),'scoring drift')
    elapsed=a['rows']['ready']-a['rows']['target']
    return dict(fail=int(f.sum()),host_retries=int(t.sum()),fixed_retries=int(s.sum()),
                host_only=int((t&~s).sum()),fixed_only=int((s&~t).sum()),
                corrected=int(u.sum()),corrected_host_only=int((u&~v).sum()),
                corrected_fixed_only=int((v&~u).sum()),corrected_late=int((u&(elapsed>=1000000)).sum()),
                decision_us_sum=float(a['events']['us'][f].astype('f8').sum()))


def reference_times(c,reads,high):
    """Deadline schedule from the simulated read that covers each window."""
    end=reads[:,0]+reads[:,2]
    i=np.arange(c["count"])
    j=end.searchsorted(i*7680+2324)
    which=i//c["shard"]
    if high:
        release=which*c["shard"]*1000000+(reads[j,1]+reads[j,3]+48)*100
    else:
        release=(end[j]*1000000+7679)//7680
    calls=j+1+(which+1 if high else 0)
    return end[j],release,calls


def validate(x,s,c,high,timing,reads,pace):
    n=c["count"]
    i=np.arange(n)
    end,release,call=timing
    check(x.dtype==replay.ROW and x.shape==(n,) and np.array_equal(x["index"],i)
          and np.array_equal(x["target"],s["t0"]+i*1000000*pace)
          and np.array_equal(x["due"],s["t0"]+release*pace)
          and np.array_equal(x["call"],call) and np.array_equal(x["block_end"],end)
          and np.all(x["sample_end"]>=i*7680+2324) and np.all(x["sample_end"]<=end),
          "invalid sample release or order")
    check(all(np.all(x[a]<=x[b]) for a,b in
              (("target","first"),("first","last"),("due","returned"),("returned","last"),
               ("last","start"),("start","synced"),("synced","ready"))) and
          np.all(x["ready"][:-1]<=x["first"][1:]) and np.all(np.diff(x["returned"])>=0) and
          np.all(x["cpu"]>=0) and x["ready"][-1]<=s["t0"]+s["stream_ns"] and
          s["stream_ns"]>=(n*1000000+4800*high)*pace,"clock, timestamp or causality")
    check(np.all(x["fir_ns"]>=x["head_ns"]) and
          (np.all(x["head_ns"]>0) if high else not x["fir_ns"].any())
          and x["fir_ns"].sum()+s["recv_ns"]<=s["stream_ns"],"timer accounting")
    check(s["completed"]==n and s["high"]==2324 and s["calls"]==reads+c["traces"]*high and
          s["samples"]==(n*10000+96*c["traces"] if high else n*7680)
          and not any(s[k] for k in ("missing","gaps","timeout","overflow","rejected",
                                     "restart","bad","stale","skipped_seq")),"ingest integrity")
    check(np.isin(x["status"],[0,2]).all() and np.isin(x["crc"],[0,1]).all()
          and not x["crc"][x["status"]!=0].any() and np.all(x["noise"][x["status"]==0]>0)
          and np.array_equal(x["reset"],(i%c["shard"]==0)|np.r_[False,x["status"][:-1]!=0]),
          "terminal or history")
