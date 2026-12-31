"""Independent, vectorised reconstruction of controller decisions from sealed rows."""
from functools import lru_cache

import numpy as np
from fit import scores
from replication import audit,campaign,replay
from replication.bank import require
from .setup import P,BANK,STEPS,WALLETS as L


@lru_cache(maxsize=2)
def reference_scores(model):
    # Independent reference. Reconstruct the chronological failure count per stream.
    w=campaign.arrays(BANK)[model]
    with np.load(BANK/"models/calibration.npz",allow_pickle=False) as z:
        order=np.lexsort((z["slot"],z["stream"],z["snr"]))
        x=z["x"][order]
        s,d,t=(z[f][order] for f in ("stream","snr","slot"))
    group=np.r_[True,(s[1:]!=s[:-1])|(d[1:]!=d[:-1])]
    ordinal=np.concatenate([np.arange(1,n+1) for n in np.diff(np.r_[np.flatnonzero(group),len(t)])])
    f=(ordinal+P["prior"][0])/(1+t+P["prior"][1])
    value=scores(x,w).astype("<f4")
    return [np.sort(value[v]) for v in (f<1/8,(f>=1/8)&(f<1/4),f>=1/4)]


def wishes(fail,take,value,scales):
    # Current take is subtracted before computing the threshold.
    t=np.tile(np.arange(1,325),len(fail)//324)
    f=audit.accumulate(fail)
    past=audit.accumulate(take)-take
    p=(f+5)/(t+24)
    bins=np.where(p<.125,0,np.where(p<.25,1,2))
    future=np.floor((324-t)*p+.5+1e-10).astype(int)
    balance=L["initial_ns"]+324*L["credit_ns"]-L["reserve_ns"]-(f+future)*L["policy_ns"]
    left=np.maximum(0,np.minimum(L["limit"],balance//L["retry_ns"])-past)
    fraction=np.minimum(STEPS,np.floor(STEPS*left/(future+1)+.5+1e-10)).astype(int)
    want=np.zeros_like(fail)
    for i,curve in enumerate(scales):
        mask=fail&(bins==i)
        # A candidate qualifies if strictly fewer than the target number outrank it.
        ahead=len(curve)-np.searchsorted(curve,value[mask],side="right")
        count=np.ceil(fraction[mask]*len(curve)/STEPS)
        want[mask]=(ahead<count)|(fraction[mask]==STEPS)
    return want


def admission(fail,take,need,slack,rejected,skipped,want):
    charge=fail*L["policy_ns"]+take*L["retry_ns"]
    balance=L["initial_ns"]+audit.accumulate(L["credit_ns"]-charge)
    available=balance+take*L["retry_ns"]
    counts=audit.accumulate(take)
    offer=(want&fail&(available>=L["retry_ns"]+L["reserve_ns"])&
           (counts-take<L["limit"]))
    guard=slack>=L["min_slack_ns"]
    require(np.array_equal(need,fail*L["min_slack_ns"])
            and np.array_equal(rejected,fail&~offer)
            and np.array_equal(skipped,offer&~guard)
            and np.array_equal(take,offer&guard)
            and balance.min()>=L["reserve_ns"] and counts.max()<=L["limit"],
            "invalid admission or overspend")
    return charge,balance


def verify_payloads(r,h,u,tb,valid,fail,take):
    """An undetected block error must agree with the dense reference byte for byte."""
    passed=valid&(r["crc"]==1)
    exact=(r["payload"]==tb).all(1)
    good=passed&exact
    possible=(h["crc"]==1)&(h["payload"]==tb).all(1)&fail
    require(np.array_equal(r["crc"],np.where(take,h["crc"],u["primary"]))
            and np.array_equal(r["payload"][take|~fail],h["payload"][take|~fail])
            and np.array_equal(take&good,possible&take)
            and np.array_equal(passed&~good,
                valid&(take|~fail)&(h["crc"]==1)&(h["payload"]!=tb).any(1)),
            "unverified delivery")
    return passed,good,possible


def inspect(r,e,ref,tb,arm,policy,load,host,w,selector=None):
    h,u=ref
    busy=load=="blocked"
    require(load in P["cpu"],"unknown load")
    if selector is None:
        require(arm in P["arms"] and policy in P["policies"],"unknown policy")
    for left,right,cols in ((r,h,audit.COMMON+["nms","bp","llr","phase_score"]),
            (e,u,["x","feature","chosen","angle","request","candidate","primary","score","source","original"])):
        for k in cols:
            require(np.array_equal(left[k],right[k],equal_nan=True),"changed common observation "+k)
    valid=r["status"]==0
    fail=valid&(e["primary"]==0)
    take=e["action"]>0
    x=np.column_stack((e["x"][fail],e["feature"][fail]))
    require(np.array_equal(fail,u["action"]>0) and np.array_equal(u["chosen"],u["action"])
            and np.array_equal(take,e["retry_ns"]>0) and np.array_equal(e["action"],u["action"]*take)
            and np.isfinite(x).all() and np.all(x[:,16:20].sum(1)==1)
            and np.array_equal(x[:,16:20].argmax(1)+1,u["action"][fail]),"invalid candidate")
    value=e["probability"]
    if selector is None:
        expected=scores(x,w).astype("<f4")
        want=(wishes(fail,take,value,reference_scores(arm)) if policy=="online" else fail&(value>=w[1]))
    else:
        # Only contemporaneous observations and the executed-action log enter the auditor.
        expected,want=selector(arm,policy,w,x,fail,take,value)
    require(np.allclose(value[fail],expected,rtol=2e-6,atol=1e-6),"different score")
    charge,balance=admission(fail,take,e["need"],e["slack"],e["rejected"],e["skip_time"],want)
    if host:
        elapsed=r["ready"]-r["target"]
        decision=L["deadline_ns"]-e["slack"][fail]
        require(np.all(r["start"]-r["last"]>=audit.pattern(len(r))*busy)
                and np.all((decision>0)&(decision<=elapsed[fail])),"host time")
    else:
        elapsed=audit.fixed_clock(fail,take,busy)
        require(np.array_equal(e["slack"][fail],
            (L["deadline_ns"]-elapsed+take*L["retry_ns"])[fail]),"fixed clock")
    passed,good,possible=verify_payloads(r,h,u,tb,valid,fail,take)
    late=elapsed>=L["deadline_ns"]
    out=dict(valid=valid,fail=fail,possible=possible,take=take,timedout=late,passed=passed,good=good,
             on=good&~late,charge=charge,balance=balance,elapsed=elapsed)
    if policy=="legacy":
        baseline=audit.inspect(r,e,ref,tb,w,busy,host)
        require(all(np.array_equal(v,baseline[k]) for k,v in out.items()),"legacy audit drift")
    if host:
        audit.timings(r,out,load)
    return out


def check_job(r,e,st,ref,tb,arm,policy,load,host,w,selector=None):
    traces=len(tb)//324
    cfg=dict(count=len(tb),traces=traces,shard=324)
    timing=audit.reference_times(cfg,replay.reads(traces,True),True)
    audit.validate(r,st,cfg,True,timing,len(tb)*21,int(host))
    require(e.dtype==replay.EVENT and e.shape==r.shape and
            np.array_equal(r["sample_end"],r["block_end"]),"inconsistent replay")
    return inspect(r,e,ref,tb,arm,policy,load,host,w,selector)
