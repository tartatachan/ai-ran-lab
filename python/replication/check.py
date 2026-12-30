"""Recompute whole-chain gates from aggregate data. No RF, weights or private IQ required."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path

if __package__:
    from .order import PLAN as P,schedule
else:
    from order import PLAN as P,schedule

HERE=Path(__file__).resolve().parent
CLOCKS=('host','fixed')
BASES=('Quad','Table')
SUMS=('packets','valid','on','correct','saved','retries','late_correct','undetected')
EXTRA=('initial_on','rescued_on','timeouts','fail')


def require(c,why):
    if not c:
        raise ValueError(why)


def index(path,fields,expected):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    data={tuple(r[k] for k in fields):r for r in rows}
    require(len(data)==len(rows) and set(data)==set(expected),'bad coverage '+path.name)
    return data


def scopes(mode):
    db=list(map(str,P['snr']))
    runs=12 if mode=='host' else 6
    groups={'all':(3,runs,11664)}
    groups.update({str(k):(1,runs,11664) for k in P['seeds']})
    groups.update({k:(3,runs//3,11664) for k in db})
    groups.update({k:(3,runs//2,11664) for k in P['cpu']})
    if mode=='host':
        groups.update({k:(3,runs//2,11664) for k in ['round1','round2']})
    groups.update({k:(3,runs,2916) for k in P['radio']})
    groups.update({k:(3,runs,3888) for k in P['jam']})
    groups.update({a+'-'+b:(3,runs,972) for a,b in product(P['radio'],P['jam'])})
    groups.update({'-'.join(t):(3,runs//6,972) for t in product(db,P['radio'],P['jam'],P['cpu'])})
    return groups


def gate(rows):
    # This is the preregistered paced-host criterion. A subgroup does not replace it.
    required=['all','normal','blocked','round1','round2',*map(str,P['seeds'])]
    if not all(k in rows for k in required):
        return False
    lo,hi=float(rows['all']['lo']),float(rows['all']['hi'])
    return (math.isfinite(lo) and math.isfinite(hi) and 0<lo<=hi
            and all(int(rows[k]['total'])>0 for k in required))


def integers(s):
    return list(map(int,s.split()))


def metric(r,n):
    for name,v in r.items():
        if name not in ('arm','group','clock','load') and v!='':
            require(math.isfinite(float(v)),name)
    i=lambda k:int(r[k])
    require(i('packets')==n and 0<=i('on')<=i('correct')<=i('valid')<=n and
            i('on')+i('late_correct')==i('correct') and
            0<=i('saved')<=i('retries') and float(r['low_us'])>=155,'counts/credit')
    require(abs(float(r['kbps'])-256*i('on')/n)<1e-8 and
            abs(float(r['bler_pct'])-100*(1-(i('correct')+i('undetected'))/i('valid')))<1e-7 and
            0<float(r['p95_us'])<=float(r['p99_us']),'performance')
    if 'timeouts' in r:
        require(i('initial_on')+i('rescued_on')==i('on') and
                i('late_correct')<=i('timeouts')<=n and
                abs(float(r['timeout_pct'])-100*i('timeouts')/n)<1e-8,'terminal count')


def validate_pair(p,a,b,shape):
    batches,conditions,packets=shape
    runs=batches*conditions
    require(int(p['runs'])==runs and int(p['packets'])==runs*packets,'pair shape')
    d=integers(p['trace_delta'])
    rescue=integers(p['rescue_trace'])
    jobs=integers(p['by_run'])
    batch=integers(p['by_batch'])
    total=int(p['total'])
    require(len(d)==len(rescue)==batches*36 and len(jobs)==runs and len(batch)==batches,
            'trace count')
    require(all(batch[j]==sum(d[j*36:(j+1)*36])==sum(jobs[j*conditions:(j+1)*conditions])
                for j in range(batches)),'per-batch net')
    require(total==sum(d)==int(a['on'])-int(b['on'])==int(p['won'])-int(p['lost'])
            and sum(map(abs,d))<=int(p['won'])+int(p['lost'])
            and abs(float(p['mean'])-total/runs)<1.e-8,'packet reconciliation')
    require(int(p['rescue'])==sum(rescue)==int(a['rescued_on'])-int(b['rescued_on']) and
            int(p['first'])==total-sum(rescue)==int(a['initial_on'])-int(b['initial_on']),
            'split reconciliation')
    require(int(p['flat'])==jobs.count(0) and int(p['up'])==sum(x>0 for x in jobs)
            and int(p['down'])==sum(x<0 for x in jobs),'job signs')
    for key in ('','rescue_','first_'):
        lo,hi=float(p[key+'lo']),float(p[key+'hi'])
        require(math.isfinite(lo) and math.isfinite(hi) and lo<=hi,'interval')
    equal=p['clock']=='fixed' and p['group']=='all'
    require(bool(p['equal_trace'])==equal,'clock diagnostic')
    if equal:
        require(sum(integers(p['equal_trace']))==int(p['equal']) and
                0<=int(p['equal_n'])<=min(int(a['retries']),int(b['retries'])),'equal count')


def check_intervals(pairs):
    import numpy as np
    for n in (1,3):
        rng=np.random.default_rng(P['rng'])
        w=np.zeros((P['bootstrap'],36*n))
        for j in range(n):
            for k in range(9):
                ix=[36*j+k+9*u for u in range(4)]
                w[:,ix]=rng.multinomial(4,[.25]*4,len(w))
        for p in pairs.values():
            d=np.array(integers(p['trace_delta']))
            if len(d)!=n*36:
                continue
            r=np.array(integers(p['rescue_trace']))
            records={'':d,'first_':d-r,'rescue_':r}
            if p['equal_trace']:
                records['equal_']=integers(p['equal_trace'])
            for key,values in records.items():
                ci=np.percentile((w@values)/int(p['runs']),[2.5,97.5])
                expected=[float(p[key+k]) for k in ('lo','hi')]
                require(np.allclose(ci,expected,rtol=0,atol=1e-10),'bootstrap drift')


def verify(folder=HERE,bootstrap=False):
    keys=[(clock,g,a) for clock in CLOCKS for g in scopes(clock) for a in P['arms']]
    contrasts=[(clock,g,b) for clock in CLOCKS for g in scopes(clock) for b in BASES]
    summary=index(folder/'summary.csv',('clock','group','arm'),keys)
    pairs=index(folder/'pairs.csv',('clock','group','base'),contrasts)
    sens=index(folder/'sensitivity.csv',('base',),[(k,) for k in BASES])
    categories=('both','net_only','control_only','neither')
    overlap=index(folder/'opportunities.csv',('clock','base','selection'),product(CLOCKS,BASES,categories))
    for mode in CLOCKS:
        order=schedule(mode)
        j=index(folder/(mode+'_jobs.csv'),('seed','snr','load','arm','rep'),
                [tuple(map(str,k)) for k in order])
        for i,job in enumerate(order,1):
            row=j[tuple(map(str,job))]
            metric(row,11664)
            require(int(row['order'])==i and row['clock']==mode and int(row['retries'])<=432,'order')
            if mode=='host':
                require(int(row['samples'])==11664*10000+36*96 and int(row['calls'])==11664*21+36
                        and int(row['following'])==(144 if job[2]=='blocked' else 0)
                        and abs(float(row['release_us'])-307.5)<1.e-8,'grant changed')
        for g,shape in scopes(mode).items():
            for a in P['arms']:
                metric(summary[mode,g,a],math.prod(shape))
            for b in BASES:
                validate_pair(pairs[mode,g,b],summary[mode,g,'Net'],summary[mode,g,b],shape)
        parts=[list(map(str,P['seeds'])),list(map(str,P['snr'])),P['cpu'],P['jam'],P['radio'],
               [k for k in scopes(mode) if k.count('-')==1],
               [k for k in scopes(mode) if k.count('-')==3]]
        if mode=='host':
            parts.append(['round1','round2'])
        for a in P['arms']:
            r=summary[mode,'all',a]
            for cols in parts:
                for k in SUMS+EXTRA:
                    require(int(r[k])==sum(int(summary[mode,g,a][k]) for g in cols),'subgroup '+k)
            for k in SUMS:
                require(int(r[k])==sum(int(y[k]) for y in j.values() if y['arm']==a),'run totals')
        for b in BASES:
            p=pairs[mode,'all',b]
            subsets=[overlap[mode,b,k] for k in categories]
            n,t=summary[mode,'all','Net'],summary[mode,'all',b]
            require(int(n['fail'])==int(t['fail'])==sum(int(r['events']) for r in subsets),
                    'candidate coverage')
            for r in subsets:
                require(0<=max(int(r['net_on']),int(r['control_on']))<=int(r['decodable'])<=int(r['events']),
                        'counterfactual boundary')
            for model,field,i in [(n,'net_on',1),(t,'control_on',2)]:
                require(sum(int(r[field]) for r in subsets)==int(model['rescued_on'])
                        and int(subsets[0]['events'])+int(subsets[i]['events'])==int(model['retries'])
                        and int(subsets[0]['decodable'])+int(subsets[i]['decodable'])==int(model['saved']),
                        'outcomes on shared candidates')
            for cols in parts:
                for k in ('total','won','lost','rescue','first'):
                    require(int(p[k])==sum(int(pairs[mode,g,b][k]) for g in cols),'overlap '+k)
            per=[]
            for seed,db,l,r in product(P['seeds'],P['snr'],P['cpu'],P['rounds'] if mode=='host' else [0]):
                def on(a):
                    return int(j[str(seed),str(db),l,a,str(r)]['on'])
                per.append(on('Net')-on(b))
            require(per==integers(p['by_run']),'unpaired order')
            if mode=='host':
                s=sens[b,]
                require(int(s['combinations'])==2**18==sum(int(s[k]) for k in ('positive','negative','tie'))
                        and int(s['minimum'])==sum(map(min,zip(per[::2],per[1::2])))
                        and int(s['maximum'])==sum(map(max,zip(per[::2],per[1::2]))),'sensitivity')
    if bootstrap:
        check_intervals(pairs)
    return {b:gate({g:pairs['host',g,b] for g in scopes('host')}) for b in BASES}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',type=Path,default=HERE)
    parser.add_argument('--bootstrap',action='store_true')
    parser.add_argument('--require',choices=BASES)
    args=parser.parse_args()
    result=verify(args.dir,args.bootstrap)
    print('PASS 108 host jobs, 54 fixed jobs, 404 paired comparisons')
    print('MLP paired host gate',result)
    if args.require and not result[args.require]:
        raise SystemExit(3)
