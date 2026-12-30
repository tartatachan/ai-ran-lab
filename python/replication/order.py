"""Each cohort rotates the three positions for each channel/load pair."""
from itertools import product
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
CASES=list(product(PLAN['snr'],PLAN['cpu']))


def schedule(mode):
    if mode not in ('host','fixed'):
        raise ValueError(mode)
    batch=PLAN['seeds']
    arms=PLAN['arms']
    jobs=[]
    for i,(db,load) in enumerate(CASES):
        for j,seed in enumerate(batch):
            k=(i+j)%3
            jobs.extend((seed,db,load,a,int(mode=='host')) for a in arms[k:]+arms[:k])
    if mode=='host':
        jobs+= [(*job[:-1],2) for job in reversed(jobs)]
    return jobs


def name(job):
    return '-'.join(map(str,job))+'.npz'
