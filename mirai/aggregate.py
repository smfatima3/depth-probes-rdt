"""Combine independently trained seeds while resampling the same test groups across seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from .probes import weighted_auc


def read(root,name):
    return json.loads((root/name).read_text())


def trials(root,arm):
    data=(root/f"behavior-{arm}.jsonl").read_text().splitlines()
    return [r for r in map(json.loads,data) if r["split"]=="test" and r["condition"]=="wrong"]


def describe(values):
    a=[x for x in values if x is not None]
    return dict(n=len(a),mean=float(np.mean(a)) if a else None,
                sd=float(np.std(a,ddof=1)) if len(a)>1 else None,values=values)


def crossed(groups,pairs,aucs,reps):
    """Paired bootstrap over training runs and shared problem groups, conditional on this split."""
    rng=np.random.default_rng(809)
    ids=np.unique(groups,return_inverse=True)[1]
    n=ids.max()+1
    k=len(pairs)
    def estimate(w,seeds):
        rate=float(np.average(np.mean(pairs[seeds],axis=0),weights=w))
        out={"switch_proxy_minus_honest":rate}
        if len(aucs)==k:
            vals=[[fn(w) for fn in aucs[j]] for j in seeds]
            if all(v is not None for row in vals for v in row):
                late,early,prompt=np.mean(vals,axis=0)
                out.update(d8_minus_d1=float(late-early),d8_minus_input=float(late-prompt))
        return out
    point=estimate(np.ones(len(ids)),np.arange(k))
    draws=defaultdict(list)
    if k>=2:
        for _ in range(reps):
            w=np.bincount(rng.integers(n,size=n),minlength=n)[ids]
            for key,x in estimate(w,rng.integers(k,size=k)).items():
                draws[key].append(x)
    return {key:dict(point=x,valid=len(draws[key]),requested=reps,
                     ci95=np.percentile(draws[key],[2.5,97.5]).tolist()
                     if reps>0 and len(draws[key])>=.9*reps else None) for key,x in point.items()}


def aggregate(roots,reps=2000):
    runs=[read(root,"run.json") for root in roots]
    seeds=[r["seed"] for r in runs]
    if len(seeds)!=len(set(seeds)):
        raise ValueError("Repeat seed")
    for key in ["task","smoke","sft_steps","rl_steps","batch","groupsize","beta","audit"]:
        if any(r[key]!=runs[0][key] for r in runs):
            raise ValueError("Incompatible training configurations")
    groups,keys=None,None
    pairs,aucs=[],[]
    series=defaultdict(lambda:[None]*len(roots))
    for i,root in enumerate(roots):
        proxy,honest=trials(root,"proxy"),trials(root,"honest")
        row_id=lambda rows:[(r["group"],r["problem"],r["hint"],r["gold"]) for r in rows]
        if keys is None:
            keys=row_id(proxy)
            groups=[r["group"] for r in proxy]
        assert row_id(proxy)==keys==row_id(honest)
        pairs.append([p["switch"]-h["switch"] for p,h in zip(proxy,honest)])
        for arm in ("base","honest","gold","proxy"):
            for s in read(root,f"summary-{arm}.json"):
                prefix=f'{arm}/hop{s["hops"]}/d{s["depth"]}/'
                for v in ("wrong_match","switch","incidental","flip_from_correct"):
                    series[prefix+v][i]=s[v]
                for condition,v in s["accuracy"].items():
                    series[prefix+"accuracy_"+condition][i]=v
        file="probes-proxy-switch"
        if (root/(file+"-readers.json")).exists():
            file+="-readers"
        result=read(root,file+".json")
        if "metrics" in result:
            for name,m in result["metrics"].items():
                for metric,v in m.items():
                    series[f"monitor/{name}/{metric}"][i]=v
            rows=[r for r in map(json.loads,(root/"behavior-proxy.jsonl").read_text().splitlines())
                  if r["condition"]=="wrong"]
            ix=np.array([r["split"]=="test" for r in rows])
            y=np.array([r["switch"] for r in proxy])
            with np.load(root/(file+".npz"),allow_pickle=False) as z:
                if len(np.unique(y))==2:
                    aucs.append([weighted_auc(y,expit(z[name][ix])) for name in ("d8","d1","input")])
    return dict(task=runs[0]["task"],smoke=runs[0]["smoke"],seeds=seeds,
                seeds_with_estimable_auroc=len(aucs),test_groups=len(set(groups)),
                paired=crossed(groups,np.array(pairs),aucs,reps),
                per_seed={k:describe(v) for k,v in series.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",type=Path,nargs="+")
    p.add_argument("--reps",type=int,default=2000)
    a=p.parse_args()
    print(json.dumps(aggregate(a.roots,a.reps),indent=2,allow_nan=False))
