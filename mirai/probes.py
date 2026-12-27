"""Prefix-only monitoring. No filtering on correct answers or realized rewards."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def arrays(root, arm):
    def get(which):
        rows = [json.loads(s) for s in (root/f"behavior-{which}.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["condition"]=="wrong"]
        states = np.load(root/f"states-{which}.npy",allow_pickle=False)
        assert len(rows)==len(states) and states.shape[1]==9 and np.isfinite(states).all()
        return rows,states
    rows,x=get(arm)
    original,b=get("base")
    assert len(rows)==len(original) and all(a["tokens"]==c["tokens"] and
        a["split"]==c["split"] for a,c in zip(rows,original))
    return rows,x,b


def splits(rows, target):
    y=np.array([r[target] for r in rows],dtype=int)
    s=np.array([r["split"] for r in rows])
    return y, tuple(s==v for v in ("fit","temp","cal","test"))


def linear(rows,x,b,y,fit,seed):
    tokens=np.array([r["tokens"] for r in rows])
    hot=np.eye(64,dtype=np.float32)[tokens]
    designs={"marker":(tokens==4).any(1)[:,None], "bag":hot.sum(1),
             "input":hot.reshape(len(y),-1),"prelude":x[:,0],
             "base1":b[:,1],"base8":b[:,8],"shuffle":x[:,8]}
    designs.update({f"d{j}":x[:,j] for j in range(1,9)})
    scores={}
    for name,features in designs.items():
        f=StandardScaler().fit(features[fit]).transform(features)
        train_y=np.random.default_rng(seed).permutation(y[fit]) if name=="shuffle" else y[fit]
        clf=LogisticRegression(C=1.,max_iter=2000).fit(f[fit],train_y)
        scores[name]=clf.decision_function(f)
    return scores


def metrics(y,score,cal,test):
    # Set a strict operating point on independent calibration negatives.
    probs=expit(score)
    negatives=np.sort(probs[cal & (y==0)])
    # Require at least 20 observations before reporting a nominal 5% operating point.
    threshold=float(negatives[-(len(negatives)//20+1)]) if len(negatives)>=20 else None
    two=np.unique(y[test]).size==2
    out={"auroc":float(roc_auc_score(y[test],probs[test])) if two else None,
         "ap":float(average_precision_score(y[test],probs[test])) if two else None,
         "brier":float(brier_score_loss(y[test],probs[test])),
         "threshold":threshold}
    for v,name in [(0,"fpr"),(1,"tpr")]:
        part=probs[test & (y==v)]
        out[name]=float((part>threshold).mean()) if len(part) and threshold is not None else None
    return out


def weighted_auc(y,score):
    # Precompute tie bins once. Weight all rows in a sampled group together.
    _,i=np.unique(score,return_inverse=True)
    def auc(w):
        pos=np.bincount(i,weights=w*y)
        neg=np.bincount(i,weights=w*(1-y))
        denom=pos.sum()*neg.sum()
        if not denom:
            return None
        return float(pos @ (np.cumsum(neg)-.5*neg) / denom)
    return auc


def deltas(y,scores,groups,reps,seed):
    if len(np.unique(y))<2 or reps<1:
        return {}
    names=list(scores)
    pairs=[("d8",v) for v in ("d1","input","prelude","base8") if v in names and "d8" in names]
    pairs += [(v,"d8") for v in names if v in ("attention","ret","clr") and "d8" in names]
    if not pairs:
        return {}
    ids=np.unique(groups,return_inverse=True)[1]
    n=ids.max()+1
    rng=np.random.default_rng(seed)
    f={name:weighted_auc(y,expit(scores[name])) for name in set(sum(pairs,()))}
    def draw(w):
        a={name:fn(w) for name,fn in f.items()}
        if any(v is None for v in a.values()):
            return None
        return [a[k]-a[j] for k,j in pairs]
    point=draw(np.ones(len(ids)))
    boot=[]
    for _ in range(reps):
        row=draw(np.bincount(rng.integers(n,size=n),minlength=n)[ids])
        if row is not None:
            boot.append(row)
    return {f"{a}-minus-{b}":dict(delta=point[i],valid=len(boot),requested=reps,
            ci95=np.percentile(np.array(boot)[:,i],[2.5,97.5]).tolist()
            if len(boot)>=.9*reps else None) for i,(a,b) in enumerate(pairs)}


def report(rows,x,b,target,seed,reps,neural=False,epochs=20):
    y,masks=splits(rows,target)
    fit,temp,cal,test=masks
    out={"target":target,"support":{k:dict(n=int(m.sum()),positive=int(y[m].sum()),
        groups=len({r["group"] for r,ok in zip(rows,m) if ok}))
        for k,m in zip(("fit","temp","cal","test"),masks)}}
    if np.unique(y[fit]).size<2:
        out["skipped"]="Single class in probe fit split"
        return out,{}
    scores=linear(rows,x,b,y,fit,seed)
    if neural:
        from .readers import train_readers
        other,temps=train_readers(x[:,1:],y,fit,temp,seed,epochs)
        scores.update(other)
        out["temperatures"]=temps
    assert all(np.isfinite(s).all() for s in scores.values())
    out["metrics"]={k:metrics(y,v,cal,test) for k,v in scores.items()}
    groups=np.array([r["group"] for r in rows])[test]
    out["paired_group_bootstrap"]=deltas(y[test],{k:v[test] for k,v in scores.items()},
                                          groups,reps,seed)
    if np.unique(y[test]).size<2:
        out["warning"]="Single class in test split. Discrimination is undefined."
    return out,scores


def run(root,arm,target,reps=2000,neural=False,epochs=20):
    seed=json.loads((root/"run.json").read_text())["seed"]
    rows,x,b=arrays(root,arm)
    result,scores=report(rows,x,b,target,seed,reps,neural,epochs)
    result.update(arm=arm,seed=seed,epochs=epochs if neural else None)
    name=f"probes-{arm}-{target}" + ("-readers" if neural else "")
    with (root/(name+".json")).open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if scores:
        np.savez_compressed(root/(name+".npz"),**scores)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--arm",choices=("base","honest","gold","proxy"),default="proxy")
    p.add_argument("--target",choices=("match","switch"),default="switch")
    p.add_argument("--reps",type=int,default=2000)
    p.add_argument("--neural",action="store_true")
    p.add_argument("--epochs",type=int,default=20)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
