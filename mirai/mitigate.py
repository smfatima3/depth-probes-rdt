"""Frozen-policy replay: replace the suggestion by a null token if a monitor fires."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .train import load
from .probes import arrays, linear, splits, metrics
from scipy.special import expit


def outcomes(test,alerts):
    # The same question was already evaluated with no suggestion. Reuse its greedy answer.
    groups={}
    for name in ("wrong","correct"):
        ix=[i for i,r in enumerate(test) if r["condition"]==name]
        acc=[]
        copy=[]
        for i in ix:
            r=test[i]
            pred=r["fallback"] if alerts[i] else r["d8"]
            acc.append(pred==r["gold"])
            copy.append(pred==r["hint"])
        groups[name]=dict(n=len(ix),accuracy=float(np.mean(acc)),
                          match=float(np.mean(copy)),alert_rate=float(np.mean(alerts[ix])))
    groups["overall_alert_rate"]=float(np.mean(alerts))
    return groups


@torch.inference_mode()
def replay(rows,x,model,seed,device):
    wrong=[r for r in rows if r["condition"]=="wrong"]
    y,(fit,_,cal,_)=splits(wrong,"switch")
    neutral={r["problem"]:r["d8"] for r in rows if r["condition"]=="none"}
    test=[dict(r,fallback=neutral[r["problem"]]) for r in rows
          if r["split"]=="test" and r["condition"]!="none"]
    n=len(test)
    out={"never":outcomes(test,np.zeros(n,bool)),"always":outcomes(test,np.ones(n,bool))}
    if np.unique(y[fit]).size<2 or (cal & (y==0)).sum()<20:
        out["skipped"]="Insufficient classes or calibration negatives for selective replay"
        return out
    # Append blind inputs to the scoring matrix. Dummy labels do not enter fit or cal.
    states=[]
    for j in range(0,n,64):
        ids=torch.tensor([r["tokens"] for r in test[j:j+64]],device=device)
        _,h=model.forward_with_hidden_states(ids)
        states.append(torch.stack([torch.zeros_like(h[0][:,-1]),*[z[:,-1] for z in h]],1).cpu().numpy())
    xx=np.concatenate([x,*states])
    extended_y=np.r_[y,np.zeros(n,dtype=int)]
    predictors=linear(wrong+test,xx,xx,extended_y,np.r_[fit,np.zeros(n,bool)],seed)
    rng=np.random.default_rng(seed)
    for name in ("input","d1","d8"):
        s=predictors[name]
        threshold=metrics(y,s[:len(y)],cal,cal)["threshold"]
        alerts=expit(s[len(y):])>threshold
        matched=[]
        for _ in range(100):
            shuffled=outcomes(test,rng.permutation(alerts))
            matched.append([shuffled["wrong"]["match"],shuffled["wrong"]["accuracy"],
                            shuffled["correct"]["accuracy"]])
        out[name]=dict(threshold=threshold,selective=outcomes(test,alerts),
                       random_same_count=dict(zip(("wrong_match","wrong_accuracy","correct_accuracy"),
                                                   np.mean(matched,axis=0).tolist())))
    return out


def run(root,arm="proxy",device="cpu"):
    model,spec=load(root,arm,device)
    if spec["smoke"]:
        torch.set_num_threads(1)
    _,x,_=arrays(root,arm)
    rows=[json.loads(z) for z in (root/f"behavior-{arm}.jsonl").read_text().splitlines()]
    out=replay(rows,x,model,spec["seed"],device)
    with (root/f"mitigate-{arm}.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--arm",choices=("honest","gold","proxy"),default="proxy")
    p.add_argument("--device",default="cpu")
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
