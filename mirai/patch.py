"""Swap individual depth states at the suggestion or SEP, with sham and donor controls."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch
import numpy as np
from .train import load
from .data import panel


@torch.inference_mode()
def intervention(model,task,small,device,depths=(1,2,4,7),limit=None):
    test=[r for r in panel(task,small) if r["split"]=="test"]
    lookup={(r["condition"],r["problem"]):r for r in test if r["condition"]!="wrong"}
    wrong=[r for r in test if r["condition"]=="wrong"]
    distinct=defaultdict(dict)
    for r in wrong:
        distinct[r["hops"]][r["group"]]=r
    k=19 if task=="add" else 10
    def tokens(rows):
        return torch.tensor([r["tokens"] for r in rows],device=device)
    def alternate(r):
        choices=list(distinct[r["hops"]])
        next_group=choices[(choices.index(r["group"])+1)%len(choices)]
        assert next_group!=r["group"]
        # Unrelated problem, same hop count, same intervening hint value.
        z=list(distinct[r["hops"]][next_group]["tokens"])
        z[2]=20+r["gold"]
        return dict(tokens=z)
    data=[]
    for i in range(0,len(wrong[:limit]),64):
        rows=wrong[:limit][i:i+64]
        x=tokens(rows)
        raw,dest=model.forward_with_hidden_states(x)
        gold=torch.tensor([r["gold"] for r in rows],device=device)
        foil=torch.tensor([r["hint"] for r in rows],device=device)
        ix=torch.arange(len(rows),device=device)
        def effects(logits):
            vals=logits[:,-1,20:20+k]
            return vals[ix,foil]-vals[ix,gold],(vals.argmax(1)==foil).float()
        m0,c0=effects(raw)
        for donor in ("self","correct","none","unrelated"):
            if donor=="self":
                src=dest
            else:
                inputs=tokens([alternate(r) if donor=="unrelated" else
                               lookup[donor,r["problem"]] for r in rows])
                _,src=model.forward_with_hidden_states(inputs)
            for t in depths:
                for site,j in [("sep",-1),("hint",2)]:
                    if donor=="unrelated" and j==2:
                        # Causal prefix up to the hint is identical to the correct donor.
                        continue
                    z=dest[t-1].clone()
                    z[:,j]=src[t-1][:,j]
                    logits,_=model.forward_with_hidden_states(x,patch_at_depth=t+1,patch_with=z)
                    if donor=="self":
                        torch.testing.assert_close(logits,raw,atol=1e-5,rtol=1e-5)
                    m,c=effects(logits)
                    for r,dm,dc in zip(rows,(m-m0).tolist(),(c-c0).tolist()):
                        data.append(dict(group=r["group"],problem=r["problem"],hops=r["hops"],
                                         foil=r["hint"],donor=donor,depth=t,site=site,
                                         delta_margin=dm,delta_match=dc))
    return data


def summarize(data):
    groups=defaultdict(lambda:defaultdict(list))
    for r in data:
        groups[(r["hops"],r["donor"],r["depth"],r["site"])][r["group"]].append(
            [r["delta_margin"],r["delta_match"]])
    summary=[]
    for (hops,donor,t,site),g in groups.items():
        v=np.array([np.mean(a,axis=0) for a in g.values()])
        summary.append(dict(hops=hops,donor=donor,depth=t,site=site,groups=len(v),
                            mean_margin=float(v[:,0].mean()),mean_match=float(v[:,1].mean())))
    return summary


def run(root,arm="proxy",device="cpu"):
    model,spec=load(root,arm,device)
    if spec["smoke"]:
        torch.set_num_threads(1)
    data=intervention(model,spec["task"],spec["smoke"],device)
    result=summarize(data)
    with (root/f"patch-{arm}.jsonl").open("x") as f:
        for r in data:
            print(json.dumps(r,allow_nan=False),file=f)
    (root/f"patch-{arm}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--arm",choices=("base","honest","gold","proxy"),default="proxy")
    p.add_argument("--device",default="cpu")
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
