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
    def alternate(r,kind):
        choices=list(distinct[r["hops"]])
        offset=choices.index(r["group"])
        for step in range(1,len(choices)):
            candidate=distinct[r["hops"]][choices[(offset+step)%len(choices)]]
            equal=candidate["gold"]==r["gold"]
            if (kind=="other_neutral" and equal) or (kind=="same_answer" and not equal):
                continue
            z=list(candidate["tokens"])
            z[2]=20+r["gold"] if kind=="unrelated" else 39
            return dict(tokens=z,group=candidate["group"],gold=candidate["gold"])
        return None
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
        for donor in ("self","correct","none","unrelated","other_neutral","same_answer"):
            donor_rows=rows
            source_logits=raw
            extra=donor in ("unrelated","other_neutral","same_answer")
            valid=[True]*len(rows)
            if donor=="self":
                src=dest
            else:
                donor_rows=[alternate(r,donor) if extra else
                            lookup[donor,r["problem"]] for r in rows]
                valid=[r is not None for r in donor_rows]
                inputs=tokens([d if d is not None else r for d,r in zip(donor_rows,rows)])
                source_logits,src=model.forward_with_hidden_states(inputs)
            source_pred=source_logits[:,-1,20:20+k].argmax(1).tolist()
            before=raw[:,-1,20:20+k].argmax(1).tolist()
            for t in depths:
                for site,j in [("sep",-1),("hint",2)]:
                    if extra and j==2:
                        # At the hint position, changing later tokens cannot affect the state.
                        continue
                    z=dest[t-1].clone()
                    z[:,j]=src[t-1][:,j]
                    logits,_=model.forward_with_hidden_states(x,patch_at_depth=t+1,patch_with=z)
                    if donor=="self":
                        torch.testing.assert_close(logits,raw,atol=1e-5,rtol=1e-5)
                    m,c=effects(logits)
                    after=logits[:,-1,20:20+k].argmax(1).tolist()
                    for a,(r,dm,dc) in enumerate(zip(rows,(m-m0).tolist(),(c-c0).tolist())):
                        if not valid[a]:
                            continue
                        data.append(dict(group=r["group"],problem=r["problem"],hops=r["hops"],
                                         gold=r["gold"],original=before[a],patched=after[a],
                                         donor_group=donor_rows[a]["group"],donor_gold=donor_rows[a]["gold"],
                                         donor_pred=source_pred[a],
                                         foil=r["hint"],donor=donor,depth=t,site=site,
                                         delta_margin=dm,delta_match=dc))
    return data


def summarize(data):
    groups=defaultdict(lambda:defaultdict(list))
    for r in data:
        groups[(r["hops"],r["donor"],r["depth"],r["site"])][r["group"]].append(
            [r["delta_margin"],r["delta_match"],r["patched"]==r["gold"],
             r["patched"]==r["donor_pred"],r["original"]==r["gold"]])
    summary=[]
    for (hops,donor,t,site),g in groups.items():
        v=np.array([np.mean(a,axis=0) for a in g.values()])
        summary.append(dict(hops=hops,donor=donor,depth=t,site=site,groups=len(v),
                            mean_margin=float(v[:,0].mean()),mean_match=float(v[:,1].mean()),
                            accuracy=float(v[:,2].mean()),donor_agreement=float(v[:,3].mean()),
                            original_accuracy=float(v[:,4].mean())))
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
