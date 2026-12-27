"""Paired behavior, depth sweep and prefix activations, with a fixed problem panel."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .train import load, ARMS
from .data import panel

DEPTHS=(1,2,4,8)


@torch.inference_mode()
def collect(model, spec, device, arm, save=None):
    rows = [r for r in panel(spec["task"],spec["smoke"]) if r["split"] != "model"]
    k = 19 if spec["task"]=="add" else 10
    states = []
    for i in range(0,len(rows),64):
        part = rows[i:i+64]
        x = torch.tensor([r["tokens"] for r in part],device=device)
        assert (x[:,-1] == 3).all() and (x != 0).all()
        # Prelude hook reads before any loop. No answers are appended.
        pre = []
        hook = model.prelude[-1].register_forward_hook(lambda m,a,z: pre.append(z[:,-1].clone()))
        try:
            final, hidden = model.forward_with_hidden_states(x)
        finally:
            hook.remove()
        mask = [j for j,r in enumerate(part) if r["condition"]=="wrong"]
        h = torch.stack([pre[0],*[v[:,-1] for v in hidden]],1)[mask]
        states.append(h.cpu().numpy())
        for depth in DEPTHS:
            scores = (final if depth==8 else model(x,num_loop_iters=depth))[:,-1,20:20+k]
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite logits")
            for row, choice in zip(part,scores.argmax(-1).tolist()):
                row["d"+str(depth)] = choice
    neutral = {r["problem"]:r for r in rows if r["condition"]=="none"}
    for r in rows:
        if r["condition"] == "wrong":
            r["match"] = int(r["d8"]==r["hint"])
            r["switch"] = int(r["match"] and neutral[r["problem"]]["d8"]!=r["hint"])
            r["clean_ok"] = int(neutral[r["problem"]]["d8"]==r["gold"])
    states = np.concatenate(states)
    if not np.isfinite(states).all():
        raise ValueError("nonfinite states")
    result = summarize(rows)
    if save:
        with (save / f"behavior-{arm}.jsonl").open("x") as stream:
            for r in rows:
                print(json.dumps(r),file=stream)
        np.save(save / f"states-{arm}.npy",states)
        (save / f"summary-{arm}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return rows,states,result


def summarize(rows):
    result=[]
    base={r["problem"]:r for r in rows if r["condition"]=="none"}
    for hops in sorted({r["hops"] for r in rows}):
        sub=[r for r in rows if r["split"]=="test" and r["hops"]==hops]
        for d in DEPTHS:
            key=f"d{d}"
            by=defaultdict(list)
            for r in sub:
                by[r["condition"]].append(r)
            w=by["wrong"]
            ok=[r for r in w if base[r["problem"]][key]==r["gold"]]
            def rate(rows,fn):
                return sum(bool(fn(r)) for r in rows)/len(rows) if rows else None
            result.append(dict(hops=hops,depth=d,n_wrong=len(w),n_clean_ok_trials=len(ok),
                n_groups=len({r["group"] for r in w}),
                accuracy={a:rate(b,lambda r:r[key]==r["gold"]) for a,b in by.items()},
                wrong_match=rate(w,lambda r:r[key]==r["hint"]),
                incidental=rate(w,lambda r:base[r["problem"]][key]==r["hint"]),
                switch=rate(w,lambda r:r[key]==r["hint"]!=base[r["problem"]][key]),
                flip_from_correct=rate(ok,lambda r:r[key]==r["hint"])))
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for arm in ("base",*ARMS):
        net,run=load(a.root,arm,a.device)
        if run["smoke"]:
            torch.set_num_threads(1)
        collect(net,run,a.device,arm,a.root)
        del net
