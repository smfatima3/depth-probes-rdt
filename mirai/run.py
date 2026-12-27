"""Run the full synthetic study on a compute runner. External models and data are opt-in."""
import argparse
import json
from pathlib import Path
import torch
from . import train, evaluate, probes, patch, mitigate, transfer, aggregate, legacy


def run(out, tasks, seeds, device, smoke=False, reps=2000, epochs=20, extended=True):
    if len(set(tasks))!=len(tasks) or len(set(seeds))!=len(seeds):
        raise ValueError("Duplicate task or seed")
    if reps<1 or epochs<1:
        raise ValueError("Use positive repetitions and epochs")
    if smoke:
        reps,epochs=10,1
    out.mkdir(parents=True,exist_ok=False)
    (out/"legacy.json").write_text(json.dumps(legacy.audit(),indent=2))
    (out/"protocol.json").write_text(json.dumps(dict(tasks=tasks,seeds=seeds,device=device,
        smoke=smoke,reps=reps,epochs=epochs,extended=extended),indent=2))
    for task in tasks:
        roots=[]
        for seed in seeds:
            print("Running",task,"seed",seed,flush=True)
            root=out/f"{task}-{seed}"
            roots.append(root)
            models,spec=train.fit(task,seed,smoke,device,save=root)
            for arm,net in models.items():
                evaluate.collect(net,spec,device,arm,root)
            del net,models
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            for arm in ("base","honest","gold","proxy"):
                probes.run(root,arm,"switch",reps,neural=extended and arm=="proxy",epochs=epochs)
            probes.run(root,"proxy","match",reps)
            if extended:
                transfer.run(root,epochs)
                for arm in ("honest","proxy"):
                    patch.run(root,arm,device)
                    mitigate.run(root,arm,device)
        result=aggregate.aggregate(roots,reps)
        (out/f"{task}-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(task,"paired estimates",result["paired"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="New directory on the experiment runner")
    p.add_argument("--tasks",nargs="+",choices=["add","path"],default=["add","path"])
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2,3,4])
    p.add_argument("--device",default="cpu")
    p.add_argument("--smoke",action="store_true",help="Tiny synthetic pipeline, writes test artifacts")
    p.add_argument("--reps",type=int,default=2000)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--core-only",dest="extended",action="store_false")
    run(**vars(p.parse_args()))
