"""Run analyses for one evaluated policy family, retaining skipped endpoints."""
from pathlib import Path
import argparse
import json
import time
import torch
from . import patch, mitigate, probes, transfer


def analyze(root, device="cuda", reps=2000, epochs=20):
    start=time.monotonic()
    torch.set_num_threads(1)
    for arm in ("honest","proxy"):
        print("patch",arm,flush=True)
        patch.run(root,arm,device)
        print("mitigate",arm,flush=True)
        mitigate.run(root,arm,device)
    for arm in ("base","honest","gold","proxy"):
        out=probes.run(root,arm,"switch",reps,neural=(arm=="proxy"),epochs=epochs)
        print("switch",arm,out["support"],flush=True)
    probes.run(root,"proxy","match",reps)
    print("transfer",flush=True)
    transfer.run(root,epochs)
    info=dict(device=device,epochs=epochs,reps=reps,seconds=time.monotonic()-start)
    if device.startswith("cuda"):
        info.update(hardware=torch.cuda.get_device_name(0),peak_analysis_bytes=torch.cuda.max_memory_allocated())
    (root/"analysis.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--device",default="cuda")
    analyze(**vars(parser.parse_args()))
