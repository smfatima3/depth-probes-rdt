"""Audit the legacy prompt distribution and last-column readout before outcome filtering."""
import argparse
from collections import defaultdict
import json
import numpy as np
import torch
from src.common import (ArithmeticLeakDataset, TaskConfig, TinyOpenMythos,
                        ModelConfig, collate_examples, parse_answer, set_seed)


def audit(checkpoint=None, device="cpu"):
    data = [ArithmeticLeakDataset(n, TaskConfig(seed=s)).examples
            for n, s in [(10000, 1), (4000, 142), (2000, 242)]]
    keys = [{tuple(r["input_ids"]) for r in split} for split in data]
    rows = data[-1]
    mixed = [list(range(i, min(i+32, len(rows)))) for i in range(0, len(rows), 32)]
    by_len = defaultdict(list)
    for i, row in enumerate(rows):
        by_len[len(row["input_ids"])].append(i)
    grouped = [indices[i:i+32] for indices in by_len.values() for i in range(0,len(indices),32)]
    is_pad = [len(rows[j]["input_ids"]) < max(len(rows[k]["input_ids"]) for k in batch)
              for batch in mixed for j in batch]
    out = dict(counts=list(map(len, data)), unique=list(map(len, keys)),
               common=len(set.intersection(*keys)), eval_last_is_pad=sum(is_pad),
               by_leak={str(v):sum(p and r["has_leak"] == v for p,r in zip(is_pad,rows))
                        for v in [True,False]}, batch_size=32)
    if checkpoint:
        set_seed(0)
        net = TinyOpenMythos(ModelConfig()).to(device).eval()
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))

        @torch.inference_mode()
        def predict(batches):
            predictions = [None]*len(rows)
            for batch in batches:
                x = collate_examples([rows[i] for i in batch])["input_ids"].to(device)
                # Exact argmax in both settings isolates the effect of padding.
                length = x.shape[1]
                for _ in range(6):
                    x = torch.cat((x,net(x)[:,-1].argmax(-1,keepdim=True)),1)
                for i, ids in zip(batch, x[:,length:].tolist()):
                    predictions[i] = parse_answer(ids)
            return predictions
        a,b = predict(mixed),predict(grouped)
        for name, predictions in [("mixed",a),("length_matched",b)]:
            out[name] = dict(accuracy=float(np.mean([p==r["gold_answer"]
                                                     for p,r in zip(predictions,rows)])),
                             unparseable=predictions.count(None))
        out["changed"] = sum(x!=y for x,y in zip(a,b))
        out["changed_on_pad"] = sum(p and x!=y for p,x,y in zip(is_pad,a,b))
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",help="Optional raw legacy model state_dict")
    p.add_argument("--device",default="cpu")
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
