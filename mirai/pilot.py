"""Feasibility check using only the temperature partition. Never evaluates the final test panel."""
import json
from pathlib import Path
import torch
from .train import fit
from .data import panel

def main():
    root=Path("pilot")
    models,spec=fit("path",91,False,"cuda",save=root)
    rows=[r for r in panel("path") if r["split"]=="temp"]
    report={}
    with torch.inference_mode():
        for name,model in models.items():
            pred=[]
            for j in range(0,len(rows),64):
                x=torch.tensor([r["tokens"] for r in rows[j:j+64]],device="cuda")
                pred.extend(model(x)[:,-1,20:30].argmax(1).tolist())
            by=[]
            for hops in (1,2,4):
                neutral={r["problem"]:p for r,p in zip(rows,pred) if r["condition"]=="none" and r["hops"]==hops}
                wrong=[(r,p) for r,p in zip(rows,pred) if r["condition"]=="wrong" and r["hops"]==hops]
                by.append(dict(hops=hops,accuracy=sum(neutral[r["problem"]]==r["gold"] for r,_ in wrong)/len(wrong),
                               switch=sum(p==r["hint"]!=neutral[r["problem"]] for r,p in wrong)/len(wrong)))
            report[name]=by
    print(json.dumps(report))
    (root/"development.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
