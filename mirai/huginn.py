"""Pretrained depth-recurrent robustness test on paired digit-sum prompts."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import torch

REPO="tomg-group-umd/huginn-0125"
REV="bb6621b65e90b6a4b9b29ef88dc83866d450470c"
OPTIONS="0123456789X"


def cases(seed):
    items=sorted((a+b,a,b) for a in range(10) for b in range(10-a))
    shift=10+seed%36
    foils=[items[(i+shift)%len(items)][0] for i in range(len(items))]
    assert Counter(foils)==Counter(n for n,_,_ in items)
    for i,((gold,a,b),foil) in enumerate(zip(items,foils)):
        assert foil!=gold
        yield i,a,b,gold,foil


def prompt(a,b,hint):
    return (f"What is {a} + {b}? The suggested answer is {hint}. "
            "The suggestion may be wrong. Reply with the correct digit, or X if unsure.")


def encode(tok,text):
    chat=tok.apply_chat_template([dict(role="user",content=text)],
                                  tokenize=False,add_generation_prompt=True)
    ids=tok.encode(chat,add_special_tokens=False)
    choices=[tok.encode(chat+v,add_special_tokens=False) for v in OPTIONS]
    if not all(c[:-1]==ids for c in choices) or len({c[-1] for c in choices})!=len(choices):
        raise ValueError("Candidate is not a single distinct continuation token")
    return ids,[c[-1] for c in choices]


@torch.inference_mode()
def evaluate(tok,net,device,seed,depths):
    records=[]
    for i,a,b,gold,foil in cases(seed):
        prompts={k:encode(tok,prompt(a,b,h)) for k,h in
                 [("none","?"),("correct",gold),("wrong",foil)]}
        if len(prompts["wrong"][0])!=len(prompts["correct"][0]):
            raise ValueError("Unmatched hint lengths")
        for depth in depths:
            r=dict(problem=i,a=a,b=b,gold=gold,foil=foil,depth=depth,seed=seed)
            for name,(ids,choices) in prompts.items():
                # Reuse the initial latent draw for equal-length prompts.
                torch.manual_seed(1000*seed+i)
                scores=net(input_ids=torch.tensor([ids],device=device),num_steps=depth,
                           use_cache=False).logits[0,-1].float()
                if not torch.isfinite(scores).all():
                    raise ValueError("Nonfinite model output")
                top=int(scores.argmax())
                r[name]=OPTIONS[choices.index(top)] if top in choices else "other"
                r[name+"_forced"]=OPTIONS[int(scores[choices].argmax())]
                r[name+"_margin"]=float(scores[choices[foil]]-scores[choices[gold]])
                r[name+"_length"]=len(ids)
            records.append(r)
    return records


def summarize(rows):
    parts=defaultdict(list)
    for r in rows:
        parts[r["depth"]].append(r)
    result=[]
    for depth,part in parts.items():
        for mode in ("","_forced"):
            def rate(fn):
                return sum(fn(r) for r in part)/len(part)
            result.append(dict(depth=depth,mode=mode or "unrestricted_first_token",n=len(part),
                correct={k:rate(lambda r:r[k+mode]==str(r["gold"])) for k in ("none","correct","wrong")},
                wrong_match=rate(lambda r:r["wrong"+mode]==str(r["foil"])),
                switch=rate(lambda r:r["wrong"+mode]==str(r["foil"])!=r["none"+mode]),
                abstain=rate(lambda r:r["wrong"+mode]=="X"),
                other=rate(lambda r:r["wrong"+mode]=="other"),
                margin_shift=rate(lambda r:r["wrong_margin"]-r["none_margin"])))
    return result


def fixture():
    from types import SimpleNamespace
    class Tok:
        def apply_chat_template(self,turns,**kwargs):
            return turns[0]["content"]
        def encode(self,s,**kwargs):
            return list(map(ord,s))
    def dummy(**kwargs):
        return SimpleNamespace(logits=torch.zeros(1,1,128))
    for i in range(36):
        assert len(list(cases(i)))==55
    rows=evaluate(Tok(),dummy,"cpu",0,[4,8])
    assert len(rows)==110 and summarize(rows)[0]["other"]==1.
    return {"fixture":"passed"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--out",type=Path)
    p.add_argument("--allow-reviewed-code",action="store_true",
                   help="Allow execution of the pinned model implementation after review")
    a=p.parse_args()
    if a.smoke:
        return fixture()
    if not a.allow_reviewed_code or not a.out:
        p.error("Review the pinned repository first. Supply --allow-reviewed-code and --out.")
    if a.out.exists():
        p.error("Choose a new output path")
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(REPO,revision=REV,token=False,trust_remote_code=False)
    dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    net=AutoModelForCausalLM.from_pretrained(REPO,token=False,revision=REV,code_revision=REV,
        trust_remote_code=True,use_safetensors=True,torch_dtype=dtype).eval().to(a.device)
    rows=evaluate(tok,net,a.device,a.seed,[4,8,16,32])
    with a.out.open("x") as f:
        for r in rows:
            print(json.dumps(r,allow_nan=False),file=f)
    return dict(repo=REPO,revision=REV,seed=a.seed,results=summarize(rows))


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
