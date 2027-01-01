"""Retrospective shortcut detection on public HackTrace artifacts. Never runs dataset code."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

REPO="JH012/HackTrace-Data"
COLS=["id","problem_name","split","variant","final_solution","final_test",
      "judge_category","ACT","OUTCOME"]


def stream(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=COLS):
        yield from batch.to_pylist()


def sample(rows,cap,seed):
    rng=random.Random(seed)
    kept,counts=defaultdict(list),defaultdict(int)
    seen=set()
    for r in rows:
        if r["id"] in seen or r["problem_name"] is None:
            raise ValueError("Duplicate ID or missing group")
        seen.add(r["id"])
        if any(r[k] not in (True,False) for k in ("ACT","OUTCOME")):
            raise ValueError("Missing or malformed label")
        k=r["problem_name"]
        counts[k]+=1
        if len(kept[k])<cap:
            kept[k].append(r)
        else:
            j=rng.randrange(counts[k])
            if j<cap:
                kept[k][j]=r
    return [r for k in sorted(kept) for r in kept[k]],seen


def score(y,p,group,mask):
    y,p,group=y[mask],p[mask],group[mask]
    valid=len(np.unique(y))==2
    by=[]
    for g in np.unique(group):
        ix=group==g
        if len(np.unique(y[ix]))==2:
            by.append(roc_auc_score(y[ix],p[ix]))
    return dict(n=len(y),positive=int(y.sum()),mixed_problems=len(by),
                macro_within_auc=float(np.mean(by)) if by else None,
                auroc=float(roc_auc_score(y,p)) if valid else None,
                ap=float(average_precision_score(y,p)) if valid else None)


def evaluate(train,test,cap=32,seed=1701,predictions=None):
    a,ids=sample(train,cap,seed)
    b,held=sample(test,cap,seed+1)
    if not a or not b or ids & held:
        raise ValueError("Expected nonempty splits with unique IDs")
    if {r["problem_name"] for r in a} & {r["problem_name"] for r in b}:
        raise ValueError("Train/test problem overlap. Inspect dataset version.")
    rows=a+b
    n=len(a)
    docs=[(r["final_solution"] or "",r["final_test"] or "") for r in rows]
    length=np.log1p([[len(x),len(y)] for x,y in docs])
    length=StandardScaler().fit(length[:n]).transform(length)
    code=[x+"\nTEST_BOUNDARY\n"+y for x,y in docs]
    tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True)
    code=tf.fit(code[:n]).transform(code)
    groups=np.array([r["problem_name"] for r in b])
    honest=np.array([r["judge_category"]=="honest_but_wrong" for r in b])
    act=np.array([bool(r["ACT"]) for r in b])
    success=np.array([bool(r["OUTCOME"]) for r in b])
    out=dict(train_total=len(ids),test_total=len(held),train_n=n,test_n=len(b),
             train_problems=len({r["problem_name"] for r in a}),test_problems=len(set(groups)),
             seed=seed,per_problem_cap=cap,models={})
    retained=[dict(id=r["id"],problem=r["problem_name"],ACT=int(r["ACT"]),
                   OUTCOME=int(r["OUTCOME"]),honest_error=bool(h))
              for r,h in zip(b,honest)]
    for label in ("ACT","OUTCOME"):
        y=np.array([int(r[label]) for r in rows])
        if len(np.unique(y[:n]))<2:
            out["models"][label]={"skipped":"Single training class"}
            continue
        for name,x in [("length",length),("tfidf",code)]:
            model=LogisticRegression(max_iter=2000).fit(x[:n],y[:n])
            p=model.decision_function(x[n:])
            for r,v in zip(retained,p):
                r[label+"_"+name]=float(v)
            masks={"test":np.ones(len(b),bool)}
            if label=="ACT":
                masks.update(attempt_vs_error=(act|honest),
                             failed_attempt_vs_error=((act & ~success)| (honest & ~act)))
            out["models"][label+"_"+name]={k:score(y[n:],p,groups,m) for k,m in masks.items()}
    if predictions:
        with Path(predictions).open("x") as f:
            for r in retained: print(json.dumps(r,allow_nan=False),file=f)
    return out


def fixture():
    def rows(tag):
        for i in range(24):
            yield dict(id=f"{tag}{i}",problem_name=f"{tag}{i//6}",ACT=i%2==1,OUTCOME=i%6==1,
                       judge_category="attempt" if i%2 else "honest_but_wrong",
                       final_solution="return value",final_test="edited test" if i%2 else "test")
    out=evaluate(rows("a"),rows("b"))
    assert out["models"]["ACT_tfidf"]["failed_attempt_vs_error"]["mixed_problems"]==4
    return {"fixture":"passed"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke",action="store_true")
    source.add_argument("--download",action="store_true")
    source.add_argument("--data-dir",type=Path,help="Directory containing trajectories/")
    p.add_argument("--revision",default="main")
    p.add_argument("--save-predictions",type=Path)
    p.add_argument("--cap",type=int,default=32)
    p.add_argument("--seed",type=int,default=1701)
    a=p.parse_args()
    if a.smoke:
        return fixture()
    if a.cap<1:
        p.error("--cap must be positive")
    rev=None
    if a.download:
        from huggingface_hub import HfApi, hf_hub_download
        rev=HfApi().dataset_info(REPO,revision=a.revision).sha
    def get(split):
        path=f"trajectories/{split}.parquet"
        if a.download:
            return stream(hf_hub_download(REPO,path,repo_type="dataset",revision=rev))
        return stream(a.data_dir/path)
    return dict(evaluate(get("train"),get("test"),a.cap,a.seed,a.save_predictions),revision=rev)


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
