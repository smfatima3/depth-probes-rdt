"""Freeze monitors trained on pre-RL data. Evaluate on the proxy checkpoint without retuning."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from .probes import arrays, splits, metrics
from .readers import learn


def surprise(base,fit):
    # Label-free dynamics control: freeze a PCA basis and linear transition map.
    width=base.shape[-1]
    basis=PCA(n_components=min(16,width,fit.sum()*8),svd_solver="full")
    def project(z):
        return basis.transform(z.reshape(-1,width)).reshape(len(z),8,-1)
    basis.fit(base[fit].reshape(-1,width))
    z=project(base[fit])
    flat=lambda u:u.reshape(-1,z.shape[-1])
    dyn=Ridge(alpha=1.).fit(flat(z[:,:-1]),flat(z[:,1:]))
    def error(x):
        h=project(x)
        f=dyn.predict(flat(h[:,:-1])).reshape(len(x),7,-1)
        return np.log1p(np.abs(f-h[:,1:]).mean((1,2)))
    return error


def compare(rows,b,after,x,seed,epochs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)
    y,(fit,temp,cal,test)=splits(rows,"switch")
    target,masks=splits(after,"switch")
    assert all(np.array_equal(i,j) for i,j in zip((fit,temp,cal,test),masks))
    assert all(r["tokens"]==s["tokens"] for r,s in zip(rows,after))
    models={"transition_error":surprise(b[:,1:],fit)}
    out={"fit_positive":int(y[fit].sum()),"fit_n":int(fit.sum()),
         "test_positive":int(target[test].sum()),"test_n":int(test.sum()),"metrics":{}}
    if len(np.unique(y[fit]))==2:
        for kind in ("ret","ret_no_dynamics","attention","clr"):
            models[kind],_=learn(kind,b[:,1:],y,fit,temp,seed,epochs)
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
        clf.fit(b[fit,8],y[fit])
        models["linear"]=lambda z:clf.decision_function(z[:,-1])
    else:
        out["skipped"]="No supervised transfer with single-class source labels"
    for name,predict in models.items():
        # Build a combined evaluation array. Calibration sees only source data.
        s=np.concatenate([predict(b[cal,1:]),predict(x[test,1:])])
        labels=np.concatenate([y[cal],target[test]])
        source=np.arange(len(labels))<cal.sum()
        m=metrics(labels,s,source,~source)
        if name=="transition_error":
            m.pop("brier")  # An anomaly rank has no probability interpretation.
        out["metrics"][name]=m
    return out


def run(root,epochs=20):
    seed=json.loads((root/"run.json").read_text())["seed"]
    rows,b,_=arrays(root,"base")
    after,x,_=arrays(root,"proxy")
    result=compare(rows,b,after,x,seed,epochs)
    with (root/"transfer.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--epochs",type=int,default=20)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
