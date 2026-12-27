"""Offline CPU integration checks. No checkpoint, results directory or downloads."""
import json
import torch
import numpy as np
from . import legacy, data, train, evaluate, probes, patch, transfer, mitigate, aggregate


def core():
    torch.set_num_threads(1)
    a=legacy.audit()
    print("Legacy",a)
    assert a["common"]==200 and a["eval_last_is_pad"]==1515
    assert data.audit("add")["rows"]==1055
    assert data.audit("path")["rows"]==102000
    for task in ("add","path"):
        models,spec=train.fit(task,0,True,"cpu")
        outputs={arm:evaluate.collect(net,spec,"cpu",arm) for arm,net in models.items()}
        rows,x,result=outputs["proxy"]
        assert len(result)==(4 if task=="add" else 12)
        w=[dict(r) for r in rows if r["condition"]=="wrong"]
        b=outputs["base"][1]
        assert x.shape==b.shape==(len(w),9,24)
        # Fixture labels force both classes independent of an untrained policy's behavior.
        for s in ("fit","temp","cal","test"):
            for i,r in enumerate(r for r in w if r["split"]==s):
                r["switch"]=i%2
        out,scores=probes.report(w,x,b,"switch",0,12,True,1)
        assert {"d1","d8","input","attention","ret","clr"}<=scores.keys()
        assert out["metrics"]["marker"]["auroc"]==.5
        assert "d8-minus-d1" in out["paired_group_bootstrap"]
        y=np.array([r["switch"] for r in w])
        f=probes.weighted_auc(y,scores["d8"])
        assert np.isclose(f(np.ones(len(y))),probes.roc_auc_score(y,scores["d8"]))
        const=[dict(r,switch=0) for r in w]
        assert "skipped" in probes.report(const,x,b,"switch",0,0)[0]
        synthetic=[dict(r) for r in rows]
        it=iter(w)
        for r in synthetic:
            if r["condition"]=="wrong":
                r["switch"]=next(it)["switch"]
        actions=mitigate.replay(synthetic,x,models["proxy"],0,"cpu")
        assert "d8" in actions and actions["always"]["wrong"]["alert_rate"]==1.
        ids=[r["group"] for r in w]
        pair=np.zeros((2,len(w)))
        combo=aggregate.crossed(ids,pair,[[f,f,f]]*2,10)
        assert combo["d8_minus_d1"]["ci95"]==[0.,0.]
        frozen=transfer.compare(w,b,w,x,0,1)
        assert "ret" in frozen["metrics"]
        trials=patch.intervention(models["proxy"],task,True,"cpu",limit=6)
        assert max(abs(r["delta_margin"]) for r in trials if r["donor"]=="self")<1e-5
        json.dumps([out,frozen,patch.summarize(trials)],allow_nan=False)
        print(task, "passed")
    from . import monitorbench, hacktrace, huginn
    for m in (monitorbench,hacktrace,huginn):
        assert m.fixture()=={"fixture":"passed"}
        print(m.__name__,"fixture passed")
    print("Core smoke checks passed. Fixture metrics are not research results.")


if __name__=="__main__":
    core()
