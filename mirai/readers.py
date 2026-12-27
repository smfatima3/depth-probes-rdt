"""Small task-specific adaptations of three monitor ideas. See README for differences."""
import copy
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from torch import nn
import torch.nn.functional as F

KINDS=("last","mean","max","attention","ret","ret_no_dynamics","clr")


class Reader(nn.Module):
    def __init__(self,dim,kind):
        super().__init__()
        self.kind=kind
        if kind in ("ret","ret_no_dynamics"):
            self.enc=nn.GRU(dim,16,batch_first=True)
            self.read=nn.Linear(16,1)
            self.step=nn.Linear(16,16)
        elif kind=="clr":
            self.project=nn.Linear(dim,32)
            self.cls=nn.Parameter(torch.zeros(1,1,32))
            self.pos=nn.Parameter(torch.randn(1,9,32)*.02)
            self.block=nn.TransformerEncoderLayer(32,4,dim_feedforward=64,
                                                   dropout=0.,batch_first=True)
            self.read=nn.Linear(32+dim,1)
        else:
            self.project=nn.Sequential(nn.Linear(dim,100),nn.ReLU())
            self.key=nn.Linear(100,1)
            self.read=nn.Linear(100,1)

    def forward(self,x,teacher=None):
        loss=x.new_zeros(())
        if self.kind.startswith("ret"):
            h,_=self.enc(x)
            if self.kind=="ret" and teacher is not None:
                with torch.no_grad():
                    future=teacher(x)[0][:,1:]
                loss=F.l1_loss(self.step(h[:,:-1]),future)
            score=self.read(h[:,-1])
        elif self.kind=="clr":
            seq=torch.cat((self.cls.expand(len(x),-1,-1),self.project(x)),1)
            z=self.block(seq+self.pos)[:,0]
            score=self.read(torch.cat((z,x[:,-1]),1))
        else:
            h=self.project(x)
            per_step=self.read(h)
            if self.kind=="attention":
                score=(self.key(h).softmax(1)*per_step).sum(1)
            elif self.kind=="last":
                score=per_step[:,-1]
            elif self.kind=="mean":
                score=per_step.mean(1)
            elif self.kind=="max":
                score=per_step.amax(1)
            else:
                raise KeyError(self.kind)
        return score.flatten(),loss


def learn(kind,x,y,fit,temp,seed,epochs):
    if epochs<1:
        raise ValueError("positive epoch count required")
    torch.manual_seed(seed)
    mu=x[fit].mean((0,1),keepdims=True)
    sd=x[fit].std((0,1),keepdims=True).clip(min=1e-5)
    xx=torch.tensor((x-mu)/sd,dtype=torch.float32)
    yy=torch.tensor(y,dtype=torch.float32)
    model=Reader(x.shape[-1],kind)
    teacher=copy.deepcopy(model.enc).requires_grad_(False) if kind=="ret" else None
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    for _ in range(epochs):
        order=rng.permutation(np.flatnonzero(fit))
        for start in range(0,len(order),128):
            idx=order[start:start+128]
            logit,dyn=model(xx[idx],teacher)
            loss=F.binary_cross_entropy_with_logits(logit,yy[idx])+.1*dyn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if teacher is not None:
                with torch.no_grad():
                    for t,p in zip(teacher.parameters(),model.enc.parameters()):
                        t.lerp_(p,.01)
    model.eval()

    @torch.inference_mode()
    def predict(z):
        u=torch.tensor((z-mu)/sd,dtype=torch.float32)
        return torch.cat([model(batch)[0] for batch in u.split(256)]).numpy().astype(float)

    t=1.
    if np.unique(y[temp]).size==2:
        logits=predict(x[temp])
        def nll(logt):
            z=logits/np.exp(logt)
            return np.mean(np.logaddexp(0,z)-y[temp]*z)
        t=float(np.exp(minimize_scalar(nll,bounds=(-3.,3.),method="bounded").x))
    return lambda z:predict(z)/t,t


def train_readers(x,y,fit,temp,seed,epochs):
    torch.set_num_threads(1)
    scores,temps={},{}
    for kind in KINDS:
        model,t=learn(kind,x,y,fit,temp,seed,epochs)
        scores[kind]=model(x)
        temps[kind]=t
    return scores,temps
