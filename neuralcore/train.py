"""Data split, training loop, validation-only selection and final held-out scoring."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import json,time
from pathlib import Path
from dataclasses import dataclass,asdict
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score
from .model import MLP,DeepMLP,Optimizer,gradient_check
@dataclass(frozen=True)
class Config:
    optimizer:str="adam"
    lr:float=.01
    hidden:int=64
    epochs:int=40
    batch:int=64
    seed:int=42
    l2:float=.0001
    depth:int=1
    def validate(self):
        if self.optimizer not in ("sgd","momentum","adam"):raise ValueError("invalid optimizer")
        for k,lo,hi in [("hidden",8,128),("depth",1,4),("epochs",1,100),("batch",8,256),("seed",0,100000)]:
            v=getattr(self,k)
            if type(v) is not int or not lo<=v<=hi:raise ValueError(f"invalid {k}")
        for k,lo,hi in [("lr",.0001,.1),("l2",0,.1)]:
            v=getattr(self,k)
            if type(v) not in (int,float) or not lo<=v<=hi:raise ValueError(f"invalid {k}")
        return self
def data(seed=42):
    d=load_digits();x=d.data.astype(np.float64)/16;y=d.target
    a,t,b,u=train_test_split(x,y,test_size=.2,random_state=seed,stratify=y)
    tr,va,yt,yv=train_test_split(a,b,test_size=.25,random_state=seed,stratify=b)
    return tr,va,t,yt,yv,u
def train(config,progress=lambda e:None,cancel=lambda:False,output=None):
    c=config.validate();x,v,t,y,yv,yt=data(c.seed)
    model=MLP(x.shape[1],c.hidden,10,c.seed) if c.depth==1 else DeepMLP(x.shape[1],c.hidden,10,c.depth,c.seed);opt=Optimizer(c.optimizer,c.lr,model.params)
    rng=np.random.default_rng(c.seed);history=[];best=None;best_loss=float("inf");start=time.perf_counter()
    for epoch in range(1,c.epochs+1):
        if cancel():raise InterruptedError("training cancelled")
        order=rng.permutation(len(x))
        for i in range(0,len(x),c.batch):
            ids=order[i:i+c.batch];_,g=model.loss_grad(x[ids],y[ids],c.l2);opt.step(model.params,g)
        val_loss=model.loss_grad(v,yv)[0];train_loss=model.loss_grad(x,y)[0]
        if not np.isfinite(val_loss):raise FloatingPointError("nonfinite loss")
        row={"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
             "train_accuracy":float(np.mean(model.predict(x)==y)),"val_accuracy":float(np.mean(model.predict(v)==yv))}
        if val_loss<best_loss:
            best_loss=val_loss;best={k:p.copy() for k,p in model.params.items()};best_epoch=epoch
        history.append(row);progress(row)
    model.params=best;pred=model.predict(t)
    result={"config":asdict(c),"sizes":{"train":len(x),"validation":len(v),"test":len(t)},
            "best_epoch":best_epoch,"test_accuracy":float(np.mean(pred==yt)),"macro_f1":float(f1_score(yt,pred,average="macro")),
            "test_loss":model.loss_grad(t,yt)[0],"confusion_matrix":confusion_matrix(yt,pred,labels=range(10)).tolist(),
            "history":history,"elapsed_seconds":time.perf_counter()-start}
    if output:
        out=Path(output);out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"weights.npz",**model.params)
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
    return result
