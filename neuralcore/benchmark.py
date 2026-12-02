"""Automated optimizer sweep with a majority baseline and numerical gradient audit."""
import argparse,json
from pathlib import Path
import numpy as np
from .train import train,Config,data
from .model import gradient_check
def run(out,epochs=40):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    _,_,_,y,_,yt=data()
    majority=np.bincount(y).argmax()
    results={"gradient_check":gradient_check(),"majority_accuracy":float(np.mean(yt==majority)),"runs":{}}
    for name,lr in (("sgd",.05),("momentum",.03),("adam",.01)):
        r=train(Config(optimizer=name,lr=lr,epochs=epochs),output=out/name)
        results["runs"][name]={k:v for k,v in r.items() if k!="history"}
    r=train(Config(depth=3,epochs=epochs),output=out/"deep-adam");results["runs"]["deep-adam"]={k:v for k,v in r.items() if k!="history"}
    results["deep_gradient_check"]=gradient_check(depth=3)
    (out/"benchmark.json").write_text(json.dumps(results,indent=2))
    return results
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="results");p.add_argument("--epochs",type=int,default=40);a=p.parse_args()
    r=run(a.out,a.epochs);print(json.dumps({"gradient_check":r["gradient_check"],"majority_accuracy":r["majority_accuracy"],"test_accuracy":{k:v["test_accuracy"] for k,v in r["runs"].items()}},indent=2))
