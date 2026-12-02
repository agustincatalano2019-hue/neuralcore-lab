"""Multilayer perceptron with explicit gradients and optimizer state."""
import numpy as np

def softmax(z):
    z=z-z.max(axis=1,keepdims=True)
    e=np.exp(z);return e/e.sum(axis=1,keepdims=True)

class MLP:
    def __init__(self,inputs,hidden,outputs,seed=42):
        rng=np.random.default_rng(seed)
        self.params={"W1":rng.normal(0,np.sqrt(2/inputs),(inputs,hidden)),
                     "b1":np.zeros(hidden),"W2":rng.normal(0,np.sqrt(2/hidden),(hidden,outputs)),
                     "b2":np.zeros(outputs)}
    def forward(self,x):
        p=self.params;z=x@p["W1"]+p["b1"];h=np.maximum(z,0)
        return z,h,h@p["W2"]+p["b2"]
    def predict(self,x):return self.forward(x)[2].argmax(axis=1)
    def loss_grad(self,x,y,l2=0):
        p=self.params;z,h,logits=self.forward(x)
        shifted=logits-logits.max(axis=1,keepdims=True)
        loss=np.mean(np.log(np.exp(shifted).sum(axis=1))-shifted[np.arange(len(y)),y])
        loss+=.5*l2*(np.sum(p["W1"]**2)+np.sum(p["W2"]**2))
        d=softmax(logits);d[np.arange(len(y)),y]-=1;d/=len(y)
        dh=(d@p["W2"].T)*(z>0)
        return float(loss),{"W2":h.T@d+l2*p["W2"],"b2":d.sum(axis=0),
                            "W1":x.T@dh+l2*p["W1"],"b1":dh.sum(axis=0)}
class DeepMLP:
    """Arbitrary-depth dense network, with explicit reverse-mode differentiation."""
    def __init__(self,inputs,width,outputs,depth=3,seed=42):
        rng=np.random.default_rng(seed);dims=[inputs]+[width]*depth+[outputs]
        self.layers=len(dims)-1;self.params={}
        for i,(a,b) in enumerate(zip(dims,dims[1:]),1):
            self.params[f"W{i}"]=rng.normal(0,np.sqrt(2/a),(a,b))
            self.params[f"b{i}"]=np.zeros(b)
    def forward(self,x):
        states=[x];pre=[]
        for i in range(1,self.layers+1):
            z=states[-1]@self.params[f"W{i}"]+self.params[f"b{i}"];pre.append(z)
            states.append(np.maximum(z,0) if i<self.layers else z)
        return states,pre
    def predict(self,x):return self.forward(x)[0][-1].argmax(axis=1)
    def loss_grad(self,x,y,l2=0):
        states,pre=self.forward(x);logits=states[-1];shifted=logits-logits.max(axis=1,keepdims=True)
        loss=np.mean(np.log(np.exp(shifted).sum(axis=1))-shifted[np.arange(len(y)),y])
        loss+=.5*l2*sum(np.sum(v*v) for k,v in self.params.items() if k.startswith("W"))
        d=softmax(logits);d[np.arange(len(y)),y]-=1;d/=len(y);g={}
        for i in range(self.layers,0,-1):
            w=self.params[f"W{i}"];g[f"W{i}"]=states[i-1].T@d+l2*w;g[f"b{i}"]=d.sum(axis=0)
            if i>1:d=(d@w.T)*(pre[i-2]>0)
        return float(loss),g

class Optimizer:
    def __init__(self,kind,lr,params):
        if kind not in ("sgd","momentum","adam"): raise ValueError("unknown optimizer")
        self.kind=kind;self.lr=lr;self.t=0
        self.m={k:np.zeros_like(v) for k,v in params.items()};self.v={k:np.zeros_like(v) for k,v in params.items()}
    def step(self,params,grads):
        self.t+=1
        for k in params:
            g=grads[k]
            if self.kind=="sgd": update=g
            elif self.kind=="momentum":
                self.m[k]=.9*self.m[k]+g;update=self.m[k]
            else:
                self.m[k]=.9*self.m[k]+.1*g
                self.v[k]=.999*self.v[k]+.001*g*g
                update=(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)
            params[k]-=self.lr*update

def gradient_check(seed=17,depth=1):
    rng=np.random.default_rng(seed);model=MLP(4,5,3,seed) if depth==1 else DeepMLP(4,5,3,depth,seed)
    x=rng.normal(size=(6,4));y=np.array([0,1,2,1,0,2]);_,g=model.loss_grad(x,y,.01)
    errors=[];eps=1e-5
    for k,p in model.params.items():
        for idx in np.ndindex(p.shape):
            old=p[idx];p[idx]=old+eps;a=model.loss_grad(x,y,.01)[0]
            p[idx]=old-eps;b=model.loss_grad(x,y,.01)[0];p[idx]=old
            numerical=(a-b)/(2*eps)
            errors.append(abs(numerical-g[k][idx])/max(1,abs(numerical),abs(g[k][idx])))
    return {"coordinates":len(errors),"max_scaled_error":max(errors),"passed":bool(max(errors)<1e-6)}
