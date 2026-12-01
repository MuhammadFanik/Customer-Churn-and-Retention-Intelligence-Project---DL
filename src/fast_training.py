"""Explicit Torch training loop for Keras 3 models with the Torch backend.

The actual trainable tensors belong to the Keras model. We use Torch matrix
multiplication and optimizer steps directly to reduce Python overhead for small
CPU mini-batches. The exported model remains an ordinary .keras model. The
TensorFlow path uses model.fit instead; backend differences can change scores.
"""
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,precision_score,recall_score
from src.backend import keras

def run_fast(model,x,y,v,z,cfg,epochs,weights,probe=None,seed=42):
    """Train using BCE, optional class weights, L1/L2, dropout and clipnorm."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    x,y,v,z=[torch.as_tensor(a,dtype=torch.float32) for a in (x,y,v,z)]
    y=y.reshape(-1,1);z=z.reshape(-1,1)
    params=[w.value for w in model.trainable_weights]
    kernels=params[::2]
    if cfg['optimizer']=='adam': opt=torch.optim.Adam(params,lr=cfg['lr'],eps=1e-7)
    else: opt=torch.optim.SGD(params,lr=cfg['lr'],momentum=cfg['momentum'])
    def forward(data,training=False):
        for i in range(0,len(params),2):
            data=data@params[i]+params[i+1]
            if i==len(params)-2: return torch.sigmoid(data)
            data=F.leaky_relu(data,negative_slope=.01) if cfg['activation']=='leaky_relu' else F.relu(data)
            if cfg['dropout']: data=F.dropout(data,p=cfg['dropout'],training=training)
    def reg():
        # Keras regularizers attach to hidden kernels, not biases/output kernel.
        return sum(cfg['l1']*w.abs().sum()+cfg['l2']*w.square().sum() for w in kernels[:-1]) if cfg['l1'] or cfg['l2'] else 0.
    def measures(target,prob,loss):
        a=target.detach().numpy().ravel();b=prob.detach().numpy().ravel();pred=b>.5
        roc=keras.metrics.AUC(curve='ROC');pr=keras.metrics.AUC(curve='PR');roc.update_state(a,b);pr.update_state(a,b)
        return dict(loss=float(loss),accuracy=accuracy_score(a,pred),precision=precision_score(a,pred,zero_division=0),recall=recall_score(a,pred,zero_division=0),roc_auc=float(roc.result()),pr_auc=float(pr.result()))
    history={};best=-np.inf;best_state=None;wait=0
    for epoch in range(epochs):
        order=torch.randperm(len(x),generator=generator);pp=[];yy=[];ls=0.
        for idx in order.split(32):
            opt.zero_grad();actual=y[idx];p=forward(x[idx],True)
            bce=F.binary_cross_entropy(p,actual,reduction='none')
            if cfg['weighted']: bce=bce*torch.where(actual==1,weights[1],weights[0])
            loss=bce.mean()+reg();loss.backward()
            # Keras clipnorm clips each tensor individually, not the global norm.
            if cfg['clipnorm'] is not None:
                for par in params: torch.nn.utils.clip_grad_norm_([par],cfg['clipnorm'])
            opt.step();ls+=float(loss.detach())*len(idx);pp.append(p.detach());yy.append(actual)
        train=measures(torch.cat(yy),torch.cat(pp),ls/len(x))
        with torch.no_grad():
            vp=forward(v);vl=float(F.binary_cross_entropy(vp,z)+reg());val=measures(z,vp,vl)
        for k,value in {**train,**{'val_'+k:v for k,v in val.items()}}.items(): history.setdefault(k,[]).append(value)
        if probe is not None:
            p=forward(x[:32]);loss=F.binary_cross_entropy(p,y[:32]);gs=torch.autograd.grad(loss,params);norms=[float(g.norm()) for g in gs]
            probe.rows.append(dict(Epoch=epoch+1,Global_Raw_Norm=float(np.linalg.norm(norms)),Max_Tensor_Raw_Norm=max(norms),Tensors_Above_1=sum(n>1 for n in norms)))
        if cfg['early']:
            if val['pr_auc']>best:
                best=val['pr_auc'];best_state=[w.detach().clone() for w in params];wait=0
            else:
                wait+=1
                if wait>=5: break
    if cfg['early'] and best_state is not None:
        with torch.no_grad():
            for w,b in zip(params,best_state): w.copy_(b)
    return SimpleNamespace(history=history)
