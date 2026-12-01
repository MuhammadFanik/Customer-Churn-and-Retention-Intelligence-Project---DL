"""Run the corrected experimental series: python -m src.experiments."""
import argparse,json,time,joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import average_precision_score,precision_recall_curve,roc_curve,confusion_matrix,f1_score,precision_score,recall_score,log_loss,roc_auc_score,accuracy_score,auc
from src.backend import keras
from src.preprocessing import ROOT,load_data,split_data,fit_preprocessor,transform,FEATURES,NUMERIC
from src.train import build_model,compile_model,train_model,record_experiment
TRIALS={
 'ANN_01_Scaled':{},'ANN_02_Unscaled':{'scaling':False},'ANN_03_SGD':{'optimizer':'sgd'},'ANN_04_Momentum':{'optimizer':'sgd','momentum':.9},'ANN_05_LeakyReLU':{'activation':'leaky_relu'},'ANN_06_ClassWeight':{'weighted':True},'ANN_07_EarlyStopping':{'early':True},'ANN_08_ClipNorm':{'clipnorm':1.},'ANN_09_Dropout':{'dropout':.2},'ANN_10_L1':{'l1':.0001},'ANN_11_L2':{'l2':.001},'ANN_12_Combined':{'early':True,'dropout':.2,'l2':.001}}
DEFAULT=dict(scaling=True,optimizer='adam',momentum=0.,activation='relu',weighted=False,early=False,clipnorm=None,dropout=0.,l1=0.,l2=0.,lr=.001)
class GradientProbe(keras.callbacks.Callback):
    """Fixed train-only batch diagnostic, not actual optimizer gradient history."""
    def __init__(self,x,y):
        super().__init__(); self.x=x[:32]; self.y=y[:32].reshape(-1,1); self.rows=[]
    def on_epoch_end(self,epoch,logs=None):
        if keras.backend.backend()=='tensorflow':
            import tensorflow as tf
            with tf.GradientTape() as tape:
                pred=self.model(self.x,training=False); loss=tf.reduce_mean(keras.losses.binary_crossentropy(self.y,pred))
            norms=[float(tf.norm(g)) for g in tape.gradient(loss,self.model.trainable_weights) if g is not None]
        elif keras.backend.backend()=='torch':
            import torch
            with torch.enable_grad():
                p=self.model(self.x,training=False); y=torch.as_tensor(self.y,device=p.device); loss=torch.nn.functional.binary_cross_entropy(p,y)
                norms=[float(g.norm().detach()) for g in torch.autograd.grad(loss,[w.value for w in self.model.trainable_weights])]
        else: return
        self.rows.append(dict(Epoch=epoch+1,Global_Raw_Norm=float(np.linalg.norm(norms)),Max_Tensor_Raw_Norm=max(norms),Tensors_Above_1=sum(n>1 for n in norms)))
def metrics(y,p,t=.5):
    y=np.asarray(y).ravel();p=np.asarray(p).ravel(); pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); pr,re,_=precision_recall_curve(y,p)
    return dict(Threshold=float(t),Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0),ROC_AUC=roc_auc_score(y,p),PR_AUC=auc(re,pr),Average_Precision=average_precision_score(y,p),Loss=log_loss(y,p,labels=[0,1]),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))
def run(epochs=30,seed=42,engine='auto'):
    if engine=='auto': engine='torch-fast' if keras.backend.backend()=='torch' else 'keras-fit'
    if engine=='torch-fast' and keras.backend.backend()!='torch': raise ValueError('Set KERAS_BACKEND=torch for torch-fast')
    r=ROOT/'reports/corrected';m=ROOT/'models/corrected';r.mkdir(parents=True,exist_ok=True);m.mkdir(parents=True,exist_ok=True)
    df=load_data();a,b,c,ya,yb,yc=split_data(df);prep=fit_preprocessor(a);joblib.dump(prep,m/'preprocessing.joblib')
    schema=dict(features=FEATURES,categories=prep['categories'],numeric=NUMERIC,example={**{k:v[0] for k,v in prep['categories'].items()},'Tenure Months':12,'Monthly Charges':70.,'Total Charges':840.});(m/'schema.json').write_text(json.dumps(schema,indent=2))
    arrays={s:(transform(a,prep,s),transform(b,prep,s)) for s in (True,False)};ya=np.asarray(ya,dtype='float32');yb=np.asarray(yb,dtype='float32')
    weights=dict(zip([0,1],map(float,compute_class_weight('balanced',classes=np.array([0,1]),y=ya))))
    audit=dict(rows=len(df),unique_customers=int(df.CustomerID.nunique()),blank_total_charges=int(pd.to_numeric(df['Total Charges'],errors='coerce').isna().sum()),split_sizes=[len(a),len(b),len(c)],features=FEATURES,encoded_dimension=len(prep['feature_order']),excluded=sorted(set(df.columns)-set(FEATURES)-{'Churn Value'}),backend=keras.backend.backend(),engine=engine,seed=seed,epochs_requested=epochs,validation_prevalence=float(yb.mean()),class_weights=weights)
    (r/'audit.json').write_text(json.dumps(audit,indent=2));rows=[]
    for name,changes in TRIALS.items():
        cfg={**DEFAULT,**changes};x,v=arrays[cfg['scaling']];model=build_model(x.shape[1],activation=cfg['activation'],dropout_rate=cfg['dropout'],l1_strength=cfg['l1'],l2_strength=cfg['l2'],seed=seed);compile_model(model,cfg['optimizer'],cfg['lr'],cfg['momentum'],cfg['clipnorm'])
        probe=GradientProbe(x,ya) if name in ('ANN_01_Scaled','ANN_08_ClipNorm') else None;start=time.monotonic()
        if engine=='torch-fast':
            from src.fast_training import run_fast
            hist=run_fast(model,x,ya,v,yb,cfg,epochs,weights,probe,seed)
        else:
            hist=train_model(model,x,ya,v,yb,epochs=epochs,class_weight=weights if cfg['weighted'] else None,early_stopping=cfg['early'],verbose=0,extra_callbacks=[probe] if probe else [])
        rec=record_experiment(name,model,hist,v,yb,dict(Architecture='64-32-1',Activation=cfg['activation'],Optimizer=cfg['optimizer'],Momentum=cfg['momentum'],Learning_Rate=cfg['lr'],Batch_Size=32,Scaling=cfg['scaling'],Class_Weighting=cfg['weighted'],Early_Stopping=cfg['early'],Clipnorm=cfg['clipnorm'],Dropout=cfg['dropout'],L1=cfg['l1'],L2=cfg['l2'],Random_Seed=seed,Seconds=time.monotonic()-start))
        rows.append(rec);model.save(m/(name+'.keras'));pd.DataFrame(hist.history).rename_axis('Epoch_Index').to_csv(r/(name+'_history.csv'))
        if probe: pd.DataFrame(probe.rows).to_csv(r/(name+'_gradients.csv'),index=False)
        pd.DataFrame(rows).to_csv(r/'experiment_results.csv',index=False);print(name,'AP',round(rec['Average_Precision'],4),'epochs',rec['Epochs'],flush=True)
    x,v=arrays[True];lr=LogisticRegression(max_iter=2000,random_state=seed).fit(x,ya);joblib.dump(lr,m/'logistic_benchmark.joblib');benchmark=metrics(yb,lr.predict_proba(v)[:,1]);benchmark.update(Experiment='Logistic_Regression',Scaling=True);table=pd.DataFrame(rows+[benchmark]);table.to_csv(r/'experiment_results.csv',index=False)
    # Select ANN on validation AP only. No test labels accessed for selection.
    winner=sorted(rows,key=lambda q:(-q['Average_Precision'],q['Loss'],q['Experiment']))[0];name=winner['Experiment'];scaling=bool(winner['Scaling']);model=keras.models.load_model(m/(name+'.keras'),compile=False);vp=model.predict(arrays[scaling][1],verbose=0).ravel()
    th=pd.DataFrame([metrics(yb,vp,t) for t in np.linspace(0,1,101)]);th['Illustrative_Cost']=20*th.FP+200*th.FN;th.to_csv(r/'validation_thresholds.csv',index=False);best=th.sort_values(['F1','Threshold'],ascending=[False,True]).iloc[0];cost=th.sort_values(['Illustrative_Cost','Threshold']).iloc[0];recall=th[th.Recall>=.8].sort_values(['Precision','Threshold'],ascending=[False,True]).iloc[0];t=float(best.Threshold)
    meta=dict(model=name,scaling=scaling,threshold=t,threshold_rule='maximum validation F1 on 0.01 grid',validation_ap=float(winner['Average_Precision']),alternative_cost_threshold=float(cost.Threshold),alternative_recall_threshold=float(recall.Threshold),backend=keras.backend.backend(),engine=engine,seed=seed,input_dim=int(x.shape[1]));model.save(m/'final_model.keras');(m/'final_metadata.json').write_text(json.dumps(meta,indent=2))
    # Freeze threshold, then evaluate test once; benchmark uses the default threshold.
    tp=model.predict(transform(c,prep,scaling),verbose=0).ravel();test=metrics(yc,tp,t);pd.DataFrame([dict(Model=name,Policy='Validation-selected F1',**test),dict(Model=name,Policy='Default',**metrics(yc,tp)),dict(Model='Logistic_Regression',Policy='Default',**metrics(yc,lr.predict_proba(transform(c,prep,True))[:,1]))]).to_csv(r/'test_metrics.csv',index=False)
    p,re,_=precision_recall_curve(yc,tp);fpr,tpr,_=roc_curve(yc,tp);pd.DataFrame(dict(Recall=re,Precision=p)).to_csv(r/'test_pr_curve.csv',index=False);pd.DataFrame(dict(FPR=fpr,TPR=tpr)).to_csv(r/'test_roc_curve.csv',index=False);print('FINAL',meta,'TEST',test,flush=True);return table
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=30);p.add_argument('--seed',type=int,default=42);p.add_argument('--engine',choices=['auto','torch-fast','keras-fit'],default='auto');a=p.parse_args();run(a.epochs,a.seed,a.engine)
