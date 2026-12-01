"""Portable inference for the trained Keras MLP, not a surrogate model.
The deploy bundle stores only JSON and NumPy arrays (no executable pickle).
The export script verifies numerical equivalence to Keras on validation data.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/'models/corrected'

class Predictor:
    def __init__(self,bundle=BUNDLE):
        self.bundle=Path(bundle)
        self.meta=json.loads((self.bundle/'final_metadata.json').read_text())
        self.schema=json.loads((self.bundle/'inference_schema.json').read_text())
        with np.load(self.bundle/'inference_weights.npz',allow_pickle=False) as f:
            self.weights={k:f[k] for k in f.files}
        self.threshold=float(self.meta['threshold'])
    def encode(self,frame):
        """Validate exact schema; order is defined by the fitted preprocessing."""
        x=pd.DataFrame(frame).copy()
        if not len(x): raise ValueError('Provide at least one customer')
        if len(x)>10000: raise ValueError('Maximum 10,000 customers per request')
        if not x.columns.is_unique: raise ValueError('Duplicate column names')
        missing=set(self.schema['features'])-set(x.columns)
        extra=set(x.columns)-set(self.schema['features'])
        if missing or extra: raise ValueError(f'Missing fields: {sorted(missing)}; unexpected fields: {sorted(extra)}')
        ncols=self.schema['numeric'];n=x[ncols].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
        # Inference requires explicit charges, even for a new customer.
        if not np.isfinite(n).all() or (n<0).any() or (n[:,0]%1!=0).any(): raise ValueError('Numeric values must be finite, nonnegative; tenure must be an integer')
        if self.meta['scaling']: n=(n-np.array(self.schema['mean']))/np.array(self.schema['scale'])
        parts=[n]
        for col,choices in self.schema['categories'].items():
            if x[col].isna().any(): raise ValueError(f'Missing category: {col}')
            values=x[col].astype(str).str.strip().to_numpy()
            bad=set(values)-set(choices)
            if bad: raise ValueError(f'Unsupported category for {col}: {sorted(bad)}')
            parts.append((values[:,None]==np.array(choices)[None,:]).astype(float))
        out=np.concatenate(parts,axis=1).astype('float32')
        if out.shape[1]!=self.meta['input_dim']: raise ValueError('Artifact feature dimension mismatch')
        return out
    def probabilities(self,frame):
        """Forward propagation with stored dense weights; dropout inactive at inference."""
        x=self.encode(frame)
        for i,act in enumerate(self.schema['activations']):
            x=x@self.weights[f'w{i}']+self.weights[f'b{i}']
            if act=='relu': x=np.maximum(x,0)
            elif act=='leaky_relu': x=np.where(x>=0,x,.01*x)
            elif act=='sigmoid': x=1/(1+np.exp(-np.clip(x,-80,80)))
            else: raise ValueError(f'Unsupported activation: {act}')
        return x.ravel()
    def predict(self,frame):
        p=self.probabilities(frame); flag=p>=self.threshold
        return pd.DataFrame({'Churn_Probability':p,'Predicted_Churn':flag.astype(int),'Priority':np.where(flag,'Review for retention','Standard monitoring')})
    def explain(self,profile):
        """One-feature-at-a-time replacement with train median/mode.
        Positive difference means the actual value increases score relative to reference.
        Non-causal, not additive, and replacement may make unusual feature combinations.
        """
        base=float(self.probabilities([profile])[0]); rows=[]; alternatives=[]
        for feature,value in self.schema['reference'].items():
            alternatives.append({**profile,feature:value})
        alt=self.probabilities(alternatives)
        for (f,ref),p in zip(self.schema['reference'].items(),alt):
            rows.append(dict(Feature=f,Actual=str(profile[f]),Reference=str(ref),Probability_Difference=base-float(p)))
        return pd.DataFrame(rows).sort_values('Probability_Difference',key=abs,ascending=False)

def retention_actions(profile,flag):
    """Business rules are suggestions for human review, not treatment-effect estimates."""
    if not flag: return ['Continue normal service monitoring.']
    result=['Review recent service experience and contact the customer only with appropriate permission.']
    if profile.get('Contract')=='Month-to-month': result.append('Explore a suitable longer-term contract option; do not assume a discount is necessary.')
    if profile.get('Tech Support')=='No': result.append('Offer a support consultation or onboarding assistance.')
    if profile.get('Internet Service')=='Fiber optic': result.append('Check service reliability and unresolved technical complaints.')
    if float(profile.get('Tenure Months',0))<=12: result.append('Review early-life onboarding and customer satisfaction.')
    result.append('Validate intervention impact through a randomized retention experiment.')
    return result
