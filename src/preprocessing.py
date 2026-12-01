"""Leakage-aware preprocessing: explicit pre-decision feature allowlist."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
ROOT=Path(__file__).resolve().parents[1]
NUMERIC=['Tenure Months','Monthly Charges','Total Charges']
CATEGORICAL=['Gender','Senior Citizen','Partner','Dependents','Phone Service','Multiple Lines','Internet Service','Online Security','Online Backup','Device Protection','Tech Support','Streaming TV','Streaming Movies','Contract','Paperless Billing','Payment Method']
FEATURES=NUMERIC+CATEGORICAL
TARGET='Churn Value'
def load_data(path=ROOT/'data/telco_churn.xlsx'):
    df=pd.read_excel(path)
    if df.CustomerID.duplicated().any(): raise ValueError('Duplicate customer IDs')
    return df

def clean_features(frame):
    missing=set(FEATURES)-set(frame.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    x=frame[FEATURES].copy()
    for col in NUMERIC: x[col]=pd.to_numeric(x[col],errors='coerce')
    # Blank total charges occur for new customers with zero tenure.
    x.loc[x['Total Charges'].isna() & x['Tenure Months'].eq(0),'Total Charges']=0
    if x[NUMERIC].isna().any().any() or not np.isfinite(x[NUMERIC].to_numpy()).all(): raise ValueError('Numeric values must be finite')
    if (x[NUMERIC]<0).any().any() or (x['Tenure Months']%1!=0).any(): raise ValueError('Nonnegative charges and integer tenure required')
    for col in CATEGORICAL:
        if x[col].isna().any(): raise ValueError(f'Missing category: {col}')
        x[col]=x[col].astype(str).str.strip()
    return x

def split_data(df):
    x,y=clean_features(df),df[TARGET].astype(int)
    a,t,ya,yt=train_test_split(x,y,test_size=.3,random_state=42,stratify=y)
    b,c,yb,yc=train_test_split(t,yt,test_size=.5,random_state=42,stratify=yt)
    assert not(set(a.index)&set(b.index) or set(a.index)&set(c.index) or set(b.index)&set(c.index))
    return a,b,c,ya,yb,yc

def fit_preprocessor(train):
    # Fit only on training rows. Full one-hot avoids ambiguous dropped reference categories.
    x=clean_features(train); e=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(x[CATEGORICAL]); s=StandardScaler().fit(x[NUMERIC])
    return dict(encoder=e,scaler=s,numerical_cols=NUMERIC,categorical_cols=CATEGORICAL,feature_order=NUMERIC+e.get_feature_names_out(CATEGORICAL).tolist(),categories={k:list(map(str,v)) for k,v in zip(CATEGORICAL,e.categories_)})

def transform(frame,artifact,scaling=True,strict=False):
    x=clean_features(frame)
    if strict:
        for k,v in artifact['categories'].items():
            if set(x[k])-set(v): raise ValueError(f'Unsupported category for {k}: {sorted(set(x[k])-set(v))}')
    n=artifact['scaler'].transform(x[NUMERIC]) if scaling else x[NUMERIC].to_numpy()
    return np.concatenate([n,artifact['encoder'].transform(x[CATEGORICAL])],axis=1).astype('float32')
