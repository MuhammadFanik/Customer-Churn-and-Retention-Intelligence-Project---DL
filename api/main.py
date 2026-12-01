"""FastAPI service for the frozen neural network. Run uvicorn api.main:app."""
from functools import lru_cache
from typing import Any
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from src.predict import Predictor,retention_actions

app=FastAPI(title='Customer Churn & Retention Intelligence',version='1.0.0',description='Educational IBM Telco sample-data neural-network demonstration. No customer data is stored by this application.')
@lru_cache(maxsize=1)
def get_predictor(): return Predictor()
class CustomerRequest(BaseModel):
    customer: dict[str,Any]
class BatchRequest(BaseModel):
    customers:list[dict[str,Any]]=Field(min_length=1,max_length=1000)

def predictor_or_503():
    try: return get_predictor()
    except (OSError,ValueError,KeyError) as e: raise HTTPException(503,'Inference artifacts unavailable. See the local setup guide.') from e
@app.get('/health')
def health():
    p=predictor_or_503();return {'status':'ok','model':p.meta['model']}
@app.get('/schema')
def schema():
    p=predictor_or_503();return {'features':p.schema['features'],'numeric':p.schema['numeric'],'categories':p.schema['categories'],'example':p.schema['example'],'threshold':p.threshold}
@app.post('/predict')
def predict(body:CustomerRequest):
    p=predictor_or_503()
    try:
        result=p.predict([body.customer]).iloc[0].to_dict();result['Churn_Probability']=float(result['Churn_Probability']);result['Predicted_Churn']=int(result['Predicted_Churn']);result['Threshold']=p.threshold;result['Retention_Actions']=retention_actions(body.customer,result['Predicted_Churn']);return result
    except (ValueError,TypeError) as e: raise HTTPException(422,str(e)) from e
@app.post('/predict/batch')
def batch(body:BatchRequest):
    p=predictor_or_503()
    try: return {'threshold':p.threshold,'predictions':p.predict(body.customers).to_dict('records')}
    except (ValueError,TypeError) as e: raise HTTPException(422,str(e)) from e
@app.post('/explain')
def explain(body:CustomerRequest):
    p=predictor_or_503()
    try: return {'method':'Train-reference one-feature replacement; not causal or additive','factors':p.explain(body.customer).to_dict('records')}
    except (ValueError,TypeError) as e: raise HTTPException(422,str(e)) from e
@app.get('/',response_class=HTMLResponse,include_in_schema=False)
def home():
    return r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Retention Intelligence</title><style>body{font:16px system-ui;max-width:960px;margin:40px auto;padding:0 20px;background:#f3f6fa;color:#14243a}form{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;background:white;padding:24px;border-radius:12px}label{display:grid;gap:5px}input,select,button{font:inherit;padding:9px;border:1px solid #cbd5e1;border-radius:6px}button{background:#125b78;color:white;cursor:pointer}pre{white-space:pre-wrap;background:white;padding:18px;border-radius:12px}a{color:#125b78}</style></head><body><h1>Customer Churn & Retention Intelligence</h1><p>Interactive neural-network demonstration · <a href="/docs">API documentation</a></p><p>Use synthetic customer details only. Scores are not calibrated guarantees or causal predictions.</p><form id="form"></form><h2>Prediction</h2><pre id="result">Enter a customer profile.</pre><script>const form=document.querySelector('#form'),result=document.querySelector('#result');fetch('/schema').then(r=>{if(!r.ok)throw Error('Model unavailable');return r.json()}).then(s=>{for(const k of s.features){const l=document.createElement('label');l.textContent=k;const el=document.createElement(s.numeric.includes(k)?'input':'select');el.name=k;if(el.tagName==='INPUT'){el.type='number';el.min='0';el.step=k==='Tenure Months'?'1':'0.01';el.required=true}else{for(const v of s.categories[k]){const o=document.createElement('option');o.value=v;o.textContent=v;el.append(o)}}el.value=s.example[k];l.append(el);form.append(l)}const btn=document.createElement('button');btn.textContent='Predict churn';form.append(btn);form.onsubmit=async e=>{e.preventDefault();const customer={};for(const [k,v] of new FormData(form))customer[k]=s.numeric.includes(k)?Number(v):v;try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({customer})});const d=await r.json();result.textContent=r.ok?`Churn probability: ${(d.Churn_Probability*100).toFixed(1)}%\nThreshold: ${(d.Threshold*100).toFixed(0)}%\n${d.Priority}\n\n${d.Retention_Actions.join('\n')}`:JSON.stringify(d,null,2)}catch(err){result.textContent=String(err)}}}).catch(e=>result.textContent=String(e))</script></body></html>'''
