"""Export Keras weights to portable inference and explain on validation only."""
import json,joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from src.backend import keras
from src.preprocessing import ROOT,load_data,split_data,transform,NUMERIC,FEATURES
from src.predict import Predictor

def run():
    m=ROOT/'models/corrected';r=ROOT/'reports/corrected';prep=joblib.load(m/'preprocessing.joblib');meta=json.loads((m/'final_metadata.json').read_text());schema=json.loads((m/'schema.json').read_text());a,b,_,ya,yb,_=split_data(load_data());model=keras.models.load_model(m/'final_model.keras',compile=False)
    # The architecture is limited to Dense, ReLU/LeakyReLU and Dropout; export explicitly.
    weights={};activations=[];i=-1
    for layer in model.layers:
        if isinstance(layer,keras.layers.Dense):
            i+=1;w,bias=layer.get_weights();weights[f'w{i}']=w;weights[f'b{i}']=bias;activations.append(layer.activation.__name__)
        elif isinstance(layer,keras.layers.Activation): activations[i]=layer.activation.__name__
        elif isinstance(layer,keras.layers.LeakyReLU): activations[i]='leaky_relu'
        elif isinstance(layer,keras.layers.Dropout): pass
        else: raise ValueError(f'Unsupported layer {layer}')
    reference={k:(float(a[k].median()) if k in NUMERIC else str(a[k].mode().iloc[0])) for k in FEATURES}
    schema.update(mean=prep['scaler'].mean_.tolist(),scale=prep['scaler'].scale_.tolist(),activations=activations,reference=reference)
    # Use a coherent synthetic profile, not a customer record from the workbook.
    schema['example']={**reference,'Tenure Months':12,'Monthly Charges':70.,'Total Charges':840.,'Contract':'Month-to-month'}
    (m/'inference_schema.json').write_text(json.dumps(schema,indent=2));np.savez_compressed(m/'inference_weights.npz',**weights)
    predictor=Predictor(m);actual=model.predict(transform(b,prep,meta['scaling']),verbose=0).ravel();portable=predictor.probabilities(b)
    np.testing.assert_allclose(actual,portable,rtol=1e-5,atol=1e-6)
    parity=dict(validation_rows=len(b),maximum_absolute_error=float(np.max(np.abs(actual-portable))),threshold_agreement=float(np.mean((actual>=meta['threshold'])==(portable>=meta['threshold']))),status='PASS');(r/'inference_parity.json').write_text(json.dumps(parity,indent=2))
    # Grouped permutation importance shuffles raw features, not one-hot columns independently.
    base=average_precision_score(yb,portable);rng=np.random.default_rng(42);rows=[]
    for feature in FEATURES:
        drops=[]
        for _ in range(5):
            shuffled=b.copy();shuffled[feature]=rng.permutation(shuffled[feature].to_numpy());drops.append(base-average_precision_score(yb,predictor.probabilities(shuffled)))
        rows.append(dict(Feature=feature,Mean_AP_Drop=float(np.mean(drops)),STD_AP_Drop=float(np.std(drops))))
    pd.DataFrame(rows).sort_values('Mean_AP_Drop',ascending=False).to_csv(r/'permutation_importance.csv',index=False)
    predictor.explain(schema['example']).to_csv(r/'example_explanation.csv',index=False)
    # Exploratory subgroup metrics on validation: not a fairness certification.
    from sklearn.metrics import recall_score,precision_score
    groups=[];pred=portable>=meta['threshold'];y=np.asarray(yb)
    for feature in ['Gender','Senior Citizen']:
        for value in b[feature].unique():
            mask=b[feature].to_numpy()==value;groups.append(dict(Feature=feature,Group=value,N=int(mask.sum()),Positive_Rate=float(y[mask].mean()),Flag_Rate=float(pred[mask].mean()),Recall=recall_score(y[mask],pred[mask],zero_division=0),Precision=precision_score(y[mask],pred[mask],zero_division=0)))
    pd.DataFrame(groups).to_csv(r/'validation_subgroups.csv',index=False)
    print('EXPORT',parity,flush=True)
if __name__=='__main__': run()
