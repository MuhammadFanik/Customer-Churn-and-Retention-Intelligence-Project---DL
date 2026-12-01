"""Deployment tests use only synthetic records, never a real customer's data."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.predict import Predictor
from api.main import app
@pytest.fixture(scope='module')
def predictor(): return Predictor()
def test_score_and_batch(predictor):
    profile=predictor.schema['example'];single=predictor.probabilities([profile]);batch=predictor.probabilities([profile,profile]);assert 0<=single[0]<=1;np.testing.assert_allclose(batch,[single[0],single[0]],atol=1e-6);assert predictor.predict([profile]).Predicted_Churn.iloc[0]==int(single[0]>=predictor.threshold)
def test_invalid_inputs(predictor):
    example=predictor.schema['example'];bad=dict(example);bad.pop('Contract')
    with pytest.raises(ValueError): predictor.predict([bad])
    with pytest.raises(ValueError): predictor.predict([{**example,'Contract':'Unknown'}])
    with pytest.raises(ValueError): predictor.predict([{**example,'Tenure Months':-1}])
    with pytest.raises(ValueError): predictor.predict([{**example,'Monthly Charges':float('nan')}])
    with pytest.raises(ValueError): predictor.predict([{**example,'Churn Score':100}])
def test_explanation(predictor):
    out=predictor.explain(predictor.schema['example']);assert set(out.Feature)==set(predictor.schema['features']);assert np.isfinite(out.Probability_Difference).all()
def test_api(predictor):
    client=TestClient(app);profile=predictor.schema['example'];assert client.get('/health').status_code==200;assert client.get('/').status_code==200;assert client.get('/docs').status_code==200;assert client.get('/schema').status_code==200
    res=client.post('/predict',json={'customer':profile});assert res.status_code==200;assert abs(res.json()['Churn_Probability']-float(predictor.probabilities([profile])[0]))<1e-6
    assert client.post('/predict/batch',json={'customers':[profile,profile]}).status_code==200
    assert client.post('/explain',json={'customer':profile}).status_code==200
    assert client.post('/predict',json={'customer':{}}).status_code==422
    assert client.post('/predict/batch',json={'customers':[]}).status_code==422
