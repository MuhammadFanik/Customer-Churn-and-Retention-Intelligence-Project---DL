import numpy as np
from src.preprocessing import load_data,split_data,fit_preprocessor,transform,FEATURES

def test_split_and_feature_pipeline():
    df=load_data();a,b,c,ya,yb,yc=split_data(df);assert (len(a),len(b),len(c))==(4930,1056,1057);assert not {'Churn Score','CLTV','Churn Value','Churn Reason','Churn Label'}&set(FEATURES);assert a.index.equals(ya.index) and b.index.equals(yb.index) and c.index.equals(yc.index);assert abs(ya.mean()-yb.mean())<.01
    prep=fit_preprocessor(a);s=transform(a,prep);u=transform(a,prep,False);assert s.shape==u.shape;assert np.isfinite(s).all();np.testing.assert_allclose(s[:,3:],u[:,3:]);np.testing.assert_allclose(s[:,:3].mean(0),0,atol=1e-6)
