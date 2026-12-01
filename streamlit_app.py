"""Recruiter-facing dashboard. Run: streamlit run streamlit_app.py."""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.predict import Predictor,retention_actions
ROOT=Path(__file__).resolve().parent
REPORTS=ROOT/'reports/corrected'
st.set_page_config(page_title='Retention Intelligence',page_icon='📊',layout='wide')
st.title('Customer Churn & Retention Intelligence')
st.caption('IBM Telco sample dataset · Deep learning · Reproducible experiments · Portfolio demonstration')
@st.cache_resource
def load_predictor(): return Predictor()
try: p=load_predictor()
except (OSError,ValueError,KeyError): st.error('Model bundle missing. Run the setup and export commands in docs/LOCAL_SETUP_GUIDE.md.');st.stop()
st.sidebar.markdown('### Model information')
st.sidebar.write(p.meta['model']);st.sidebar.write(f'Decision threshold: {p.threshold:.0%}');st.sidebar.write(f'Encoded features: {p.meta["input_dim"]}')
st.sidebar.caption('Synthetic inputs only. No real customer data. This model is not a production retention policy.')
page=st.sidebar.radio('Navigate',['Overview','Individual prediction','Batch prediction','Model performance','Explainability'])
if page=='Overview':
    audit=pd.read_json(REPORTS/'audit.json',typ='series');test=pd.read_csv(REPORTS/'test_metrics.csv').iloc[0];c=st.columns(4);c[0].metric('Sample customers',f'{audit["rows"]:,}');c[1].metric('Churn prevalence','26.54%');c[2].metric('Held-out average precision',f'{test.Average_Precision:.3f}');c[3].metric('Held-out recall',f'{test.Recall:.1%}')
    st.subheader('From data to retention decisions');st.markdown('**Cleaned features → train-only preprocessing → 64/32-neuron ANN → validation threshold → risk prioritization**')
    st.info('Churn Score and CLTV were excluded because their pre-churn availability was not established. The original work is preserved as a historical comparison, not the deployed model.')
    st.write('This demo estimates churn propensity and suggests human-review actions. It does not estimate whether a specific intervention will prevent churn.')
    st.subheader('Train / validation / test');st.bar_chart(pd.DataFrame({'Customers':audit['split_sizes']},index=['Train','Validation','Test']))
elif page=='Individual prediction':
    st.subheader('Enter a synthetic customer profile')
    profile={}
    with st.form('customer'):
        cols=st.columns(3)
        for i,k in enumerate(p.schema['features']):
            with cols[i%3]:
                ex=p.schema['example'][k]
                if k in p.schema['numeric']:
                    profile[k]=st.number_input(k,min_value=0,value=int(ex),step=1) if k=='Tenure Months' else st.number_input(k,min_value=0.0,value=float(ex),step=1.0)
                else:
                    opts=p.schema['categories'][k];profile[k]=st.selectbox(k,opts,index=opts.index(ex) if ex in opts else 0)
        submit=st.form_submit_button('Predict churn',type='primary')
    if submit:
        try:
            result=p.predict([profile]).iloc[0];c=st.columns(3);c[0].metric('Churn score',f'{result.Churn_Probability:.1%}');c[1].metric('Decision threshold',f'{p.threshold:.0%}');c[2].metric('Decision','Review' if result.Predicted_Churn else 'Monitor');st.progress(float(result.Churn_Probability));st.subheader('Retention suggestions')
            for action in retention_actions(profile,result.Predicted_Churn): st.write('• '+action)
            st.subheader('Local sensitivity');ex=p.explain(profile);st.bar_chart(ex.head(8).set_index('Feature')['Probability_Difference']);st.dataframe(ex,hide_index=True,use_container_width=True);st.caption('Actual score minus score after replacing one feature with its training median or mode. Not causal, not additive; combinations may be unrealistic.')
        except (ValueError,TypeError) as e: st.error(str(e))
elif page=='Batch prediction':
    st.subheader('Score synthetic customer profiles');template=pd.DataFrame([p.schema['example']])[p.schema['features']];st.download_button('Download CSV template',template.to_csv(index=False),'customer_template.csv','text/csv');file=st.file_uploader('Upload CSV (maximum 10,000 rows)',type='csv');st.caption('Do not upload real customer identifiers or personal records.')
    if file:
        try:
            frame=pd.read_csv(file,nrows=10001);pred=p.predict(frame);out=pd.concat([frame.reset_index(drop=True),pred],axis=1).sort_values('Churn_Probability',ascending=False);st.metric('Flagged for review',f'{int(pred.Predicted_Churn.sum()):,} / {len(pred):,}');st.dataframe(out,hide_index=True,use_container_width=True);st.download_button('Download scores',out.to_csv(index=False),'churn_scores.csv','text/csv')
        except (ValueError,TypeError) as e: st.error(str(e))
elif page=='Model performance':
    st.subheader('Validation experiments');trials=pd.read_csv(REPORTS/'experiment_results.csv').sort_values('Average_Precision',ascending=False);st.bar_chart(trials.set_index('Experiment')['Average_Precision']);st.dataframe(trials[['Experiment','Average_Precision','ROC_AUC','F1','Loss','Epochs']],hide_index=True,use_container_width=True)
    st.subheader('Training curves');name=st.selectbox('Neural network',[n for n in trials.Experiment if n.startswith('ANN_')]);h=pd.read_csv(REPORTS/f'{name}_history.csv');c=st.columns(2);c[0].line_chart(h[['loss','val_loss']]);c[1].line_chart(h[['pr_auc','val_pr_auc']]);st.caption('Training loss includes weighting/regularization where configured; evaluation Loss in the table is unweighted log loss.')
    st.subheader('Held-out test results');test=pd.read_csv(REPORTS/'test_metrics.csv');st.dataframe(test,hide_index=True,use_container_width=True);r=test.iloc[0];st.write('Confusion matrix (rows actual, columns predicted)');st.dataframe(pd.DataFrame([[int(r.TN),int(r.FP)],[int(r.FN),int(r.TP)]],index=['Stayed','Churned'],columns=['Stayed','Churned']));st.line_chart(pd.read_csv(REPORTS/'test_pr_curve.csv').set_index('Recall'));st.caption('Test evaluation was performed after model and threshold selection.')
else:
    st.subheader('Global validation permutation importance');imp=pd.read_csv(REPORTS/'permutation_importance.csv');st.bar_chart(imp.set_index('Feature')['Mean_AP_Drop']);st.dataframe(imp,hide_index=True,use_container_width=True);st.caption('Average precision drop after shuffling a raw feature five times on validation data. Correlated features may substitute for one another; negative estimates are possible. No causal claims.')
    st.subheader('Validation subgroup diagnostics');st.dataframe(pd.read_csv(REPORTS/'validation_subgroups.csv'),hide_index=True,use_container_width=True);st.caption('Exploratory metrics by Gender and Senior Citizen; this is not a fairness certification.')
