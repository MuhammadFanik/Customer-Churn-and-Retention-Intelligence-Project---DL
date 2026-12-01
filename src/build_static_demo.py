"""Build the zero-install HTML demo using the frozen ANN, not simulated scores.
Run after src.explainability. The generated page embeds only trained weights,
feature metadata, a synthetic example, and aggregate evaluation metrics.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.predict import Predictor, ROOT

def run():
    predictor = Predictor()
    reports = ROOT / 'reports/corrected'
    trial_columns = ['Experiment', 'Average_Precision', 'ROC_AUC', 'Loss']
    trials = pd.read_csv(reports / 'experiment_results.csv')[trial_columns]
    payload = dict(schema=predictor.schema, meta=predictor.meta,
                   weights={k: v.tolist() for k,v in predictor.weights.items()},
                   test=pd.read_csv(reports/'test_metrics.csv').iloc[0].to_dict(),
                   trials=trials.to_dict('records'))
    template = (ROOT/'app/static_template.html').read_text(encoding='utf-8')
    # JSON is embedded in an inert script tag; escape '<' to prevent closing it.
    data = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    output = ROOT/'docs/index.html'
    output.write_text(template.replace('__MODEL_PAYLOAD__',data), encoding='utf-8')
    print('Wrote',output)

if __name__ == '__main__':
    run()
