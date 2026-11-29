from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
LABELS = ['Evil_Twin', 'Normal', 'RogueAP']

class CNN1D(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(1,32,3,padding=1), torch.nn.BatchNorm1d(32), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(32,64,3,padding=1), torch.nn.BatchNorm1d(64), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool1d(1))
        self.head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64,32), torch.nn.ReLU(), torch.nn.Dropout(0.20), torch.nn.Linear(32,3))
    def forward(self,x): return self.head(self.net(x))

from run_paths import run_root, REPO
ROOT = run_root()
X_test, y_test = joblib.load(ROOT / 'test_full.joblib')
idx = joblib.load(ROOT / 'AWID3_selected_feature_indices.joblib')

def macro_fpr(y_true, y_pred):
    values=[]
    for label in LABELS:
        yt=np.asarray(y_true)==label; yp=np.asarray(y_pred)==label
        fp=np.sum(~yt & yp); tn=np.sum(~yt & ~yp)
        values.append(fp/(fp+tn))
    return float(np.mean(values)), values

def evaluate(name, predict_fn, feature_count):
    timings=[]; pred=None
    for _ in range(5):
        t0=perf_counter(); pred=predict_fn(); timings.append(perf_counter()-t0)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, labels=LABELS, average='macro', zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_test, pred, labels=LABELS, average='weighted', zero_division=0)
    mfpr, per_class = macro_fpr(y_test, pred)
    avg=float(np.mean(timings))
    return {
        'Model':name,'Feature_Count':feature_count,'Accuracy':accuracy_score(y_test,pred),
        'Macro_Precision':precision,'Macro_Recall':recall,'Macro_F1':f1,'Weighted_F1':wf1,
        'Macro_FPR':mfpr,'Evil_Twin_FPR':per_class[0],'Normal_FPR':per_class[1],'RogueAP_FPR':per_class[2],
        'Average_Inference_Time_Seconds':avg,'Median_Inference_Time_Seconds':float(np.median(timings)),
        'Latency_Per_Sample_ms':avg/len(y_test)*1000,
        'Confusion_Matrix':confusion_matrix(y_test,pred,labels=LABELS).tolist(),
    }

rows=[]
for name, path, X in [
    ('RF Full','rf_full.joblib',X_test),('RF Reduced','rf_reduced.joblib',X_test[:,idx]),
    ('KNN Full','knn_full.joblib',X_test),('KNN Reduced','knn_reduced.joblib',X_test[:,idx])]:
    model=joblib.load(ROOT/path); rows.append(evaluate(name, lambda m=model,x=X:m.predict(x), X.shape[1]))

for name,path,X in [('CNN Full','cnn_full.pt',X_test),('CNN Reduced','cnn_reduced.pt',X_test[:,idx])]:
    model=CNN1D(); model.load_state_dict(torch.load(ROOT/path,map_location='cpu')); model.eval()
    arr=X.toarray() if hasattr(X,'toarray') else np.asarray(X)
    tensor=torch.tensor(arr,dtype=torch.float32).unsqueeze(1)
    def pred_fn(m=model,t=tensor):
        with torch.no_grad(): out=m(t).argmax(1).numpy()
        return np.array([LABELS[i] for i in out])
    rows.append(evaluate(name,pred_fn,X.shape[1]))

out=pd.DataFrame([{k:v for k,v in r.items() if k!='Confusion_Matrix'} for r in rows])
out.to_csv(ROOT/'AWID3_FINAL_TEST_RESULTS.csv',index=False)
for r in rows: print(r['Model'], r['Confusion_Matrix'])
