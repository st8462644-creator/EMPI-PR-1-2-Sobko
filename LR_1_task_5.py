import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,recall_score,precision_score,f1_score,roc_curve,roc_auc_score
X,y=make_classification(n_samples=2000,n_features=8,n_informative=5,random_state=26,flip_y=.08)
a,b,c,d=train_test_split(X,y,test_size=.4,random_state=26,stratify=y)
rf=RandomForestClassifier(n_estimators=100,random_state=26).fit(a,c)
lr=LogisticRegression(max_iter=1000).fit(a,c)
pd.DataFrame({'actual_label':d,'model_RF':rf.predict_proba(b)[:,1],'model_LR':lr.predict_proba(b)[:,1]}).to_csv('data_metrics.csv',index=False)
df=pd.read_csv('data_metrics.csv')
for m in ['RF','LR']: df['predicted_'+m]=(df['model_'+m]>=.5).astype(int)
print(df.head())
def find_TP(t,p): return np.sum((t==1)&(p==1))
def find_FN(t,p): return np.sum((t==1)&(p==0))
def find_FP(t,p): return np.sum((t==0)&(p==1))
def find_TN(t,p): return np.sum((t==0)&(p==0))
def find_conf_matrix_values(t,p): return find_TP(t,p),find_FN(t,p),find_FP(t,p),find_TN(t,p)
def sobko_confusion_matrix(t,p):
    tp,fn,fp,tn=find_conf_matrix_values(t,p); return np.array([[tn,fp],[fn,tp]])
def sobko_accuracy_score(t,p):
    tp,fn,fp,tn=find_conf_matrix_values(t,p); return (tp+tn)/(tp+fn+fp+tn)
def sobko_recall_score(t,p):
    tp,fn,fp,tn=find_conf_matrix_values(t,p); return tp/(tp+fn) if tp+fn else 0
def sobko_precision_score(t,p):
    tp,fn,fp,tn=find_conf_matrix_values(t,p); return tp/(tp+fp) if tp+fp else 0
def sobko_f1_score(t,p):
    r=sobko_recall_score(t,p); q=sobko_precision_score(t,p); return 2*r*q/(r+q) if r+q else 0
t=df.actual_label.values
for m in ['RF','LR']:
    p=df['predicted_'+m].values
    print(m,'TP,FN,FP,TN:',find_conf_matrix_values(t,p)); print(sobko_confusion_matrix(t,p))
    assert np.array_equal(sobko_confusion_matrix(t,p),confusion_matrix(t,p))
    for own,lib in [(sobko_accuracy_score,accuracy_score),(sobko_recall_score,recall_score),(sobko_precision_score,precision_score),(sobko_f1_score,f1_score)]:
        assert np.isclose(own(t,p),lib(t,p)); print(own.__name__,round(own(t,p),4))
for threshold in [.5,.25]:
    p=(df.model_RF.values>=threshold).astype(int)
    print('Threshold',threshold,[round(f(t,p),4) for f in [sobko_accuracy_score,sobko_recall_score,sobko_precision_score,sobko_f1_score]])
auc={}
for with_auc in [False,True]:
    plt.figure(figsize=(7,5))
    for m in ['RF','LR']:
        fpr,tpr,_=roc_curve(t,df['model_'+m]); auc[m]=roc_auc_score(t,df['model_'+m]); plt.plot(fpr,tpr,label=f'{m} AUC={auc[m]:.3f}' if with_auc else m)
    plt.plot([0,1],[0,1],'k--',label='random'); plt.plot([0,0,1],[0,1,1],label='perfect'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.legend(); plt.show()
print('AUC:',auc,'Best:',max(auc,key=auc.get))
