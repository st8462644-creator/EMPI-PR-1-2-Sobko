import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, cross_val_score

def visualize_classifier(model, X, y, title):
    a,b = np.meshgrid(np.linspace(X[:,0].min()-1,X[:,0].max()+1,200), np.linspace(X[:,1].min()-1,X[:,1].max()+1,200))
    z = model.predict(np.c_[a.ravel(),b.ravel()]).reshape(a.shape)
    plt.figure(figsize=(7,5))
    plt.contourf(a,b,z,alpha=.25,cmap='viridis')
    for label in np.unique(y):
        plt.scatter(*X[y==label].T,label=str(label),s=20)
    plt.xlabel('X1'); plt.ylabel('X2'); plt.title(title); plt.legend(); plt.show()
from sklearn.datasets import make_blobs
X,y = make_blobs(n_samples=600, centers=[(-2,-1),(1,2),(3,-1)], cluster_std=[1.3,1.5,1.2], random_state=26)
np.savetxt('data_multivar_nb.txt',np.c_[X,y],delimiter=',')
D=np.loadtxt('data_multivar_nb.txt',delimiter=','); X,y=D[:,:-1],D[:,-1].astype(int)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=3)
results={}
for name,model in [('GaussianNB',GaussianNB()),('SVM',make_pipeline(StandardScaler(),SVC(kernel='rbf')))]:
    model.fit(X_train,y_train); pred=model.predict(X_test)
    results[name]=[accuracy_score(y_test,pred),precision_score(y_test,pred,average='weighted'),recall_score(y_test,pred,average='weighted'),f1_score(y_test,pred,average='weighted')]
    print(name,dict(zip(['Accuracy','Precision','Recall','F1'],results[name])))
    for metric in ['accuracy','precision_weighted','recall_weighted','f1_weighted']:
        print('CV',metric,cross_val_score(model,X,y,cv=3,scoring=metric).mean())
    visualize_classifier(model,X_test,y_test,name)
print('Best by test F1:',max(results,key=lambda k:results[k][3]))
