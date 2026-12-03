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
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
X=np.array([[3.1,7.2],[4,6.7],[2.9,8],[5.1,4.5],[6,5],[5.6,5],[3.3,.4],[3.9,.9],[2.8,1],[.5,3.4],[1,4],[.6,4.9]])
y=np.repeat(np.arange(4),3)
classifier=OneVsRestClassifier(LogisticRegression(solver='liblinear',C=1))
classifier.fit(X,y)
print('Accuracy (training):',accuracy_score(y,classifier.predict(X)))
visualize_classifier(classifier,X,y,'Logistic regression')
