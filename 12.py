import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score,recall_score,f1_score,confusion_matrix

X,y=make_classification(n_samples=1000,n_features=2,n_informative=2,
                        n_redundant=0,weights=[.9,.1],random_state=42)

print("Covariance:\n",np.cov(X.T))

z=LDA(n_components=1).fit_transform(X,y)
print("LDA:\n",z[:10])

a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
m=LogisticRegression(class_weight="balanced").fit(a,c)
p=m.predict(b)

print("Coefficients:",m.coef_[0])
print("Odds Ratios:",np.exp(m.coef_[0]))
print("Precision:",precision_score(d,p))
print("Recall:",recall_score(d,p))
print("F1:",f1_score(d,p))
print("Confusion Matrix:\n",confusion_matrix(d,p))
