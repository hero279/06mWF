import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix

df=pd.read_csv("titanic.csv")
df[["sex","embarked"]]=df[["sex","embarked"]].apply(LabelEncoder().fit_transform)

X,y=df.drop("survived",axis=1),df.survived
X=StandardScaler().fit_transform(X)
X1,X2,y1,y2=train_test_split(X,y,test_size=.2,random_state=42)

for k in ["linear","rbf"]:
    p=SVC(kernel=k).fit(X1,y1).predict(X2)
    print(k,"Accuracy:",accuracy_score(y2,p))

    sns.heatmap(confusion_matrix(y2,p),annot=True,fmt="d")
    plt.title(k+" Kernel")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
