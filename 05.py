import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")

df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.")
df["Cabin"] = df["Cabin"].astype(str).str[0]

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["AgeBin"] = pd.cut(df["Age"], [0,12,18,35,60,80],
                      labels=["Child","Teen","Young","Adult","Senior"])
df["FareBin"] = pd.qcut(df["Fare"], 4,
                        labels=["Low","Mid-Low","Mid-High","High"])
df["SibSpBin"] = pd.cut(df["SibSp"], [-1,0,1,2,8],
                        labels=["0","1","2","3+"])
df["ParchBin"] = pd.cut(df["Parch"], [-1,0,1,2,6],
                        labels=["0","1","2","3+"])

features = ["Pclass","Sex","Embarked","Title","Cabin",
            "AgeBin","FareBin","SibSpBin","ParchBin"]

iv = {}

for f in features:
    g = df.groupby(f, observed=True)["Survived"].agg(["sum","count"])
    good = g["sum"] / g["sum"].sum()
    bad = (g["count"]-g["sum"]) / (g["count"]-g["sum"]).sum()
    woe = np.log((good+1e-5)/(bad+1e-5))
    df[f+"_WOE"] = df[f].map(woe)
    iv[f] = ((good-bad)*woe).sum()

print("IV:\n", pd.Series(iv).sort_values(ascending=False))
print(df[[f+"_WOE" for f in features]].head())

plt.bar(iv.keys(), iv.values())
plt.xticks(rotation=45)
plt.title("Information Value of Titanic Features")
plt.show()
