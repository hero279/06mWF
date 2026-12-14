import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

df=pd.read_csv("Housing_Spline.csv")

X=df[["sqft_living"]]
y=df["price"]

model=make_pipeline(
    SplineTransformer(n_knots=4,degree=2),
    Ridge(alpha=1)
)
model.fit(X,y)

x=np.linspace(X.min(),X.max(),200).reshape(-1,1)
plt.scatter(X,y)
plt.plot(x,model.predict(x))
plt.axvline(2000,linestyle="--")
plt.xlabel("Square Feet")
plt.ylabel("Price")
plt.title("Spline Regression")
plt.show()
