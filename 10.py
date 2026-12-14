import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge,Lasso
from sklearn.metrics import *

data = load_diabetes()
a,b,c,d = train_test_split(data.data,data.target,test_size=0.2,random_state=42)

for n in [1,10]:
    for model in [Ridge(n),Lasso(n)]:
        model.fit(a,c)
        p = model.predict(b)

        print(model)
        print(r2_score(d,p),mean_squared_error(d,p))
        plt.plot(model.coef_)

plt.legend(['Ridge','LASSO'])
plt.show()
