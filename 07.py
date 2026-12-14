import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

np.random.seed(0)

X = np.linspace(-4,4,25).reshape(-1,1)
y = 0.5*X**2 + X + 2 + np.random.normal(0,1.5,X.shape)

for d in [1,2,3,4,5]:
    p = PolynomialFeatures(d)
    xp = p.fit_transform(X)

    model = LinearRegression().fit(xp,y)
    pred = model.predict(xp)

    print("Degree", d, "MSE:", mean_squared_error(y,pred))

    plt.scatter(X,y)
    plt.plot(X,pred)
    plt.title("Degree "+str(d))
    plt.show()
