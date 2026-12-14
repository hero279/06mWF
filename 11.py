import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X,y=make_blobs(600,centers=[[0,0],[5,5],[0,5]],
               cluster_std=[.8,1,.6],random_state=42)

g=GaussianMixture(3).fit(X)

print("Actual:",[[0,0],[5,5],[0,5]])
print("Estimated:",g.means_)

plt.subplot(1,2,1)
plt.scatter(X[:,0],X[:,1],c=y)
plt.title("Actual Clusters")

plt.subplot(1,2,2)
plt.scatter(X[:,0],X[:,1],c=g.predict(X))
plt.scatter(*g.means_.T,marker="x",s=150)
plt.title("GMM Predicted Clusters")

plt.show()
