import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("smartphone.csv")

df["price"] = df["price"].str.replace("₹","").str.replace(",","").astype(float)
df["battery"] = df["battery"].str.extract(r"(\d+)").astype(float)
df["display"] = df["display"].str.extract(r"([\d.]+)").astype(float)

sns.heatmap(df[["price","battery","display"]].corr(), annot=True)
plt.show()
