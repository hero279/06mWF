import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Housing.csv")

print(df.head())
print(df.describe())

sns.histplot(df["price"], kde=True)
plt.title("Housing Price")
plt.show()

sns.scatterplot(x="area", y="price", hue="furnishingstatus", data=df)
plt.title("Price vs Area")
plt.show()

sns.boxplot(x="bedrooms", y="price", data=df)
plt.title("Price vs Bedrooms")
plt.show()

sns.boxplot(x="bathrooms", y="price", data=df)
plt.title("Price vs Bathrooms")
plt.show()

sns.barplot(x="furnishingstatus", y="price", data=df)
plt.title("Average Price by Furnishing")
plt.show()

sns.boxplot(x="parking", y="price", data=df)
plt.title("Price vs Parking")
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()
