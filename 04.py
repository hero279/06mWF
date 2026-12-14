import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

steps = np.random.lognormal(7, 0.5, 10000)
means = [np.mean(np.random.choice(steps, 50)) for i in range(10)]

print("Sample means:", means)

plt.hist(means, bins=5, edgecolor="black")
plt.xlabel("Sample Mean Step Count")
plt.ylabel("Frequency")
plt.title("Distribution of Sample Means")
plt.show()
