import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
"""
#Scatter plot for reconstruction_error_time
df = pd.read_csv("..\\..\\csv-kopi\\csv-kopi\\reconstruction_error_time.csv")


x = df["mean_error"].to_numpy()
y = df["max_error"].to_numpy()

plt.scatter(x, y)
plt.title("Reconstruction error for Time-uniform resampling")
plt.xlabel("Mean error Values")
plt.ylabel("Max error Values")
plt.savefig("reconstruction_error_time_scatter.jpg")

#Scatter plot for reconstruction_error_length

df = pd.read_csv("..\\..\\csv-kopi\\csv-kopi\\reconstruction_error_length.csv")

df[["max_error", "mean_error"]].plot.hist(bins=100, alpha=0.5, legend=True)
# df["mean_error"].plot.hist(bins)
plt.xlabel("Number of trajectories with near same mean and max error")
plt.show()

"""

# Padding distortion Zero
