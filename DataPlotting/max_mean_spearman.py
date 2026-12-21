import pandas as pd

#Calculates the mean of all data entries and 
df = pd.read_csv("..\\..\\csv-kopi\\csv-kopi\\scaling\\speed_4.69\\spearman_all.csv")

result = df.groupby(["method", "parameter"])["spearman"].mean().reset_index()

print(result)
best_per_method = df.loc[df.groupby("method")["spearman"].idxmax()]
print(best_per_method)

