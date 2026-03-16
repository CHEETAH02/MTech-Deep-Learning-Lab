import numpy as np
import pandas as pd

series = pd.Series([10, 20, 30, 40, 50])
print(series)

arr = np.arange(20).reshape(5, 4)
df = pd.DataFrame(arr)
print(df)

data = {
	"Age": [25, 40, 60, 30],
	"Salary": [20000, 50000, 80000, 30000],
	"Experience": [2, 10, 20, 5]
}
df = pd.DataFrame(data)
print(df)
print(df.iloc[:, :1])
print(df.iloc[:2, :])
print(df[['Salary']])