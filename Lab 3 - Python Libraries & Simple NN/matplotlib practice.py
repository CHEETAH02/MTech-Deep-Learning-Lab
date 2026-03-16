import matplotlib.pyplot as plt
import numpy as np

x = np.arange(0, 10)
y = np.random.randint(1, 10, 10)
print(x, y)

plt.subplot(2, 2, 1)
plt.plot(x, y, "g--")
plt.xlim((0, 10))
plt.ylim((0, 10))

plt.subplot(2, 2, 2)
plt.scatter(x, y, c="r")
plt.xlim((0, 10))
plt.ylim((0, 10))

plt.subplot(2, 2, 3)
arr = np.random.randint(1, 50, 1000)
print(arr)
plt.hist(arr, bins=100)

plt.show()