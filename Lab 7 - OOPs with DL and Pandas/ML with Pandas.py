import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv('employee dataframe.csv')
print(f"Dataframe:\n{df}")

x = df[['Age', 'Salary', 'Experience']]
y = df[['Target']]

x = x.to_numpy().T
y = y.to_numpy().T

x_mean = np.mean(x, axis=1).reshape(-1, 1)
x_std = np.std(x, axis=1).reshape(-1, 1)
x = (x - x_mean) / x_std
print(f"Train Input:\n{x}")

# h1_weights = np.array([
# 	[0.1, 0.5, 0.9],
# 	[0.2, 0.6, 1.0],
# 	[0.3, 0.7, 1.1],
# 	[0.4, 0.8, 1.2]
# ])

# h1_biases = np.array([
# 	[0.1],
# 	[0.2],
# 	[0.3]
# ])

# out_weights = np.array([
# 	[1.0],
# 	[1.0],
# 	[1.0]
# ])

# out_biases = np.array([[0.0]])

h1_weights = np.random.randn(x.shape[0], 3)
h1_biases = np.random.randn(3, 1)
out_weights = np.random.randn(3, 1)
out_biases = np.random.randn(1, 1)

def sigmoid(z):
	return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
	return sigmoid(z) * (1 - sigmoid(z))

def mean_squared_error(y, y_cap):
	return ((y - y_cap) ** 2).mean()

def mse_derivative(y, y_cap):
	return 2 * (y_cap - y) / y.size

losses = []

w1 = h1_weights.copy()
b1 = h1_biases.copy()
w2 = out_weights.copy()
b2 = out_biases.copy()
epochs = 5000
lr = 0.1

for epoch in range(epochs):
	# first layer forward propagation
	z1 = w1.T @ x + b1
	o1 = sigmoid(z1)

	# second layer forward propagation
	z2 = w2.T @ o1 + b2
	y_cap = sigmoid(z2)

	# loss calculation
	error = y - y_cap
	loss = mean_squared_error(y, y_cap)
	losses.append(loss)
	if (epoch + 1) % 100 == 0:
		print(f"Epoch {epoch + 1}:\tLoss = {loss}")

	# second layer backprop
	dl_do2 = mse_derivative(y, y_cap)
	do2_dz2 = sigmoid_derivative(z2)
	delta2 = dl_do2 * do2_dz2
	dz2_dw2 = o1
	dl_dw2 = dz2_dw2 @ delta2.T
	dl_db2 = np.sum(delta2, axis=1, keepdims=True)

	# first layer backprop
	dz2_do1 = w2
	dl_do1 = dz2_do1 @ delta2
	do1_dz1 = sigmoid_derivative(z1)
	dz1_dw1 = x
	delta1 = dl_do1 * do1_dz1
	dl_dw1 = dz1_dw1 @ delta1.T
	dl_db1 = np.sum(delta1, axis=1, keepdims=True)

	# update weights and biases
	w2 -= lr * dl_dw2
	b2 -= lr * dl_db2
	w1 -= lr * dl_dw1
	b1 -= lr * dl_db1

h1_weights = w1.copy()
out_weights = w2.copy()
h1_biases = b1.copy()
out_biases = b2.copy()

plt.plot(losses)
plt.xlim(0, epochs)
plt.ylim(0, 1)
plt.show()

x_test = np.array([
	[47, 30000, 10],
	[34, 12000, 3],
	[54, 12000, 30]
]).T

x_test = (x_test - x_mean) / x_std

print(f"Test Input:\n{x_test}")
o1_pred = sigmoid(np.dot(h1_weights.T, x_test) + h1_biases)
print(f"H1 Predictions:\n{o1_pred}")
y_pred = sigmoid(np.dot(out_weights.T, o1_pred))
print(f"Final Predictions:\n{y_pred}")