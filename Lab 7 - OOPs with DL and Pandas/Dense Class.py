import numpy as np
import matplotlib.pyplot as plt


class Dense:
	def __init__(self, inputs, neurons, weights, biases):
		self.x = inputs
		self.n = neurons
		self.w = weights
		self.b = biases

	def forward(self):
		return self.w.T @ self.x + self.b

class ReLU:
	def __init__(self, z):
		self.z = z

	def forward(self):
		return np.maximum(0, self.z)

inputs_train = np.array([
	[1],
	[2],
	[3],
	[4]
])

h1_weights = np.array([
	[0.1, 0.5, 0.9],
	[0.2, 0.6, 1.0],
	[0.3, 0.7, 1.1],
	[0.4, 0.8, 1.2]
])

h1_biases = np.array([
	[0.1],
	[0.2],
	[0.3]
])

out_weights = np.array([
	[1.0],
	[1.0],
	[1.0]
])
out_biases = np.array([[0.0]])

outputs_train = np.array([0])

def relu(z):
	return np.maximum(0, z)

def relu_derivative(z):
	return np.where(z < 0, 0, 1)

def mean_squared_error(y, y_cap):
	return ((y - y_cap) ** 2).mean()

def mse_derivative(y, y_cap):
	return 2 * (y_cap - y)

losses = []

x_train = inputs_train.copy()
y_train = outputs_train.copy()
w1 = h1_weights.copy()
b1 = h1_biases.copy()
w2 = out_weights.copy()
b2 = out_biases.copy()
epochs = 25
lr = 0.001

for epoch in range(epochs):
	# first layer forward propagation
	z1 = Dense(x_train, 3, w1, b1).forward()
	o1 = ReLU(z1).forward()

	# second layer forward propagation
	z2 = Dense(o1, 1, w2, b2).forward()
	y_cap = ReLU(z2).forward()

	# loss calculation
	error = y_train - y_cap
	loss = mean_squared_error(y_train, y_cap)
	losses.append(loss)
	# if (epoch + 1) % 100 == 0:
	print(f"Epoch {epoch + 1}:\tLoss = {loss}")

	# second layer backprop
	dl_do2 = mse_derivative(y_train, y_cap)
	do2_dz2 = relu_derivative(z2)
	delta2 = dl_do2 * do2_dz2
	dz2_dw2 = o1
	dl_dw2 = dz2_dw2 @ delta2.T
	dl_db2 = np.sum(delta2, axis=1, keepdims=True)

	# first layer backprop
	dz2_do1 = w2
	dl_do1 = dz2_do1 @ delta2
	do1_dz1 = relu_derivative(z1)
	dz1_dw1 = x_train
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
plt.ylim(0)
plt.show()

# print(f"Test Input:\n{x_test}")
# o1_pred = relu(h1_weights.T @ x_test + h1_biases)
# # print(f"H1 Predictions:\n{o1_pred}")
# y_pred = relu(out_weights.T @ o1_pred + out_biases)
# print(f"Final Predictions:\n{y_pred}")
