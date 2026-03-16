import numpy as np
import matplotlib.pyplot as plt

inputs_train = np.array([
	[0, 0, 0, 0],
	[0, 0, 0, 1],
	[0, 0, 1, 0],
	[0, 0, 1, 1],
	[0, 1, 0, 0],
	[0, 1, 0, 1],
	[0, 1, 1, 0],
	[0, 1, 1, 1],
	[1, 0, 0, 1],
	[1, 0, 1, 1],
	[1, 1, 0, 0],
	[1, 1, 0, 1],
]).T

outputs_train = np.array([
	[0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
])

inputs_test = np.array([
	[1, 0, 0, 0],
	[1, 0, 1, 0],
	[1, 1, 1, 0],
	[1, 1, 1, 1]
]).T

outputs_test = np.array([
	[0, 1, 0, 0]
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


def sigmoid(z):
	return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
	return sigmoid(z) * (1 - sigmoid(z))

def mean_squared_error(y, y_cap):
	return ((y - y_cap) ** 2).mean()

def mse_derivative(y, y_cap):
	return 2 * (y_cap - y)

losses = []

x_train = inputs_train.copy()
y_train = outputs_train.copy()
x_test = inputs_test.copy()
y_test = outputs_test.copy()
w1 = h1_weights.copy()
b1 = h1_biases.copy()
w2 = out_weights.copy()
b2 = out_biases.copy()
epochs = 2000
lr = 0.1

for epoch in range(epochs):
	# first layer forward propagation
	z1 = w1.T @ x_train + b1
	# print(f"z1:\n{z1}, {z1.shape}")
	o1 = sigmoid(z1)
	# print(f"o1:\n{o1}, {o1.shape}")

	# second layer forward propagation
	z2 = w2.T @ o1 + b2
	# print(f"z2:\n{z2}, {z2.shape}")
	y_cap = sigmoid(z2)
	# print(f"y_cap:\n{y_cap}, {y_cap.shape}")

	# loss calculation
	error = y_train - y_cap
	# print(f"Error:\n{error}, {error.shape}")
	loss = mean_squared_error(y_train, y_cap)
	losses.append(loss)
	if (epoch + 1) % 200 == 0:
		print(f"Epoch {epoch + 1}:\tLoss = {loss: .4f}")

	# second layer backprop
	dl_do2 = mse_derivative(y_train, y_cap)
	# print(f"dL/do2:\n{dl_do2}, {dl_do2.shape}")
	do2_dz2 = sigmoid_derivative(z2)
	# print(f"do2/dz2:\n{do2_dz2}, {do2_dz2.shape}")
	delta2 = dl_do2 * do2_dz2
	# print(f"Delta: {delta2}, {delta2.shape}")
	dz2_dw2 = o1
	# print(f"dz2/dw2:\n{dz2_dw2}, {dz2_dw2.shape}")
	dl_dw2 = dz2_dw2 @ delta2.T
	# print(f"dl/dw2:\n{dl_dw2}, {dl_dw2.shape}")
	dl_db2 = np.sum(delta2, axis=1, keepdims=True)
	# print(f"dl/db2:\n{dl_db2}, {dl_db2.shape}")

	# first layer backprop
	dz2_do1 = w2
	# print(f"dz2/do1:\n{dz2_do1}, {dz2_do1.shape}")
	dl_do1 = dz2_do1 @ delta2
	# print(f"dl/do1:\n{dl_do1}, {dl_do1.shape}")
	do1_dz1 = sigmoid_derivative(z1)
	# print(f"do1/dz1:\n{do1_dz1}, {do1_dz1.shape}")
	dz1_dw1 = x_train
	# print(f"dz1/dw1:\n{dz1_dw1}, {dz1_dw1.shape}")
	delta1 = dl_do1 * do1_dz1
	# print(f"Delta:\n{delta1}, {delta1.shape}")
	dl_dw1 = dz1_dw1 @ delta1.T
	# print(f"dl/dw1:\n{dl_dw1}, {dl_dw1.shape}")
	dl_db1 = np.sum(delta1, axis=1, keepdims=True)
	# print(f"dl/db1:\n{dl_db1}, {dl_db1.shape}")

	# update weights and biases
	w2 -= lr * dl_dw2
	# print(f"New weights w2:\n{w2}, {w2.shape}")
	b2 -= lr * dl_db2
	# print(f"New biases b2:\n{b2}, {b2.shape}")
	w1 -= lr * dl_dw1
	# print(f"New weights w1:\n{w1}, {w1.shape}")
	b1 -= lr * dl_db1
	# print(f"New biases b1:\n{b1}, {b1.shape}")

h1_weights = w1.copy()
out_weights = w2.copy()
h1_biases = b1.copy()
out_biases = b2.copy()

plt.plot(losses)
plt.xlim(0, epochs)
plt.ylim(0, 1)
plt.show()

print(f"Test Input:\n{x_test}")
o1_pred = sigmoid(h1_weights.T @ x_test + h1_biases)
# print(f"H1 Predictions:\n{o1_pred}")
y_pred = sigmoid(out_weights.T @ o1_pred + out_biases)
print(f"Final Predictions:\n{y_pred}")

print(y_test.astype(float))
print((y_pred > 0.5).astype(float))