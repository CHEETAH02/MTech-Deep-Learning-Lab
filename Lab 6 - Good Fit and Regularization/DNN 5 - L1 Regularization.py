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
l1_delta = 0.0001

for epoch in range(epochs):
	# first layer forward propagation
	z1 = w1.T @ x_train + b1
	o1 = sigmoid(z1)

	# second layer forward propagation
	z2 = w2.T @ o1 + b2
	y_cap = sigmoid(z2)
	
    # loss calculation
	error = y_train - y_cap
	reg = np.sum(np.abs(w1)) + np.sum(np.abs(w2))
	loss = mean_squared_error(y_train, y_cap) + l1_delta * reg
	losses.append(loss)
	if (epoch + 1) % 200 == 0:
		print(f"Epoch {epoch + 1}:\tLoss = {loss: .4f}")

	# second layer backprop
	dl_do2 = mse_derivative(y_train, y_cap)
	do2_dz2 = sigmoid_derivative(z2)
	delta2 = dl_do2 * do2_dz2
	dz2_dw2 = o1
	dl_dw2 = dz2_dw2 @ delta2.T + l1_delta * np.sign(w2)
	dl_db2 = np.sum(delta2, axis=1, keepdims=True)

	# first layer backprop
	dz2_do1 = w2
	dl_do1 = dz2_do1 @ delta2
	do1_dz1 = sigmoid_derivative(z1)
	dz1_dw1 = x_train
	delta1 = dl_do1 * do1_dz1
	dl_dw1 = dz1_dw1 @ delta1.T + l1_delta * np.sign(w1)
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

print(f"Test Input:\n{x_test}")
o1_pred = sigmoid(h1_weights.T @ x_test + h1_biases)
# print(f"H1 Predictions:\n{o1_pred}")
y_pred = sigmoid(out_weights.T @ o1_pred + out_biases)
print(f"Final Predictions:\n{y_pred}")

print(y_test.astype(float))
print((y_pred > 0.5).astype(float))