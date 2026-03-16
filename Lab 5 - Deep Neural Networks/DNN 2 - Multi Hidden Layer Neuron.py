import numpy as np
import matplotlib.pyplot as plt

inputs = np.array([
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
	[1],
	[1],
	[1]
])

outputs = np.array([0])

def relu(z):
	return np.maximum(0, z)

def relu_derivative(z):
	return (z > 0).astype(float)

def mean_squared_error(y, y_cap):
	return ((y - y_cap) ** 2).mean()

def mse_derivative(y, y_cap):
	return 2 * (y_cap - y)

losses = []

y = outputs.copy()
x = inputs.copy()
w1 = h1_weights.copy()
b1 = h1_biases.copy()
w2 = out_weights.copy()
epochs = 50
lr = 0.001

for epoch in range(epochs):
	# print(f"\nEpoch {epoch + 1}:\n")
	# first layer forward propagation
	z1 = np.dot(w1.T, x) + b1
	# print(f"z1:\n{z1}")
	o1 = relu(z1)
	# print(f"o1:\n{o1}")

	# second layer forward propagation
	z2 = np.dot(w2.T, o1)
	# print(f"z2:\n{z2}")
	y_cap = relu(z2)
	# print(f"y_cap:\n{y_cap}")
	error = y - y_cap
	# print(f"Error:\n{error}")
	loss = mean_squared_error(y, y_cap)
	losses.append(loss)
	# print(f"Loss = {loss}")

	# second layer backprop
	dl_do2 = mse_derivative(y, y_cap)
	# print(f"dL/do2:\n{dl_do2}")
	do2_dz2 = relu_derivative(z2)
	# print(f"do2/dz2:\n{do2_dz2}")
	dz2_dw2 = o1
	# print(f"dz2/dw2:\n{dz2_dw2}")
	delta2 = dl_do2 * do2_dz2
	# print(f"Delta: {delta2}")
	dl_dw2 = delta2 * dz2_dw2
	# print(f"dl/dw2:\n{dl_dw2}")

	new_w2 = w2 - lr * dl_dw2
	# print(f"New weights w2:\n{new_w2}")

	# first layer backprop
	dz2_do1 = w2
	# print(f"dz2/do1:\n{dz2_do1}")
	do1_dz1 = relu_derivative(z1)
	# print(f"do1/dz1:\n{do1_dz1}")
	dz1_dw1 = x
	# print(f"dz1/dw1:\n{dz1_dw1}")
	dl_do1 = dl_do2 * do2_dz2 * dz2_do1
	# print(f"dl/do1:\n{dl_do1}")
	delta1 = dl_do1 * do1_dz1
	# print(f"Delta:\n{delta1}")
	dl_dw1 = delta1.T * dz1_dw1
	# print(f"dl/dw1:\n{dl_dw1}")

	new_w1 = w1 - lr * dl_dw1
	# print(f"New weights w1:\n{new_w1}")

	dl_db1 = delta1
	# print(f"dl/db1:\n{dl_db1}")
	new_b1 = b1 - lr * dl_db1
	# print(f"New biases b1:\n{new_b1}")

	# update weights and biases
	w1 = new_w1.copy()
	w2 = new_w2.copy()
	b1 = new_b1.copy()

	if epoch == 0 or (epoch + 1) % 10 == 0:
		print(f"\nEpoch {epoch + 1}:")
		print(f"Loss = {loss}")

# print("Differences in weights:")
# print(f"H1 Weights:\n{h1_weights - w1}")
# print(f"Output Weights:\n{out_weights - w2}")
# print(f"Biases:\n{h1_biases - b1}")

h1_weights = w1
out_weights = w2
h1_biases = b1

plt.plot(losses)
plt.xlim(0, epochs)
plt.ylim(0)
plt.show()

x_test = np.array([
	[1],
	[2],
	[3],
	[4]
])
print(f"Test Input:\n{x_test}")
o1_pred = relu(np.dot(h1_weights.T, x_test) + h1_biases)
print(f"H1 Predictions:\n{o1_pred}")
y_pred = relu(np.dot(out_weights.T, o1_pred))
print(f"Final Predictions:\n{y_pred}")