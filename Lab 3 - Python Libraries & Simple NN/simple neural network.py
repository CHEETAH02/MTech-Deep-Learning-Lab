import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
	return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
	return sigmoid(z) * (1 - sigmoid(z))

# def relu(z):
#     return np.maximum(0, z)

# def relu_derivative(z):
#     return (z > 0).astype(float)

def mean_squared_error(y, y_cap):
	return np.mean((y - y_cap) ** 2)

def mse_derivative(y, y_cap):
    return 2 / len(y_cap) * (y_cap - y)


inputs = np.array([0, 0, 0, 1, 1, 0, 1, 1]).reshape(4, 2)
output = np.array([0, 1, 1, 0]).reshape(4, 1)

print("\nInputs:")
print(inputs, inputs.shape)
print("\nOutputs:")
print(output, output.shape)

weights = np.array([0.5, 0.8]).reshape(2, 1)
# weights = np.random.random((2, 1))
print("\nWeights:")
print(weights, weights.shape)

bias = np.zeros((1,))
# bias = np.random.random((1,))
print("\nBias:")
print(bias, bias.shape)

loss_arr = []
weights_arr = []
bias_arr = []

def loop(num_epochs, y, x, w, b):

	for epoch in range(num_epochs):
		# print(f"\nEpoch {epoch + 1}")
		# print("Inputs:")
		# print(x)
		# print("\nInitial Weights:")
		# print(w)
		# print("\nBias:")
		# print(b)
		z = np.dot(x, w)
		# z = np.dot(x, w) + b
		# print("\nIntermediate Output:")
		# print(z)
		y_cap = sigmoid(z)
		# print("\nOutput:")
		# print(y_cap)
		error = y - y_cap
		# print("\nError:")
		# print(error)
		loss = mean_squared_error(y, y_cap)
		# print(f"\nLoss = {loss}")
		loss_arr.append(loss)

		dl_do = mse_derivative(y, y_cap)
		# print("\ndL/do:")
		# print(dl_do)
		do_dz = sigmoid_derivative(z)
		# print("\ndo/dz:")
		# print(do_dz)
		dz_dw = x
		# print("\ndz/dw:")
		# print(dz_dw)
		delta = dl_do * do_dz
		# print("\ndelta:")
		# print(delta)
		dl_dw = np.dot(dz_dw.T, delta)
		# dL_dw = delta * dz_dw
		# dL_db = np.sum(delta)
		# print("\nWeight Derivative:")
		# print(dl_dw)
		# print("\nBias Derivative:")
		# print(dL_db)

		lr = 0.01
		w = w - lr * dl_dw
		# b = b - lr * dL_db
		# print("\nNew Weights:")
		# print(w)

		if epoch == 0 or epoch == 999:
			print(f"\nEpoch {epoch + 1}")
			print("\nInitial Weights:")
			print(w)
			print("\nIntermediate Output:")
			print(z)
			print("\nOutput:")
			print(y_cap)
			print("\nError:")
			print(error)
			print(f"\nLoss = {loss}")
			print("\ndL/do:")
			print(dl_do)
			print("\ndo/dz:")
			print(do_dz)
			print("\ndz/dw:")
			print(dz_dw)
			print("\nWeight Derivative:")
			print(dl_dw)
			print("\nNew Weights:")
			print(w)
		# print("\nNew Bias:")
		# print(b)
		# weights_arr.append(w)
		# bias_arr.append(b)

	return w, b

weights, bias = loop(1000, output, inputs, weights, bias)

print("\nFinal Weights:")
print(weights)
# print("\nFinal Bias:")
# print(bias)

print("\nPredictions:")

pred = sigmoid(np.dot(np.array([0, 0]).reshape(1, 2), weights) + bias)
print(pred)
pred = sigmoid(np.dot(np.array([0, 1]).reshape(1, 2), weights) + bias)
print(pred)
pred = sigmoid(np.dot(np.array([1, 0]).reshape(1, 2), weights) + bias)
print(pred)
pred = sigmoid(np.dot(np.array([1, 1]).reshape(1, 2), weights) + bias)
print(pred)

plt.plot(loss_arr)
plt.xlim(0, 1000)
plt.ylim(0, 1)
plt.show()

# weights_arr = np.array(weights_arr)
# plt.plot(weights_arr[:, 0])
# plt.plot(weights_arr[:, 1])
# plt.xlim(0, 1000)
# plt.show()

# bias_arr = np.array(bias_arr)
# print(bias_arr.shape)
# bias_arr = bias_arr.reshape((bias_arr.shape[0]))
# plt.plot(bias_arr)
# plt.xlim(0, 1000)
# # plt.ylim(0, 1)
# plt.show()