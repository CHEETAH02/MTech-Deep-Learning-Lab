import numpy as np
import matplotlib.pyplot as plt

X = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1]).reshape(7, 3)
Y = np.array([1, 0, 0, 1, 1, 0 ,1]).reshape(7, 1)

weights = np.random.randn(3, 1)
bias = np.random.randn(1, )

learning_rate = 0.1
epochs = 10000

def relu(z):
	return np.maximum(0, z)

def relu_derivative(z):
	return (z > 0).astype(float)

def mean_squared_error(y_hat, y):
	return np.mean((y_hat - y) ** 2)

loss_arr = []

for epoch in range(epochs):
	z = X @ weights + bias
	y_hat = relu(z)

	loss = mean_squared_error(y_hat, Y)

	dL_da = (y_hat - Y)
	da_dz = relu_derivative(y_hat)
	dL_dz = dL_da * da_dz

	grad_w = X.T @ dL_dz / X.shape[0]
	grad_b = np.mean(dL_dz)

	weights -= learning_rate * grad_w
	bias -= learning_rate * grad_b

	loss_arr.append(loss)

	if epoch % 50 == 0:
		print(f"Epoch {epoch} | Loss: {loss:.3f}")

print("\nFinal weights:")
print(weights)

print("\nFinal Bias:")
print(bias)

print("\nPredictions:")
print(y_hat.round(3))

plt.plot(np.arange(len(loss_arr)), loss_arr)
plt.xlim(0, epochs)
plt.ylim(0, 1)
plt.show()