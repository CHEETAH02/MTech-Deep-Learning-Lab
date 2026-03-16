import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [0], [0], [1]])

weights = np.array([[0.5], [0.5]])
bias = ((1, ))

learning_rate = 0.2
epochs = 1000

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)

def mean_squared_error(y_hat, y):
    return np.mean((y_hat - y) ** 2)

for epoch in range(epochs):
    z = X @ weights + bias
    y_hat = sigmoid(z)

    loss = mean_squared_error(y_hat, Y)

    dL_da = (y_hat - Y)
    da_dz = sigmoid_derivative(y_hat)
    dL_dz = dL_da * da_dz

    grad_w = X.T @ dL_dz / X.shape[0]
    grad_b = np.mean(dL_dz)

    weights -= learning_rate * grad_w
    bias -= learning_rate * grad_b

    if epoch % 50 == 0:
        print(f"Epoch {epoch} | Loss: {loss}")

print("\nFinal weights:")
print(weights)

print("\nPredictions:")
print(y_hat.round(3))
