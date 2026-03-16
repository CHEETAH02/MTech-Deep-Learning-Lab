import numpy as np

# Single neuron
inputs = np.array([[1.2],
                   [5.1],
                   [2.1]])  # shape (3,1)

weights = np.array([[3.1, 2.1, 8.7]])  # shape (1,3)
bias = np.array([[3]])                  # shape (1,1)

z = np.dot(weights, inputs) + bias
print(z)


# Single input, layer of 3 neurons
inputs = np.array([[1],
                   [2],
                   [3],
                   [2.5]])  # shape (4,1)

weights1 = np.array([[0.2, 0.8, -0.5, 1.0]])
weights2 = np.array([[0.5, -0.91, 0.26, -0.5]])
weights3 = np.array([[0.26, -0.27, 0.17, 0.87]])
weights = np.vstack([weights1, weights2, weights3])  # shape (3,4)

bias1 = 2
bias2 = 3
bias3 = 0.5
bias = np.array([[bias1],
                 [bias2],
                 [bias3]])  # shape (3,1)

z1 = np.dot(weights1, inputs) + bias1
z2 = np.dot(weights2, inputs) + bias2
z3 = np.dot(weights3, inputs) + bias3

z = np.dot(weights, inputs) + bias
print(z1, z2, z3)
print(z)
print(inputs.shape, weights.shape, bias.shape)


# Batch of inputs
input1 = [1, 2, 3, 2.5]
input2 = [2, 5, -1, 2]
input3 = [-1.5, 2.7, 3.3, -0.8]

inputs = np.array([input1,
                   input2,
                   input3]).T  # shape (4,3), each column = one input

weight1 = [0.2, 0.8, -0.5, 1]
weight2 = [0.5, -0.91, 0.26, -0.5]
weight3 = [-0.26, -0.27, 0.17, 0.87]
weights = np.array([weight1, weight2, weight3])  # shape (3,4)

bias = np.array([[2],
                 [3],
                 [0.5]])  # shape (3,1)

z = np.dot(weights, inputs) + bias
print(inputs.shape, weights.shape, bias.shape)
print(z)


# Two-layer network
inputs = np.array([[1, 2, 3, 2.5],
                   [2, 5, -1, 2],
                   [-1.5, 2.7, 3.3, -0.8]]).T  # shape (4,3)

h1Weights = np.array([[0.2, 0.8, -0.5, 1],
                      [0.5, -0.91, 0.26, -0.5],
                      [-0.26, -0.27, 0.17, 0.87]])  # shape (3,4)
h1Biases = np.array([[2],
                     [3],
                     [0.5]])  # shape (3,1)

h2Weights = np.array([[0.1, -0.14, 0.5],
                      [-0.5, 0.12, -0.33],
                      [-0.44, 0.73, -0.13]])  # shape (3,3)
h2Biases = np.array([[-1],
                     [2],
                     [-0.5]])  # shape (3,1)

print(inputs.shape, h1Weights.shape, h1Biases.shape)
z1 = np.dot(h1Weights, inputs) + h1Biases
print(z1.shape, h2Weights.shape, h2Biases.shape)
z2 = np.dot(h2Weights, z1) + h2Biases

print(f"z1:\n{z1}")
print(f"z2:\n{z2}")
