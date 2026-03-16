import numpy as np

arr = [1, 2, 3, 4, 5]
print(f"Original List:\n{arr}")
print(f"List Type: {type(arr)}")

arr = np.array(arr)
print(f"\nConverted to np array:\n{arr}")
print(f"Array Type: {type(arr)}")

arr = arr.reshape((5, 1))
print(f"\nReshaped Array:\n{arr}")
print(f"Array Shape: {arr.shape}")

arr = np.random.randint(1, 10, (3, 5))
print(f"\nRandom Array:\n{arr}")
# print(f"Array Shape: {arr.shape}")
print(f"\nSub-array [1:2, 3:5]: {arr[1:2, 3:5]}")
# print(f"Sub-array Shape: {arr[1:2, 3:5].shape}")

print(f"\nArray Range (0, 11, 2): {np.arange(1, 11, 2)}")
print(f"\nLinear Space (0, 10, 6): {np.linspace(0, 10, 6)}")

arr1 = np.random.randint(1, 11, (3, 4))
arr2 = np.random.randint(1, 11, (3, 4))
print(f"\nRandom Array arr1:\n{arr1}")
print(f"Random Array arr2:\n{arr2}")
print(f"arr1 + arr2:\n{arr1 + arr2}")
# print(f"arr1 - arr2:\n{arr1 - arr2}")
# print(f"arr1 * arr2:\n{arr1 * arr2}")
# print(f"arr1 / arr2:\n{arr1 / arr2}")
print(f"arr1 > arr2:\n{arr1 > arr2}")

# print("\nNumpy In-built Functions:")
# print(f"arr1 + arr2:\n{np.add(arr1, arr2)}")
print(f"arr1 - arr2:\n{np.subtract(arr1, arr2)}")
# print(f"arr1 * arr2:\n{np.multiply(arr1, arr2)}")
# print(f"arr1 / arr2:\n{np.divide(arr1, arr2)}")
print(f"Dot Product:\n{np.dot(arr1, arr2.T)}")