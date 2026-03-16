a = 2
b = 4
res = a + b
print(f"a = {a}")
print(f"b = {b}")
print(f"a + b = {res}")

name = input("What is your name? ")
age = int(input("What is your age? "))

if age >= 18:
	print(f"{name} is an adult")
elif age >= 13:
	print(f"{name} is a teenager")
else:
	print(f"{name} is a child")

isAdult = True if age >= 18 else False
print(f"Adult? {isAdult}")

for i in range(4):
	print(i)

num = 4
while num > 0:
	print(num)
	num -= 1

num = [1, 2, 3, 4, 5, 6, 7, 8]
print("Single line loop:")
[print(n, end=" ") for n in num[::-1]]