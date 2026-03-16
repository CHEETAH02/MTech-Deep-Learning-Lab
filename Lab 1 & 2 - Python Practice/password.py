import random
from string import digits, ascii_letters, punctuation

allowed_characters = ''.join((ascii_letters, digits, punctuation))
print(f"Allowed Characters: {allowed_characters}")
password = []

for _ in range(12):
	password.append(random.choice(allowed_characters))

password = ''.join(password)
print(f"Your Password: {password}")