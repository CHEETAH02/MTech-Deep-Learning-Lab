print("\nLists")

list1 = [3, 2, 5, 7]
print(f"Original: {list1}")
list1.sort(reverse=True)
print(f"Sorted in reverse: {list1}")
list1.append(7)
print(f"Appended 7: {list1}")
list1.reverse()
print(f"Reversed: {list1}")
print(f"Count of 7: {list1.count(7)}")

list2 = list1.copy()
print(f"Copied list: {list2}")
print(f"Do they point to the same list? {id(list1) == id(list2)}")

print("\nTuples")

tuple1 = (1, 3, 5, 7, 1, 3, 5)
print(f"Original: {tuple1}")
print(f"Count of 3: {tuple1.count(3)}")

print("\nStrings")

sentence = "I am a MTech student"
print(f"Original: {sentence}")
if sentence.find("MTech"):
	print(f"Found word 'MTech' in sentence")
if "MTech" in sentence:
	sentence = sentence.replace("MTech", "BTech")
print(f"Replaced 'BTech' for 'MTech': {sentence}")

print("\nSets")

set1 = {1, 3, 5, 7, 9}
set2 = {2, 3, 5, 7, 11}

print(f"Set 1: {set1}")
print(f"Set 2: {set2}")

print(f"Union: {set1.union(set2)}")
print(f"Intersection: {set1.intersection(set2)}")
print(f"Set 1 - Set 2: {set1.difference(set2)}")
print(f"Set 2 - Set 1: {set2.difference(set1)}")
print(f"Symmetric Difference: {set2.symmetric_difference(set1)}")

set3 = {4, 6, 8, 10}
print(f"Set 3: {set3}")
print(f"Set 1 and 3 disjoint? {set1.isdisjoint(set3)}")

print("\nDictionaries")

dict1 = {
    "id": 251090130028,
    "name": "Chetan S",
    "GPA": [8.67, 9.04, 9.18, 10]
}

print(f"Original: {dict1}")
print(f"Items: {dict1.items()}")
print(f"Keys: {dict1.keys()}")

qualifications = ["BE", "MTech"]
dict2 = {"qualifications": qualifications}
print(f"New Dictionary: {dict2}")
merged_dict = dict1 | dict2
print(f"Merged Dictionary: {merged_dict}")