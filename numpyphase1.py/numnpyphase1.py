import numpy as np

a = np.array([[1, 2, 3],
              [4, 5, 6]])   # shape (2, 3) → 2 rows, 3 columns

print(a.sum(axis=0))  # [5, 7, 9]   → collapsed rows (axis 0), result shape (3,)
print(a.sum(axis=1))  # [6, 15]     → collapsed cols (axis 1), result shape (2,)






import numpy as np

a = np.array([[1, 2, 3],
              [4, 5, 6]])   # shape (2, 3)

print("Full array:")
print(a)

print("\nSum axis=0 (collapse rows → column sums):")
print(a.sum(axis=0))   # [5 7 9]

print("\nSum axis=1 (collapse cols → row sums):")
print(a.sum(axis=1))   # [6 15]