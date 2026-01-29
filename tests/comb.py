from scipy.special import comb 
import numpy as np

n = 2

kel_1d = np.array([comb(2 * n, k, exact=True) for k in range(2 * n + 1)])
kel_2d = np.outer(kel_1d, kel_1d)

print("1D Combination Coefficients:", kel_1d)
print("2D Combination Coefficients:\n", kel_2d)
