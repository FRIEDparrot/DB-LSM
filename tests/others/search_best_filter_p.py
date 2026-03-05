import numpy as np
from scipy.ndimage import distance_transform_edt

# Target matrix (scaled by 1/6)
target_mat = np.array([
    [0, 1, 0],
    [1, 2, 1],
    [0, 1, 0]
]) / 6.0

# Initial matrix
A = np.zeros((3, 3))
A[1, 1] = 1


def compute_filter(r_max, p):
    A_new = np.zeros_like(A)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            mat = np.zeros_like(A)
            mat[i, j] = 1
            dist = distance_transform_edt(1 - mat)
            r_nom = np.maximum((r_max - dist) / r_max, np.zeros_like(dist))
            A_new[i][j] = float(np.sum(r_nom ** p * A)) / np.sum(r_nom ** p)
    return A_new


def compute_error(result, target):
    """Compute mean squared error between result and target"""
    return np.mean((result - target) ** 2)


# Grid search
print("Performing grid search...")
print(f"Target matrix:\n{target_mat}\n")

# Search ranges
r_max_values = np.linspace(0.5, 3.0, 50)  # r_max from 0.5 to 3.0
p_values = np.linspace(0.1, 5.0, 50)  # p from 0.1 to 5.0

best_error = float('inf')
best_r_max = None
best_p = None
best_result = None

# Grid search
for r_max in r_max_values:
    for p in p_values:
        result = compute_filter(r_max, p)
        error = compute_error(result, target_mat)

        if error < best_error:
            best_error = error
            best_r_max = r_max
            best_p = p
            best_result = result

print("=" * 60)
print("GRID SEARCH RESULTS")
print("=" * 60)
print(f"Best r_max: {best_r_max:.4f}")
print(f"Best p: {best_p:.4f}")
print(f"Best MSE: {best_error:.6e}")
print(f"\nBest result matrix:")
print(best_result)
print(f"\nTarget matrix:")
print(target_mat)
print(f"\nDifference:")
print(best_result - target_mat)

# Fine-tuned search around the best values
print("\n" + "=" * 60)
print("FINE-TUNED SEARCH")
print("=" * 60)

r_max_fine = np.linspace(max(0.1, best_r_max - 0.2), best_r_max + 0.2, 100)
p_fine = np.linspace(max(0.1, best_p - 0.2), best_p + 0.2, 100)

best_error_fine = float('inf')
best_r_max_fine = None
best_p_fine = None
best_result_fine = None

for r_max in r_max_fine:
    for p in p_fine:
        result = compute_filter(r_max, p)
        error = compute_error(result, target_mat)

        if error < best_error_fine:
            best_error_fine = error
            best_r_max_fine = r_max
            best_p_fine = p
            best_result_fine = result

print(f"Best r_max (fine-tuned): {best_r_max_fine:.6f}")
print(f"Best p (fine-tuned): {best_p_fine:.6f}")
print(f"Best MSE (fine-tuned): {best_error_fine:.6e}")
print(f"\nBest result matrix (fine-tuned):")
print(best_result_fine)
print(f"\nTarget matrix:")
print(target_mat)
print(f"\nDifference:")
print(best_result_fine - target_mat)
print(f"\nRelative error (%):")
with np.errstate(divide='ignore', invalid='ignore'):
    rel_error = np.abs((best_result_fine - target_mat) / target_mat * 100)
    rel_error = np.where(target_mat == 0, 0, rel_error)
print(rel_error)

# Test specific common values
print("\n" + "=" * 60)
print("TESTING COMMON VALUES")
print("=" * 60)

test_cases = [
    (1.0, 1.0),
    (1.5, 1.0),
    (2.0, 1.0),
    (np.sqrt(2), 1.0),
    (np.sqrt(2), 2.0),
    (1.414, 1.0),
    (1.5, 2.0),
]

for r_max, p in test_cases:
    result = compute_filter(r_max, p)
    error = compute_error(result, target_mat)
    print(f"\nr_max={r_max:.4f}, p={p:.4f}, MSE={error:.6e}")
    print(result)
