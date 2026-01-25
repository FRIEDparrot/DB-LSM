import numpy as np 


def build_affine_mat(dx: float, dy: float, dz: float):
    affine_mat = np.array(
        [
            [1.0, 0, 0, dx],
            [0, 1.0, 0, dy],
            [0, 0, 1.0, dz],
            [0, 0, 0, 1.0],
        ],
        dtype=np.float64,
    )
    return affine_mat.reshape(-1)

    