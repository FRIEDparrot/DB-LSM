def _build_distance_filter_matrix(
    self,
    points: np.ndarray,
    volumes: np.ndarray | None = None,
):
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    r = float(self.filter_radius)

    if r <= 0.0:
        return diags(np.ones(n), format="csr")

    tree = cKDTree(points)

    # Undirected neighbor pairs i < j within radius.
    pairs = tree.query_pairs(r, output_type="ndarray")

    diag = np.arange(n, dtype=np.int64)

    if pairs.size == 0:
        row = diag
        col = diag
    else:
        pairs = pairs.reshape(-1, 2).astype(np.int64, copy=False)

        # Mirror pairs to get directed rows for row-normalized filtering.
        row = np.concatenate([pairs[:, 0], pairs[:, 1], diag])
        col = np.concatenate([pairs[:, 1], pairs[:, 0], diag])

    dist = np.linalg.norm(points[row] - points[col], axis=1)

    w = np.maximum(0.0, ((r - dist) / r) ** self.p)

    if volumes is not None:
        w = w * volumes[col]

    H = coo_matrix((w, (row, col)), shape=(n, n)).tocsr()

    row_sum = np.asarray(H.sum(axis=1)).ravel()
    inv_row_sum = np.divide(
        1.0,
        row_sum,
        out=np.zeros_like(row_sum),
        where=row_sum > 1e-16,
    )

    return diags(inv_row_sum).dot(H).tocsr()
