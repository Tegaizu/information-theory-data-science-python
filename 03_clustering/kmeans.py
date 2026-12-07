import numpy as np

def kmeans(D, G, max_iter=100, tol=1e-6, init="kmeans++", random_state=None):
    """
    K-means clustering from scratch.

    Parameters
    ----------
    D : array-like, shape (N, d)
        Data matrix: N samples (rows), d features (columns).
    G : int
        Number of clusters.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on centroid movement (L2 norm).
    init : str
        "random" or "kmeans++".
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    clusters : list of np.ndarray
        List [D1, D2, ..., DG], where Di contains the samples assigned to cluster i.
    """
    D = np.asarray(D, dtype=float)
    N, d = D.shape
    if G <= 0 or G > N:
        raise ValueError("G must be between 1 and number of samples N.")

    rng = np.random.default_rng(random_state)

    # ----- Initialization -----
    if init == "random":
        # pick G distinct points as initial centroids
        centroids = D[rng.choice(N, size=G, replace=False)]
    elif init == "kmeans++":
        centroids = np.empty((G, d), dtype=float)
        # first centroid: random point
        centroids[0] = D[rng.integers(N)]
        # next centroids
        for k in range(1, G):
            # squared distance to nearest existing centroid
            dist2 = np.min(((D[:, None, :] - centroids[None, :k, :]) ** 2).sum(axis=2), axis=1)
            probs = dist2 / dist2.sum() if dist2.sum() > 0 else np.ones(N) / N
            centroids[k] = D[rng.choice(N, p=probs)]
    else:
        raise ValueError('init must be "random" or "kmeans++".')

    labels = np.full(N, -1, dtype=int)

    # ----- Main loop: assignment + update -----
    for _ in range(max_iter):
        # Assignment step: nearest centroid (Euclidean)
        dist2 = ((D[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)  # (N, G)
        new_labels = np.argmin(dist2, axis=1)

        # If assignments don't change, stop
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Update step: recompute centroids as mean of assigned points
        new_centroids = np.empty_like(centroids)
        for g in range(G):
            members = D[labels == g]
            if len(members) == 0:
                # Handle empty cluster: reinitialize centroid to a random data point
                new_centroids[g] = D[rng.integers(N)]
            else:
                new_centroids[g] = members.mean(axis=0)

        # Check centroid movement for convergence
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    # ----- Build and return cluster data matrices -----
    clusters = [D[labels == g] for g in range(G)]
    return clusters

if __name__ == "__main__":
    # simple 2D toy data
    D = np.array([
        [0, 0], [0.2, 0.1], [0.1, -0.1],
        [5, 5], [5.1, 4.9], [4.9, 5.2]
    ])
    clusters = kmeans(D, G=2, init="kmeans++", random_state=0)
    for i, Ci in enumerate(clusters, 1):
        print(f"Cluster {i} size:", Ci.shape[0])
        print(Ci)
