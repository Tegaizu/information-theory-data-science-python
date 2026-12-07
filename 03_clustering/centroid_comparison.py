# kmeans_centroid_methods_tce.py
# Run-ready script: tests centroid update methods (mean / median / mode) on
# Breast Cancer Wisconsin (Diagnostic) using Total Cluster Entropy (TCE).
#
# Requirements:
#   pip install ucimlrepo numpy scikit-learn

import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler


# ----------------------------
# Entropy + Total Cluster Entropy (external validation)
# ----------------------------
def entropy(class_labels):
    """Discrete entropy in bits."""
    values, counts = np.unique(class_labels, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


def total_cluster_entropy(clusters_idx, y):
    """
    TCE = (1/n) * sum_k n_k * H(C_k)
    clusters_idx: list of index arrays, one per cluster
    y: ground-truth labels (shape n,)
    """
    n = len(y)
    tce = 0.0
    for idx in clusters_idx:
        nk = len(idx)
        if nk == 0:
            continue
        tce += nk * entropy(y[idx])
    return tce / n


# ----------------------------
# Centroid computation methods
# ----------------------------
def centroid_of_cluster(X_cluster, method="mean"):
    """
    Compute centroid for one cluster.
    method: "mean", "median", "mode"
    """
    if X_cluster.shape[0] == 0:
        raise ValueError("Empty cluster.")

    if method == "mean":
        return X_cluster.mean(axis=0)

    if method == "median":
        return np.median(X_cluster, axis=0)

    if method == "mode":
        # Mode per feature (works best if features are discrete/integers)
        modes = np.zeros(X_cluster.shape[1], dtype=X_cluster.dtype)
        for j in range(X_cluster.shape[1]):
            vals, counts = np.unique(X_cluster[:, j], return_counts=True)
            modes[j] = vals[np.argmax(counts)]
        return modes

    raise ValueError('method must be "mean", "median", or "mode".')


# ----------------------------
# K-means (from scratch) with selectable centroid method
# ----------------------------
def kmeans_general(D, G, centroid_method="mean", max_iter=100, tol=1e-6,
                   init="kmeans++", random_state=None):
    """
    Returns:
      clusters_idx: list of arrays of indices for each cluster
      labels: array of cluster labels for each sample
    """
    D = np.asarray(D)
    N, d = D.shape
    if not (1 <= G <= N):
        raise ValueError("G must be between 1 and N.")

    rng = np.random.default_rng(random_state)

    # ----- Initialization -----
    if init == "random":
        centroids = D[rng.choice(N, size=G, replace=False)].copy()
    elif init == "kmeans++":
        centroids = np.empty((G, d), dtype=D.dtype)
        centroids[0] = D[rng.integers(N)]
        for k in range(1, G):
            # squared distance to nearest existing centroid
            dist2 = np.min(((D[:, None, :] - centroids[None, :k, :]) ** 2).sum(axis=2), axis=1)
            s = dist2.sum()
            probs = dist2 / s if s > 0 else np.ones(N) / N
            centroids[k] = D[rng.choice(N, p=probs)]
    else:
        raise ValueError('init must be "random" or "kmeans++".')

    labels = np.full(N, -1, dtype=int)

    # ----- Iterate: assignment + update -----
    for _ in range(max_iter):
        # Assignment step (Euclidean distance)
        dist2 = ((D[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)  # (N, G)
        new_labels = np.argmin(dist2, axis=1)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Update step
        new_centroids = np.empty_like(centroids)
        for g in range(G):
            members = D[labels == g]
            if len(members) == 0:
                # Empty cluster -> reinit centroid
                new_centroids[g] = D[rng.integers(N)]
            else:
                new_centroids[g] = centroid_of_cluster(members, method=centroid_method)

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    clusters_idx = [np.where(labels == g)[0] for g in range(G)]
    return clusters_idx, labels


# ----------------------------
# Discretization for "mode" centroid (k-modes-like update)
# ----------------------------
def discretize_for_mode(X_scaled, granularity=2.0):
    """
    Convert continuous scaled features into discrete integers for mode computation.
    Simple approach: round(granularity * x).
    - Larger granularity => finer bins (more distinct integer values).
    """
    return np.rint(X_scaled * granularity).astype(int)


# ----------------------------
# Main: load dataset, run experiments
# ----------------------------
def main():
    # Load dataset (Breast Cancer Wisconsin Diagnostic)
    data = fetch_ucirepo(id=17)
    X = data.data.features
    y = data.data.targets

    X_np = X.to_numpy(dtype=float)
    y_np = y.squeeze().to_numpy()  # labels like 'M'/'B'

    # Scale features (important for Euclidean-distance k-means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_np)

    # Discretize for mode-based centroid update
    X_mode = discretize_for_mode(X_scaled, granularity=2.0)

    # Settings
    G = 2
    n_runs = 20
    init_method = "kmeans++"  # you can also try "random"

    # Baseline label entropy
    Hc = entropy(y_np)
    print(f"Label entropy H(C): {Hc:.6f}\n")

    # Evaluate centroid methods
    results = {}

    for method in ["mean", "median", "mode"]:
        tces = []
        sizes = None

        for seed in range(n_runs):
            if method == "mode":
                clusters_idx, _ = kmeans_general(
                    X_mode, G, centroid_method="mode",
                    init=init_method, random_state=seed
                )
            else:
                clusters_idx, _ = kmeans_general(
                    X_scaled, G, centroid_method=method,
                    init=init_method, random_state=seed
                )

            tces.append(total_cluster_entropy(clusters_idx, y_np))

            if seed == 0:
                sizes = [len(c) for c in clusters_idx]

        results[method] = (float(np.mean(tces)), float(np.std(tces)), sizes)

    # Print results
    print(f"Initialization: {init_method}, G={G}, runs={n_runs}\n")
    for method, (m, s, sizes) in results.items():
        note = ""
        if method == "mode":
            note = "  (mode uses discretized X)"
        print(f"{method.upper():6s} centroid -> Mean TCE = {m:.6f}, Std = {s:.6f}, "
              f"example sizes={sizes}{note}")

    # Identify best (lowest mean TCE)
    best_method = min(results.keys(), key=lambda k: results[k][0])
    best_mean = results[best_method][0]
    reduction = (Hc - best_mean) / Hc if Hc > 0 else np.nan
    print(f"\nBest method by mean TCE: {best_method.upper()} (Mean TCE={best_mean:.6f})")
    print(f"Relative impurity reduction vs H(C): {reduction*100:.2f}%")

    print("\nTip: Try changing granularity (e.g., 1.0, 2.0, 3.0) for MODE, "
          "and try init='random' to see sensitivity to initialization.")


if __name__ == "__main__":
    main()
