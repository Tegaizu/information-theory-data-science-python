import numpy as np
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler


# ----------------------------
# Entropy + Total Cluster Entropy (external validation)
# ----------------------------
def entropy(class_labels):
    values, counts = np.unique(class_labels, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


def total_cluster_entropy(clusters_idx, y):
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
    if X_cluster.shape[0] == 0:
        raise ValueError("Empty cluster.")

    if method == "mean":
        return X_cluster.mean(axis=0)

    if method == "median":
        return np.median(X_cluster, axis=0)

    if method == "mode":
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
    D = np.asarray(D)
    N, d = D.shape
    if not (1 <= G <= N):
        raise ValueError("G must be between 1 and N.")

    rng = np.random.default_rng(random_state)

    # Initialization
    if init == "random":
        centroids = D[rng.choice(N, size=G, replace=False)].copy()
    elif init == "kmeans++":
        centroids = np.empty((G, d), dtype=D.dtype)
        centroids[0] = D[rng.integers(N)]
        for k in range(1, G):
            dist2 = np.min(((D[:, None, :] - centroids[None, :k, :]) ** 2).sum(axis=2), axis=1)
            s = dist2.sum()
            probs = dist2 / s if s > 0 else np.ones(N) / N
            centroids[k] = D[rng.choice(N, p=probs)]
    else:
        raise ValueError('init must be "random" or "kmeans++".')

    labels = np.full(N, -1, dtype=int)

    # Iterate: assignment + update
    for _ in range(max_iter):
        dist2 = ((D[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dist2, axis=1)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        new_centroids = np.empty_like(centroids)
        for g in range(G):
            members = D[labels == g]
            if len(members) == 0:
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
# Discretization for mode centroid
# ----------------------------
def discretize_for_mode(X_scaled, granularity=2.0):
    return np.rint(X_scaled * granularity).astype(int)


def main():
    # Load dataset
    data = fetch_ucirepo(id=17)
    X = data.data.features
    y = data.data.targets

    X_np = X.to_numpy(dtype=float)
    y_np = y.squeeze().to_numpy()  # 'M'/'B'

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_np)

    # Discretize for mode centroid
    X_mode = discretize_for_mode(X_scaled, granularity=2.0)

    # Settings
    G = 2
    n_runs = 20
    init_method = "kmeans++"

    # Baseline label entropy
    Hc = entropy(y_np)
    print(f"Label entropy H(C): {Hc:.6f}\n")
    print(f"Initialization: {init_method}, G={G}, runs={n_runs}\n")

    # Collect TCE per run for scatter plot
    tce_runs = {"mean": [], "median": [], "mode": []}

    for seed in range(n_runs):
        # mean
        clusters_idx, _ = kmeans_general(X_scaled, G, centroid_method="mean",
                                         init=init_method, random_state=seed)
        tce_runs["mean"].append(total_cluster_entropy(clusters_idx, y_np))

        # median
        clusters_idx, _ = kmeans_general(X_scaled, G, centroid_method="median",
                                         init=init_method, random_state=seed)
        tce_runs["median"].append(total_cluster_entropy(clusters_idx, y_np))

        # mode (discretized)
        clusters_idx, _ = kmeans_general(X_mode, G, centroid_method="mode",
                                         init=init_method, random_state=seed)
        tce_runs["mode"].append(total_cluster_entropy(clusters_idx, y_np))

    # Print summary stats
    for method in ["mean", "median", "mode"]:
        m = float(np.mean(tce_runs[method]))
        s = float(np.std(tce_runs[method]))
        note = " (mode uses discretized X)" if method == "mode" else ""
        print(f"{method.upper():6s} centroid -> Mean TCE = {m:.6f}, Std = {s:.6f}{note}")

    # Scatter plot
    methods = ["mean", "median", "mode"]
    colors = {"mean": "tab:blue", "median": "tab:green", "mode": "tab:red"}

    plt.figure(figsize=(8, 5))
    for i, method in enumerate(methods):
        y_vals = tce_runs[method]
        x_vals = np.random.normal(i, 0.04, size=len(y_vals))  # jitter
        plt.scatter(x_vals, y_vals, alpha=0.7, color=colors[method], label=method.capitalize())

    plt.xticks(range(len(methods)), ["Mean", "Median", "Mode"])
    plt.ylabel("Total Cluster Entropy (TCE)")
    plt.title("TCE across runs for different centroid methods\nBreast Cancer Wisconsin (Diagnostic)")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

plt.tight_layout()

plt.savefig(
    "results/assignment3/centroid_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

plt.show()


if __name__ == "__main__":
    main()
