from ucimlrepo import fetch_ucirepo 
import numpy as np
from sklearn.preprocessing import StandardScaler

  
# fetch dataset 
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17) 
  
# data (as pandas dataframes) 
X = breast_cancer_wisconsin_diagnostic.data.features 
y = breast_cancer_wisconsin_diagnostic.data.targets 
  
# metadata 
##print(breast_cancer_wisconsin_diagnostic.metadata) 
  
# variable information 
##print(breast_cancer_wisconsin_diagnostic.variables) 

X_np = X.to_numpy(dtype=float)
y_np = y.squeeze().to_numpy()   # shape (n,)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_np)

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
    # Return clusters as INDEX arrays (needed for TCE)
    clusters_idx = [np.where(labels == g)[0] for g in range(G)]
    return clusters_idx, labels

"""
    # ----- Build and return cluster data matrices -----
    clusters, labels = kmeans(X_scaled, G, random_state=0, return_labels=True)

    return clusters
"""

def entropy(labels):
    values, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))

def total_cluster_entropy(clusters, y):
    n = len(y)
    TCE = 0.0

    for idx in clusters:
        nk = len(idx)
        if nk == 0:
            continue
        TCE += nk * entropy(y[idx])
    return TCE / n


n_runs = 20
G = 2

tce_random = []
tce_kpp = []

for seed in range(n_runs):
    # Random initialization
    clusters_r, _ = kmeans(
        X_scaled, G,
        init="random",
        random_state=seed
    )
    tce_random.append(total_cluster_entropy(clusters_r, y_np))

    # k-means++ initialization
    clusters_kpp, _ = kmeans(
        X_scaled, G,
        init="kmeans++",
        random_state=seed
    )
    tce_kpp.append(total_cluster_entropy(clusters_kpp, y_np))

print("Random init:")
print("  Mean TCE =", np.mean(tce_random))
print("  Std  TCE =", np.std(tce_random))

print("\nk-means++ init:")
print("  Mean TCE =", np.mean(tce_kpp))
print("  Std  TCE =", np.std(tce_kpp))