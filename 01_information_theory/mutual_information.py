from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt


def mutual_information_discrete(x, y):
    """
    Compute discrete mutual information I(X;Y) between two 1D discrete variables x and y.
    x, y: 1D arrays of same length (discrete, e.g. integers).
    Returns: MI in bits.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    assert x.shape == y.shape

    # Joint pmf via unique pairs
    pairs = np.stack((x, y), axis=1)  # shape (N, 2)
    unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)
    p_xy = counts / counts.sum()

    x_vals = unique_pairs[:, 0]
    y_vals = unique_pairs[:, 1]

    # Marginal p(x)
    px_dict = {}
    py_dict = {}

    for xv, yv, p in zip(x_vals, y_vals, p_xy):
        px_dict[xv] = px_dict.get(xv, 0.0) + p
        py_dict[yv] = py_dict.get(yv, 0.0) + p

    mi = 0.0
    for xv, yv, p in zip(x_vals, y_vals, p_xy):
        px = px_dict[xv]
        py = py_dict[yv]
        # p, px, py must all be > 0 by construction
        mi += p * np.log2(p / (px * py))

    return mi

# Load Iris
iris = load_iris()
X = iris.data                # shape (150, 4)
feature_names = iris.feature_names

# Discretize features (as in previous exercises)
X_discrete = np.round(X).astype(int)

# Compute MI for all feature pairs and find the largest
num_features = X_discrete.shape[1]
max_mi = -np.inf
best_pair = None

for i in range(num_features):
    for j in range(i + 1, num_features):
        xi = X_discrete[:, i]
        xj = X_discrete[:, j]
        mi_ij = mutual_information_discrete(xi, xj)

        print(f"I({feature_names[i]}; {feature_names[j]}) = {mi_ij:.4f} bits")

        if mi_ij > max_mi:
            max_mi = mi_ij
            best_pair = (i, j)

print("\nPair with largest mutual information:")
print(f"{feature_names[best_pair[0]]} and {feature_names[best_pair[1]]} with MI = {max_mi:.4f} bits")