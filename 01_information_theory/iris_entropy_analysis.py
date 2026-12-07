from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt

def pmf_univariate(samples):
    """
    Compute the PMF of a list of integer samples.
    Returns: (values, pmf)
    """
    # Step 1: count frequencies
    freq = {}
    for x in samples:
        if x in freq:
            freq[x] += 1
        else:
            freq[x] = 1
    
    # Step 2: convert counts to probabilities
    total = len(samples)
    values = sorted(freq.keys())
    pmf = [freq[v] / total for v in values]
    
    return values, pmf

def entropy(pmf):
    """Compute discrete entropy H(X) = -sum p log2 p."""
    pmf = np.array(pmf, dtype=float)
    pmf = pmf[pmf > 0]      # avoid log(0)
    return -np.sum(pmf * np.log2(pmf))

def pmf_multivariate(data_matrix):
    rows, columns = data_matrix.shape
    unique_rows_array, pmf_vector = np.unique(data_matrix, axis=0, return_counts=True)
    return unique_rows_array, pmf_vector / rows

def joint_entropy_from_pmf(pmf_vector):
    p = pmf_vector[pmf_vector > 0]
    return -np.sum(p * np.log2(p))

# Load dataset
iris = load_iris()
X = iris.data
feature_names = iris.feature_names

# Discretize by rounding
X_discrete = np.round(X).astype(int)

# Compute and plot PMF for each feature
from pathlib import Path

output_dir = Path("results/assignment1")
output_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for i, ax in enumerate(axes.flat):
    samples = list(X_discrete[:, i])
    values, pmf = pmf_univariate(samples)

    ax.stem(values, pmf)
    ax.set_title(feature_names[i])
    ax.set_xlabel("Discretized value")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.3)

fig.suptitle("Iris Dataset - Empirical Probability Mass Functions")

fig.tight_layout()

fig.savefig(
    output_dir / "iris_feature_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
# plt.show()
# Compute entropy of each feature
entropies = {}

for i in range(4):
    samples = list(X_discrete[:, i])
    _, pmf = pmf_univariate(samples)
    H = entropy(pmf)
    entropies[feature_names[i]] = H

# Print results
for name, H in entropies.items():
    print(f"{name}: {H:.4f} bits")

    

unique_rows, pmf_vec = pmf_multivariate(X_discrete)

# Joint entropy
H_joint = joint_entropy_from_pmf(pmf_vec)

print("Joint Entropy of full Iris dataset =", H_joint, "bits")



