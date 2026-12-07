import numpy as np
from sklearn.neighbors import KernelDensity
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# fetch dataset 
wine_quality = fetch_ucirepo(id=186) 
  
# data (as pandas dataframes) 
X = wine_quality.data.features 
y = wine_quality.data.targets 

"""  
# metadata 
#print(wine_quality.metadata) 
  
# variable information 
#print(wine_quality.variables) 

#print(X.columns)
#print(y.columns)
#print(X.shape, y.shape)
#print(y.head())
"""
X_np = X.to_numpy(dtype=float)
y_np = y.squeeze().to_numpy()

n_runs = 10
splitter = StratifiedShuffleSplit(
    n_splits=n_runs,
    test_size=0.5,
    random_state=0
)



def bayes_classifier_kde(X_train, y_train, X_test, bandwidth=0.4):
    classes, counts = np.unique(y_train, return_counts=True)
    priors = counts / counts.sum()

    kde_models = {}
    for c in classes:
        kde_models[c] = KernelDensity(
            kernel="gaussian",
            bandwidth=bandwidth
        ).fit(X_train[y_train == c])

    scores = np.zeros((X_test.shape[0], len(classes)))

    for j, c in enumerate(classes):
        log_px_given_c = kde_models[c].score_samples(X_test)
        log_pc = np.log(priors[j])
        scores[:, j] = log_px_given_c + log_pc

    return classes[np.argmax(scores, axis=1)]

def naive_bayes_kde(X_train, y_train, X_test, bandwidth=0.4, kernel="gaussian", eps=1e-12):
    """
    Naive Bayes classifier using univariate KDE pdf estimators:
      p(x|c) = Π_k p(x_k | c)
    
    Parameters:
        X_train: (N, d) training features (preferably standardized)
        y_train: (N,) training labels
        X_test:  (M, d) test features (same scaling as train)
        bandwidth: KDE bandwidth
        kernel: KDE kernel
        eps: tiny value to avoid -inf if a KDE returns extremely small density
    
    Returns:
        y_pred: (M,) predicted labels
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test  = np.asarray(X_test, dtype=float)

    classes, counts = np.unique(y_train, return_counts=True)
    priors = counts / counts.sum()

    N, d = X_train.shape
    M = X_test.shape[0]

    # Fit one 1D KDE per (class, feature)
    kde = {c: [] for c in classes}
    for c in classes:
        Xc = X_train[y_train == c]  # shape (Nc, d)
        for k in range(d):
            # Fit KDE on the k-th feature only (1D)
            model = KernelDensity(kernel=kernel, bandwidth=bandwidth).fit(Xc[:, [k]])
            kde[c].append(model)

    # Score: log p(c) + sum_k log p(x_k | c)
    scores = np.zeros((M, len(classes)), dtype=float)

    for j, c in enumerate(classes):
        log_pc = np.log(priors[j])
        log_likelihood = np.zeros(M, dtype=float)

        for k in range(d):
            # score_samples expects shape (M, 1) for 1D KDE
            log_pk = kde[c][k].score_samples(X_test[:, [k]])
            log_pk = np.maximum(log_pk, np.log(eps))
            log_likelihood += log_pk

        scores[:, j] = log_pc + log_likelihood

    return classes[np.argmax(scores, axis=1)]

def gaussian_naive_bayes(X_train, y_train, X_test, reg=1e-6):
    classes, counts = np.unique(y_train, return_counts=True)
    priors = counts / counts.sum()

    N, d = X_train.shape
    M = X_test.shape[0]
    scores = np.zeros((M, len(classes)))

    for j, c in enumerate(classes):
        Xc = X_train[y_train == c]
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + reg  # avoid zero variance

        # log p(x|c) under diagonal Gaussian = sum_k log N(x_k; mu_k, var_k)
        log_likelihood = -0.5 * np.sum(np.log(2*np.pi*var) + ((X_test - mu)**2)/var, axis=1)
        scores[:, j] = np.log(priors[j]) + log_likelihood

    return classes[np.argmax(scores, axis=1)]

X_all = X_np
y_all = y_np


bandwidths_mv = [0.2, 0.4, 0.6, 0.8, 1.0]
results_mv = {}

for bw in bandwidths_mv:
    accs = []
    for train_idx, test_idx in splitter.split(X_all, y_all):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        y_pred = bayes_classifier_kde(X_train_s, y_train, X_test_s, bandwidth=bw)
        accs.append(accuracy_score(y_test, y_pred))

    results_mv[bw] = (np.mean(accs), np.std(accs))

bandwidths_nb_kde = [0.4, 0.6, 0.8, 1.0, 1.2]
results_nb_kde = {}

for bw in bandwidths_nb_kde:
    accs = []
    for train_idx, test_idx in splitter.split(X_all, y_all):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        y_pred = naive_bayes_kde(X_train_s, y_train, X_test_s, bandwidth=bw)
        accs.append(accuracy_score(y_test, y_pred))

    results_nb_kde[bw] = (np.mean(accs), np.std(accs))

regs = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
results_gnb = {}

for r in regs:
    accs = []
    for train_idx, test_idx in splitter.split(X_all, y_all):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        y_pred = gaussian_naive_bayes(X_train_s, y_train, X_test_s, reg=r)
        accs.append(accuracy_score(y_test, y_pred))

    results_gnb[r] = (np.mean(accs), np.std(accs))

print("\nMultivariate KDE Bayes:")
for bw, (m, s) in results_mv.items():
    print(f"bandwidth={bw}: {m:.3f} ± {s:.3f}")

print("\nNaive Bayes (KDE):")
for bw, (m, s) in results_nb_kde.items():
    print(f"bandwidth={bw}: {m:.3f} ± {s:.3f}")

print("\nGaussian Naive Bayes:")
for r, (m, s) in results_gnb.items():
    print(f"reg={r}: {m:.3f} ± {s:.3f}")
