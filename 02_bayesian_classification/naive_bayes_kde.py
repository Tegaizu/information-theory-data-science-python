import numpy as np
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from ucimlrepo import fetch_ucirepo 

# fetch dataset 
wine_quality = fetch_ucirepo(id=186) 
  
# data (as pandas dataframes) 
X = wine_quality.data.features 
y = wine_quality.data.targets 

X_np = X.to_numpy(dtype=float)
y_np = y.squeeze().to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X_np, y_np, test_size=0.3, random_state=0, stratify=y_np
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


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
            log_likelihood += log_pk

        scores[:, j] = log_pc + log_likelihood

    return classes[np.argmax(scores, axis=1)]

y_pred_nb = naive_bayes_kde(X_train_s, y_train, X_test_s, bandwidth=1.0)

print("Naive Bayes (KDE) accuracy:", accuracy_score(y_test, y_pred_nb))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_nb))
print(y_np[:10], y_np.shape, type(y_np[0]))
print(np.unique(y_np, return_counts=True))