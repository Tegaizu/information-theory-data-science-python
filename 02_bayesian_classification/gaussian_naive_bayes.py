import numpy as np
from sklearn.neighbors import KernelDensity
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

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

""""
y_pred = gaussian_naive_bayes(X_train_s, y_train, X_test_s)

print("Gaussian Naive Bayes accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
"""
y_pred_scaled = gaussian_naive_bayes(X_train_s, y_train, X_test_s)
y_pred_raw    = gaussian_naive_bayes(X_train,   y_train, X_test)

print("Scaled acc:", accuracy_score(y_test, y_pred_scaled))
print("Raw acc:",    accuracy_score(y_test, y_pred_raw))