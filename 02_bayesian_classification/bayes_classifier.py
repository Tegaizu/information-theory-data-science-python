import numpy as np
from sklearn.neighbors import KernelDensity
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from ucimlrepo import fetch_ucirepo 
import numpy as np
from sklearn.preprocessing import StandardScaler

  
# fetch dataset 
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17) 
  
# data (as pandas dataframes) 
X = breast_cancer_wisconsin_diagnostic.data.features 
y = breast_cancer_wisconsin_diagnostic.data.targets 
  
# fetch dataset 
#wine_quality = fetch_ucirepo(id=186) 
  
# data (as pandas dataframes) 
#X = wine_quality.data.features 
#y = wine_quality.data.targets 

""""  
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

X_train, X_test, y_train, y_test = train_test_split(
    X_np, y_np,
    test_size=0.3,
    random_state=0,
    stratify=y_np
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)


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

y_pred = bayes_classifier_kde(
    X_train_s, y_train, X_test_s, bandwidth=0.4
)

#print((y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
