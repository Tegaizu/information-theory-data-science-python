# Information Theory and Statistical Machine Learning in Python

A collection of scientific computing and machine learning experiments implementing information theory metrics, Bayesian classification and K-means clustering using Python, NumPy, SciPy and scikit-learn.

## Project Overview

This project was developed as part of the Information Theory and Data Science coursework of the MSc in Mechatronics Engineering at the University of Rome Tor Vergata.

The objective is to investigate the mathematical foundations of statistical machine learning through custom algorithm implementations, experimental evaluation and data visualization.

Rather than relying exclusively on prebuilt machine learning estimators, the project implements several core algorithms and mathematical operations directly using NumPy.

## Technologies

- Python 3.12.10
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- UCI Machine Learning Repository API

## Key Features

- Shannon entropy, joint entropy and conditional entropy
- Mutual information
- Discrete and continuous KL divergence
- Numerical integration and analytical validation
- Empirical probability mass functions
- Multivariate KDE Bayesian classification
- Univariate KDE Naive Bayes classification
- Gaussian Naive Bayes implemented from scratch
- K-means clustering implemented from scratch
- Random and K-means++ initialization
- Alternative centroid update strategies
- Entropy-based clustering evaluation
- Hyperparameter sensitivity analysis
- Repeated experiments and statistical performance evaluation

## 1. Information Theory

This module implements fundamental information theory metrics and applies them to discrete probability distributions, continuous Gaussian distributions and real-world data.

### Implemented Metrics

- Shannon entropy
- Joint entropy
- Conditional entropy
- Mutual information
- Kullback–Leibler divergence
- Univariate and multivariate probability mass functions

### Numerical Validation

Continuous KL divergence between Gaussian distributions was evaluated through numerical integration using SciPy and compared with its analytical closed-form expression.

| Method | KL divergence (nats) |
|---|---:|
| Numerical integration | 0.1353605156578264 |
| Analytical solution | 0.13536051565782636 |

The two approaches agree to floating-point precision.

### Iris Dataset Analysis

The four Iris features were discretized by rounding their values to integers. Empirical probability distributions, individual feature entropies, joint entropy and pairwise mutual information were then evaluated.

| Feature | Entropy (bits) |
|---|---:|
| Sepal length | 1.8143 |
| Sepal width | 1.1624 |
| Petal length | 2.5119 |
| Petal width | 1.5497 |

Joint entropy: **4.4160 bits**

Total correlation: approximately **2.6223 bits**

![Iris feature distributions](results/assignment1/iris_feature_distributions.png)

### Pairwise Mutual Information

| Feature pair | Mutual information (bits) |
|---|---:|
| Sepal length – Sepal width | 0.1294 |
| Sepal length – Petal length | 0.9583 |
| Sepal length – Petal width | 0.5995 |
| Sepal width – Petal length | 0.3536 |
| Sepal width – Petal width | 0.2162 |
| Petal length – Petal width | 1.1363 |

Petal length and petal width exhibit the strongest statistical dependence among the evaluated feature pairs under the selected discretization method.

## 2. Bayesian Classification

Three Bayesian classification approaches are implemented and compared:

### Multivariate KDE Bayes Classifier

Estimates joint class-conditional probability densities using Kernel Density Estimation and applies a custom Bayesian decision rule based on class priors and log-likelihoods.

### Univariate KDE Naive Bayes

Estimates individual feature densities independently for each class and combines their log-likelihoods under the conditional independence assumption.

### Gaussian Naive Bayes

Implemented directly using NumPy, including:

- Class prior estimation
- Class-specific mean and variance estimation
- Variance regularization
- Gaussian log-likelihood computation
- Maximum posterior decision rule

### Breast Cancer Wisconsin Diagnostic Dataset

The multivariate KDE classifier achieved an accuracy of **89.47%** in the reported held-out experiment.

| Metric | Result |
|---|---:|
| Test samples | 171 |
| Correct predictions | 153 |
| Incorrect predictions | 18 |
| Accuracy | 89.47% |

### Wine Quality Dataset

The combined red and white Wine Quality dataset contains 6,497 samples across seven quality classes.

Classification performance was evaluated using 10 repeated stratified 50/50 train-test splits.

Feature standardization was fitted on each training subset before transforming its corresponding test subset.

| Classifier | Mean accuracy | Standard deviation |
|---|---:|---:|
| Multivariate KDE Bayes | 60.39% | 0.91 pp |
| Univariate KDE Naive Bayes | 50.22% | 0.56 pp |
| Gaussian Naive Bayes | 44.40% | 1.28 pp |

The multivariate KDE approach achieved the highest mean accuracy among the compared methods.

The majority-class baseline is approximately 43.65%.

### Hyperparameter Sensitivity

| Method | Best observed parameter | Mean accuracy |
|---|---|---:|
| Multivariate KDE | Bandwidth = 0.6 | 60.50% |
| Univariate KDE | Bandwidth = 1.2 | 50.50% |
| Gaussian Naive Bayes | Regularization = 0.01 | 44.50% |

These results represent the best observed configurations within the tested parameter ranges rather than independently validated optimal configurations.

## 3. K-means Clustering

The K-means algorithm is implemented from scratch using NumPy.

The implementation includes:

- Random centroid initialization
- K-means++ initialization
- Vectorized Euclidean distance computation
- Iterative cluster assignment
- Centroid recomputation
- Convergence criteria
- Empty-cluster reinitialization
- Reproducible random seeds

### Total Cluster Entropy

Clustering performance is evaluated using Total Cluster Entropy (TCE), which measures the weighted class-label impurity of the resulting clusters.

Lower TCE indicates greater cluster purity relative to the available ground-truth labels.

Ground-truth labels are used for external evaluation rather than cluster assignment.

### Breast Cancer Wisconsin Clustering

| Metric | Result |
|---|---:|
| Dataset samples | 569 |
| Number of clusters | 2 |
| Cluster sizes | 380 and 189 |
| Baseline label entropy | 0.952635 bits |
| Total Cluster Entropy | 0.434141 bits |

### Centroid Update Strategy Comparison

Mean, median and mode-based centroid updates were evaluated across 20 experimental runs using K-means++ initialization.

| Centroid method | Mean TCE | Standard deviation |
|---|---:|---:|
| Mean | 0.436513 | 0.010834 |
| Median | 0.387146 | 0.003124 |
| Mode | 0.523786 | 0.193460 |

The median-based centroid method achieved the lowest mean cluster entropy and the smallest variation across the evaluated runs.

Relative impurity reduction compared with baseline label entropy: **59.36%**.

![Centroid method comparison](results/assignment3/centroid_comparison.png)

The median and mode implementations are experimental K-means variants that retain Euclidean-distance assignments. The mode-based approach additionally uses discretized features.

### Initialization Strategy Comparison

| Initialization | Mean TCE | Standard deviation |
|---|---:|---:|
| Random | 0.442972 | 0.011878 |
| K-means++ | 0.436513 | 0.010834 |

K-means++ produced slightly lower mean cluster entropy and variability across the 20 evaluated runs.

## Datasets

| Dataset | Source | Application |
|---|---|---|
| Iris | scikit-learn | Information theory and feature analysis |
| Wine Quality | UCI Machine Learning Repository | Bayesian classification |
| Breast Cancer Wisconsin Diagnostic | UCI Machine Learning Repository | Classification and clustering |

Dataset references:

- [Iris Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- [Wine Quality Dataset — UCI](https://archive.ics.uci.edu/dataset/186/wine+quality)
- [Breast Cancer Wisconsin Diagnostic — UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

Datasets are loaded programmatically and are not redistributed in this repository.

## Repository Structure

| Directory or file | Description |
|---|---|
| 01_information_theory/ | Information theory functions and Iris analysis |
| 02_bayesian_classification/ | Bayesian classifiers and performance experiments |
| 03_clustering/ | K-means implementations and clustering experiments |
| results/assignment1/ | Information theory results and visualizations |
| results/assignment2/ | Classification results |
| results/assignment3/ | Clustering results and visualizations |
| requirements.txt | Main Python dependencies |
| requirements-lock.txt | Recorded dependency versions |

## Installation

Clone the repository:

```bash
git clone https://github.com/Tegaizu/information-theory-data-science-python.git
cd information-theory-data-science-python
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, reproduce the recorded dependency environment:

```bash
python -m pip install -r requirements-lock.txt
```

## Running the Experiments

Execute the following commands from the repository root.

### Information Theory

```bash
python 01_information_theory/information_theory_metrics.py
python 01_information_theory/mutual_information.py
python 01_information_theory/iris_entropy_analysis.py
```

### Bayesian Classification

```bash
python 02_bayesian_classification/bayes_classifier.py
python 02_bayesian_classification/gaussian_naive_bayes.py
python 02_bayesian_classification/naive_bayes_kde.py
python 02_bayesian_classification/average_accuracy.py
python 02_bayesian_classification/hyperparameter_comparison.py
```

### Clustering

```bash
python 03_clustering/kmeans.py
python 03_clustering/cluster_entropy.py
python 03_clustering/centroid_comparison.py
python 03_clustering/initialization_comparison.py
python 03_clustering/centroid_visualization.py
```

An internet connection is required for experiments retrieving datasets from the UCI Machine Learning Repository.

## Experimental Limitations

- Iris entropy and mutual information depend on the selected discretization method.
- Wine Quality classification is affected by significant class imbalance.
- Accuracy alone does not fully characterize minority-class performance.
- Hyperparameter comparisons do not constitute independent final test evaluations.
- The mode-based clustering variant uses discretized data, affecting direct comparability.
- Entropy-based clustering evaluation requires ground-truth class labels.
- Statistical significance of differences between clustering methods has not been established.
- The breast cancer experiments are educational machine learning studies and are not intended for clinical use.

## Future Improvements

- Automated unit testing of mathematical functions
- Reusable classifier and clustering modules
- Nested cross-validation for hyperparameter selection
- Balanced accuracy, macro F1-score and per-class evaluation
- Comparison against scikit-learn baseline implementations
- Improved numerical stability and input validation
- Additional datasets and benchmarking experiments
- Automated result export and visualization

## Author

**Izu Oghenetega**

Mechatronics Engineering MSc Candidate

University of Rome Tor Vergata, Italy

[GitHub Portfolio](https://github.com/Tegaizu)