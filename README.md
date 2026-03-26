**Educational ML&DL Library**

---
A compact NumPy-first machine learning library built to understand what usually stays hidden behind "fit()".

This is an educational ML library where classical machine learning algorithms are implemented manually using only NumPy.

The goal is clear:

To not just use machine learning, but to understand its mechanics deeply enough to rebuild it from scratch.

---

**Why this exists**

In production, we trust mature libraries. But as an ML engineer sooner or later you should be able to answer:

- What exactly happens inside PCA, Clustering, Classification and Regression?
- Why does DBSCAN behave differently from KMeans?
- What makes silhouette score meaningful?

This repository is my answer:
I implemented core ML algorithms manually to make every matrix multiplication, every optimization step and every design decision explicit.

---

**Implemented modules**

_Clustering_

1. KMeans
2. DBSCAN
3. Agglomerative Clusering

_**Decomposition**_

1. PCA (via SVD)

**_Linear Models_**

1. Linear Regression
2. Logistic Regression
3. Softmax

**_Neighbors_**

1. kNN
2. VectorSearch

---
**Metrics**

_**Regression**_

1. MSE
2. RMSE
3. MAE
4. R2
5. Adjusted R2

_**Classification**_
1. Accuracy
2. Precision
3. Recall
4. F1 Score

**_Clustering_**

1. Silhouette Score
2. Davies-Bouldin Index
3. Calinski-Harabasz Index

---

**Preprocessing**

1. StandardScaler

---

**Core Utilities**

1. base estimator abstractions
2. reusable mixins
3. utility functions

---

**What this project demonstrates**

This repository is less about raw performance and more about engineering depth.

It demonstrates understanding of ML internals, numerical implementation with NumPy, API design skills, modular code organization and
metric implementation from first principles

In short:

_I don't only call machine learning libraries — I can build them._

---

**Insights v2**

**_ML Part_**

Actively expanding to:
1. pipeline-ready estimator architecture
2. cross-validation utilities
3. additional decomposition methods
4. tree-based algorithms

**_DL Part_**

Still intentionally quiet.

_"The price of understanding deep learning is building enough things badly before building them right."_ 
— **Simon J.D. Prince**