# Introduction to Machine Learning with Python

A complete, from-scratch code reproduction, theoretical study guide, and chapter-by-chapter summary of ***Introduction to Machine Learning with Python: A Guide for Data Scientists*** by **Andreas C. Müller** and **Sarah Guido** (O'Reilly Media).

Every chapter is implemented as a self-contained Jupyter Notebook (`.ipynb`) combining structured theoretical explanations, mathematical intuition, clean Python reproductions compatible with modern `scikit-learn` (`1.10+`), and verified outputs and visualizations.

---

## Repository Contents

| Chapter | Notebook | Primary Topics & Models | Core Datasets Used |
| :---: | :--- | :--- | :--- |
| **1** | [`01_introduction.ipynb`](01_introduction.ipynb) | ML paradigms, Python scientific stack (`NumPy`, `SciPy`, `matplotlib`, `pandas`, `mglearn`), train/test split, EDA pair plots, $k$-Nearest Neighbors | Iris (`load_iris`) |
| **2** | [`02_supervised_learning.ipynb`](02_supervised_learning.ipynb) | Bias–variance trade-off, $k$-NN, Linear Models (`OLS`, `Ridge`, `Lasso`, `LogisticRegression`, `LinearSVC`), Naive Bayes, Decision Trees, Random Forests, Gradient Boosting, Kernel SVMs, MLPs, Uncertainty Estimates | `forge`, `wave`, Breast Cancer, Extended Boston Housing, `ram_price.csv`, `make_moons`, `make_circles`, Iris |
| **3** | [`03_unsupervised_learning_and_preprocessing.ipynb`](03_unsupervised_learning_and_preprocessing.ipynb) | Feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Normalizer`), PCA & Eigenfaces, NMF & signal separation, t-SNE, $k$-Means, Agglomerative Clustering & dendrograms, DBSCAN, ARI/NMI/Silhouette | Breast Cancer, Olivetti Faces, Mixed Signals, Handwritten Digits (`load_digits`), `make_blobs`, `make_moons` |
| **4** | [`04_representing_data_and_engineering_features.ipynb`](04_representing_data_and_engineering_features.ipynb) | One-Hot Encoding & `ColumnTransformer`, binning (`KBinsDiscretizer`), interaction & polynomial features, log transforms on skewed counts, automatic feature selection (`SelectPercentile`, `SelectFromModel`, `RFE`), domain feature engineering | U.S. Census Adult Income (`adult.data`), `wave`, Boston Housing, Synthetic Poisson counts, Breast Cancer + Noise, Citi Bike (`citibike.csv`) |
| **5** | [`05_model_evaluation_and_improvement.ipynb`](05_model_evaluation_and_improvement.ipynb) | $k$-fold & Stratified CV, LOO, ShuffleSplit, `GroupKFold`, 3-way splits, `GridSearchCV`, nested CV, imbalanced metrics (Confusion Matrix, Precision/Recall/$F_1$, PR & ROC curves, AUC), multiclass averaging, regression metrics | Iris, Handwritten Digits (`digit == 9` imbalanced & 10-class), Imbalanced Blobs, Boston Housing |
| **6** | [`06_algorithm_chains_and_pipelines.ipynb`](06_algorithm_chains_and_pipelines.ipynb) | Data leakage proof on pure noise, `Pipeline` & `make_pipeline`, `step__param` grid search, inspecting fitted step attributes, joint preprocessing + model tuning, multi-estimator model selection | Synthetic Noise, Breast Cancer, Boston Housing |
| **7** | [`07_working_with_text_data.ipynb`](07_working_with_text_data.ipynb) | String data types, Bag-of-Words (`CountVectorizer`), `min_df`, stopwords, TF–IDF (`TfidfVectorizer`), sentiment coefficient inspection, $n$-grams, stemming (`PorterStemmer`) vs. lemmatization (`WordNetLemmatizer`), LDA topic modeling | Toy Shakespeare lines, NLTK Movie Reviews (2,000 labeled reviews) |
| **8** | [`08_wrapping_up.ipynb`](08_wrapping_up.ipynb) | Problem framing, Human-in-the-Loop confidence routing, prototype-to-production engineering, live A/B testing, custom `scikit-learn` estimators (`BaseEstimator`, `TransformerMixin`, `ClassifierMixin`), out-of-core learning (`partial_fit`), further roadmap | Breast Cancer, Simulated A/B Experiment, Synthetic Streaming Classification |

---

## Chapter-by-Chapter Summary

### Chapter 1: Introduction
Introduces why machine learning replaces brittle rule-based systems by learning statistical patterns directly from data, contrasting **supervised learning** (labeled input–output pairs) with **unsupervised learning** (unlabeled structure discovery). After demonstrating the core Python scientific stack (`NumPy` arrays, `SciPy` sparse CSR/COO matrices, `matplotlib`, `pandas`, and `mglearn`), the chapter walks step-by-step through a complete first `scikit-learn` classification pipeline on the **Iris dataset**: inspecting data, splitting into training and held-out test sets (`train_test_split`), visualizing feature separability with a scatter matrix, fitting a $k$-Nearest Neighbors model, predicting unseen samples, and evaluating test accuracy.

### Chapter 2: Supervised Learning
Provides an in-depth tour of every major classical supervised algorithm for classification and regression, grounded in the **generalization, overfitting, and underfitting** trade-off. Each model family is analyzed theoretically and empirically — covering **$k$-Nearest Neighbors**, **Linear Models** (Ordinary Least Squares, $L_2$-regularized `Ridge`, sparse $L_1$-regularized `Lasso`, `LogisticRegression`, `LinearSVC`, and One-vs-Rest multiclass boundaries), **Naive Bayes**, **Decision Trees** (pre-pruning, feature importances, and inability to extrapolate on historical RAM prices), **Tree Ensembles** (**Random Forests** and **Gradient Boosted Decision Trees**), **Kernelized SVMs** (nonlinear lifting, RBF kernel `C`/`gamma` grids, and scaling sensitivity), and **Neural Networks (MLPs)**. The chapter concludes by examining classifier confidence via `decision_function` and `predict_proba` in binary and multiclass settings.

### Chapter 3: Unsupervised Learning and Preprocessing
Explores algorithms that learn from unlabeled data $X$ alone, split into **unsupervised transformations** and **clustering**. It starts with feature scaling (`StandardScaler`, `RobustScaler`, `MinMaxScaler`, `Normalizer`), highlighting why scalers must be fit strictly on training data and proving how scaling dramatically improves RBF-SVM accuracy. Next, it covers dimensionality reduction and feature extraction — **Principal Component Analysis (PCA)** (2D cancer projection and whitened Eigenfaces with image reconstruction), **Non-Negative Matrix Factorization (NMF)** (additive facial parts and blind source separation of mixed signals), and **t-SNE** (nonlinear 2D manifold visualization of handwritten digits). Finally, it compares **$k$-Means** (and its geometric failure modes + vector quantization), **Agglomerative Clustering** (with Ward dendrograms), and **DBSCAN** (density clustering on non-convex shapes), alongside permutation-invariant evaluation metrics (**ARI**, **NMI**) and the pitfalls of **Silhouette scores** on non-spherical clusters.

### Chapter 4: Representing Data and Engineering Features
Demonstrates that effective data representation often outweighs algorithm choice. It begins with **categorical variables** via One-Hot Encoding (`pd.get_dummies`, `OneHotEncoder`, and `ColumnTransformer`) on the U.S. Census Adult Income dataset, including the trap of integer-encoded categories. It then explores continuous feature transformations — **binning/discretization** (`KBinsDiscretizer`), **bin interactions and polynomial expansions** (`PolynomialFeatures`), and **univariate logarithmic transformations** for skewed count data — contrasting how strongly linear models benefit compared to tree-based ensembles. The chapter covers **automatic feature selection** (univariate ANOVA `SelectPercentile`, model-based `SelectFromModel`, and iterative `RFE` on noisy clinical data) and culminates in the **Citi Bike time-series case study**, showing how expert temporal features (`hour`, `day of week`, and day×hour interactions) transform a failing model ($R^2 < 0$) into an accurate, interpretable forecaster ($R^2 \approx 0.85$).

### Chapter 5: Model Evaluation and Improvement
Moves beyond simple train/test splits and raw accuracy to rigorous evaluation and hyperparameter tuning. It introduces **$k$-fold and Stratified $k$-fold cross-validation**, demonstrating how unshuffled folds break on ordered labels, plus `LeaveOneOut`, `ShuffleSplit`, and leakage-preventing `GroupKFold`. Next, it addresses hyperparameter overfitting via **Training / Validation / Test** three-way splits, **`GridSearchCV`** with 2D validation heatmaps, conditional parameter grids, and **Nested Cross-Validation**. The second half focuses deeply on **imbalanced classification metrics** (using a 10% positive `digit == 9` task): exposing why raw accuracy is misleading via `DummyClassifier`, dissecting **Confusion Matrices**, **Precision**, **Recall**, **$F_1$-score**, decision threshold shifting, **Precision–Recall curves (Average Precision)**, **ROC curves (AUC)**, multiclass averaging (`micro`/`macro`/`weighted`), regression error metrics, and passing custom `scoring=` criteria directly into `GridSearchCV`.

### Chapter 6: Algorithm Chains and Pipelines
Solves one of the subtlest pitfalls in applied machine learning: **data leakage during cross-validation**. Using a striking synthetic experiment on 10,000 pure random noise features, it proves how running preprocessing outside cross-validation fabricates an illusory $R^2 \approx 0.90$ whereas encapsulating preprocessing inside a **`Pipeline`** exposes the true zero-signal score. The notebook demonstrates building pipelines with `Pipeline` and `make_pipeline`, tuning nested parameters via the `<step>__<param>` convention inside `GridSearchCV`, inspecting fitted intermediate steps and learned model coefficients, jointly optimizing preprocessing hyperparameters (`PolynomialFeatures` degree) with model regularization (`Ridge` alpha), and even grid-searching across completely different preprocessing choices and model families (`StandardScaler + SVC` vs. `None + RandomForestClassifier`) in a single unified search.

### Chapter 7: Working with Text Data
Introduces practical Natural Language Processing (NLP) using a full-length movie review **sentiment analysis** workflow. After categorizing string data types, it implements **Bag-of-Words** vectorization (`CountVectorizer`), demonstrating sparse document-term matrices, rare-word pruning (`min_df`), **stopword** filtering, and **TF–IDF** rescaling (`TfidfVectorizer`) cleanly embedded inside cross-validated pipelines. It inspects the largest positive and negative `LogisticRegression` weights to verify learned sentiment cues, extends unigrams to **$n$-grams** (`ngram_range=(1, 2)` and `(1, 3)`) to capture phrases and negation, compares **stemming (`PorterStemmer`)** against **lemmatization (`WordNetLemmatizer`)**, and concludes with unsupervised **topic modeling via Latent Dirichlet Allocation (LDA)** to uncover latent themes across the review corpus.

### Chapter 8: Wrapping Up
Synthesizes machine learning as a holistic software and decision-making discipline. It reviews problem formulation, business impact evaluation, error-analysis loops, and **Humans in the Loop** (demonstrated via confidence-threshold routing on clinical predictions). It discusses transitioning **from prototype to production**, controlling ML technical debt, and bridging offline evaluation with **live online A/B testing** (illustrated with a statistical hypothesis test). Hands-on sections implement `scikit-learn`-compliant **custom estimators** (`BaseEstimator`, `TransformerMixin`, `ClassifierMixin`) seamlessly integrated into `Pipeline` and `GridSearchCV`, as well as **out-of-core mini-batch streaming** via `SGDClassifier.partial_fit()`. The notebook closes with a structured roadmap for advanced theory, statistical modeling, ranking/recommenders, probabilistic programming, deep learning, and open ML competitions.

---

## Project Structure

```text
IntroductionMachineLearningwithpython/
├── 01_introduction.ipynb
├── 02_supervised_learning.ipynb
├── 03_unsupervised_learning_and_preprocessing.ipynb
├── 04_representing_data_and_engineering_features.ipynb
├── 05_model_evaluation_and_improvement.ipynb
├── 06_algorithm_chains_and_pipelines.ipynb
├── 07_working_with_text_data.ipynb
├── 08_wrapping_up.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Reproducing Locally

### 1. Create a Virtual Environment & Install Dependencies
Tested on **Python 3.12** with `scikit-learn 1.10.0`, `NumPy 2.5`, `pandas 3.1`, `matplotlib 3.11`, `seaborn 0.13`, `mglearn 0.2`, and `NLTK 3.10`:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download Required NLTK Corpora (for Chapter 7)
```bash
python -c "import nltk; [nltk.download(p) for p in ('movie_reviews', 'stopwords', 'wordnet')]"
```

### 3. Run & Verify Any Notebook via Jupyter
```bash
jupyter nbconvert --to notebook --execute --inplace 01_introduction.ipynb
```

### Modern `scikit-learn 1.10+` Notes
- **`LogisticRegression` regularization:** Modern `scikit-learn` replaces `penalty` and deprecates `C` in favor of `alpha = 1 / C` and `l1_ratio` (`0.0` for $L_2$, `1.0` for $L_1$). Notebooks explicitly explain both the textbook's $C$ notation and the updated `alpha`/`l1_ratio` API so every cell runs cleanly without deprecation issues.
- **Decision Tree visualization:** Uses native `sklearn.tree.plot_tree()` so Chapter 2 executes cleanly across Windows, macOS, and Linux without requiring external Graphviz OS binaries.
- **Heatmaps:** Uses `seaborn.heatmap()` for crisp annotated confusion matrices and CV grid-search heatmaps compatible with `matplotlib 3.11+`.

---

## Reference

- Müller, A. C., & Guido, S. (2016). *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O'Reilly Media.
