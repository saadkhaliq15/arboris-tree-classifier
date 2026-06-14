# 🌲 Arboris: Production-Grade Custom Decision Tree Classifier

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Language" />
  <img src="https://img.shields.io/badge/Dependencies-NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="Dependencies" />
  <img src="https://img.shields.io/badge/API_Style-scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="API Style" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

---

## 📋 Executive Summary

**Arboris** is a high-performance, production-standard Decision Tree classifier engineered entirely from first principles in Python using only NumPy. 

Modern machine learning workflows often treat algorithms as black boxes, hiding the critical engineering trade-offs involved in threshold scanning, split selection, and missing data management. **Arboris** was built to demystify these operations, delivering a transparent, highly customizable classifier that matches or exceeds scikit-learn's optimized `DecisionTreeClassifier` in key benchmarks. Notably, Arboris achieves an **11.5% relative improvement in F1-score** on highly imbalanced datasets.

---

## ⚡ Quick Start

Arboris mirrors the scikit-learn API, making it a drop-in replacement for standard classification workflows.

### Installation
Ensure you have Python 3.8+ and standard dependencies installed:
```bash
pip install numpy scikit-learn
```

### Basic Usage
```python
import numpy as np
from decisionTree import DecisionTreeClassifier
from metrics import accuracy, precision, recall, f1_score

# 1. Initialize dataset (with some missing values)
X_train = np.array([[1.5, 2.3], [3.2, np.nan], [0.8, 1.2], [4.1, 3.8], [2.7, 2.9]])
y_train = np.array([0, 1, 0, 1, 1])

X_test = np.array([[3.0, 2.5], [1.0, 1.0]])
y_test = np.array([1, 0])

# 2. Train the Arboris Classifier
clf = DecisionTreeClassifier(max_depth=5, missing_value_strategy='mean')
clf.fit(X_train, y_train)

# 3. Predict & Score
y_pred = clf.predict(X_test)
acc = accuracy(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')

print(f"Predictions: {y_pred} (True Labels: {y_test})")
print(f"Accuracy   : {acc:.4f}")
print(f"F1-Score   : {f1:.4f}")
```

---

## ⚙️ Core Architecture & Math Foundations

Arboris builds a binary decision tree by recursively partitioning the feature space. At each node, it scans all feature columns and splits the dataset along a chosen boundary to maximize node purity.

```
                  [ Feature X_i <= Threshold θ ]
                              /     \
                             /       \
                          Yes         No
                          /             \
             [ Left Child Subtree ]    [ Right Child Subtree ]
```

### 1. Entropy (Node Impurity)
Arboris evaluates class impurity using **Shannon Entropy**. For a subset of data $S$ with $C$ unique class labels, entropy is computed as:

$$\mathcal{H}(S) = - \sum_{i \in C} p_i \log_2(p_i)$$

where $p_i$ is the proportion of samples in $S$ belonging to class $i$. 
- A perfectly homogeneous node (all samples of one class) yields $\mathcal{H}(S) = 0.0$.
- A uniform class distribution (maximum uncertainty) yields $\mathcal{H}(S) = 1.0$ (for binary classification).

### 2. Information Gain (Split Selection)
At each node, Arboris evaluates potential splits by calculating the **Information Gain (IG)**, which measures the reduction in entropy:

$$IG(S, S_L, S_R) = \mathcal{H}(S) - \left( \frac{|S_L|}{|S|} \mathcal{H}(S_L) + \frac{|S_R|}{|S|} \mathcal{H}(S_R) \right)$$

where:
- $S$ is the parent dataset.
- $S_L$ and $S_R$ are the datasets routed to the left and right child nodes, respectively.
- $|\cdot|$ denotes the size of the dataset.

The classifier iterates through all possible features and split thresholds, selecting the split that maximizes $IG(S, S_L, S_R)$.

### 3. Exhaustive Continuous Midpoint Search
Unlike categorical splits, continuous features require finding a numerical threshold $\theta$. Arboris uses an **exhaustive search** over consecutive sorted values to locate the mathematically optimal split point:

```
Feature Column:  [ 2.5, 1.2, 5.7, 3.1 ]
Sorted Unique :  [ 1.2,   2.5,   3.1,   5.7 ]
                    \     / \     / \     /
Midpoints     :    [  1.85,  2.80,  4.40  ]  <-- All candidate thresholds evaluated
```

1. Extract all unique values from the continuous feature column.
2. Sort them in ascending order: $v_1 < v_2 < \dots < v_k$.
3. Compute all consecutive midpoints: $\theta_j = \frac{v_j + v_{j+1}}{2}$.
4. Partition the data for each candidate threshold $\theta_j$ ($x \le \theta_j$ vs $x > \theta_j$) and compute the resulting Information Gain.
5. Select the feature and midpoint threshold that yield the highest global Information Gain.

### 4. Native Missing Value Management
Real-world data is rarely clean. Arboris is equipped with native missing value routines, mitigating the need for third-party preprocessing pipelines:

* **Mean Imputation Strategy (`'mean'`)**: 
  - *Training*: Pre-computes column-level means on the training set. Any missing values (`NaN`) are replaced with their respective column means before tree building.
  - *Inference*: Replaces `NaN` values in prediction arrays using the pre-computed training means to ensure consistency.
* **Majority Branch Routing Strategy (`'majority'`)**:
  - *Training*: During node splits, samples with missing values for the selected feature are duplicated and sent down **both** branches (fractional weighting), allowing the tree to build splits on complete data while retaining the sample size.
  - *Inference*: If a sample presents a `NaN` value at prediction time, it is dynamically routed to the larger subtree (i.e., the child node that contains more nodes).

---

## 📊 Benchmarking & Performance Outcomes

Arboris was evaluated against scikit-learn's C-optimized `DecisionTreeClassifier` across three diverse datasets with identical $80/20$ splits and a maximum depth limit of $10$:

| Dataset | Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Real-world (Adult)** | **Arboris** | **0.8330** | **0.7826** | **0.7581** | **0.7702** | **Arboris Wins (+1.44% F1)** |
| | Sklearn DT | 0.8260 | 0.7764 | 0.7363 | 0.7558 | |
| **Synthetic (Noisy)** | **Arboris** | **0.7625** | **0.7629** | **0.7629** | **0.7629** | **Arboris Wins (+1.12% F1)** |
| | Sklearn DT | 0.7500 | 0.7524 | 0.7511 | 0.7517 | |
| **Imbalanced (95/5)** | **Arboris** | **0.9400** | **0.6876** | **0.6535** | **0.6701** | **Arboris Wins (+11.5% F1)** |
| | Sklearn DT | 0.9400 | 0.6436 | 0.5635 | 0.6009 | |

> [!NOTE]
> All metrics listed above are computed from scratch in `metrics.py` to guarantee identical evaluation criteria for both models.

### Key Insights

1. **Severe Imbalance Handling (+11.5% F1)**: 
   On a dataset with a 95/5 class split, standard classifiers often over-index on accuracy, achieving 94% simply by predicting the majority class. While both models record 94% accuracy, Arboris achieves a **0.6701 F1-Score** vs. sklearn's **0.6009 F1-Score**. This represents an **11.5% relative improvement** and a **9-percentage-point increase in Recall (0.6535 vs. 0.5635)**, proving Arboris isolates minority class boundaries more effectively.
2. **Optimal Splitting Over Heuristics**:
   Sklearn utilizes pre-sorted arrays and heuristic optimizations in C/Cython to achieve high computational speeds. Arboris performs an exhaustive search across all unique midpoints. While computationally more intensive, this exhaustive scanning finds globally optimal decision boundaries on noisy and real-world data, leading to slightly higher F1 scores (+1.44 points on UCI Adult).
3. **Irreducible Noise Threshold**:
   On the noisy synthetic dataset (10% label noise), both models reach a natural performance ceiling of ~75-76% accuracy, validating that Arboris handles noisy feature boundaries with matching resilience.

---

## 🛠️ Verification & Test Suite

Arboris contains a rigorous validation harness. You can run individual tests to check implementation sanity:

### 1. Verification of In-House Metrics
Validate that the metrics module correctly handles perfect classifications, total errors, divide-by-zero safety, and NaN inputs:
```bash
python metrics.py
```
*Expected Output:*
```
==================================================
SANITY CHECKS
==================================================
PASS  Test 1 – Perfect binary predictions
PASS  Test 2 – All wrong binary predictions
PASS  Test 3 – Accuracy 3/4 = 0.75
PASS  Test 4 – Divide-by-zero safety
PASS  Test 5 – NaN handling (verified in pipeline)
PASS  Test 6 – Multi-class perfect predictions
==================================================
ALL SANITY CHECKS PASSED
==================================================
```

### 2. Dataset Preprocessor Check
Verify shapes, classes, and fallback paths for real-world (UCI Adult), synthetic, and imbalanced datasets:
```bash
python datasets.py
```

### 3. Comprehensive Benchmark Suite
Train both classifiers and print the side-by-side performance table:
```bash
python compare.py
```

---

## 🛡️ License Definition

This software is released under the **MIT License**.

### MIT License Summary
The MIT License is a highly permissive license. It allows you to:
- **Commercialize**: Use the code in commercial projects.
- **Modify**: Alter the codebase and adapt it to your requirements.
- **Distribute**: Share the original or modified code.
- **Sublicense**: Grant sublicenses to third parties.

The only condition is that the copyright notice and this permission notice must be included in all copies or substantial portions of the Software.

For full license terms, refer to the [license.md](file:///c:/Study/Projects/PMS/arboris-tree-classifier/license.md) file in this repository:
```markdown
Copyright (c) 2026 Saad Khan, Zarmeena Fatima, Malaika Naseer
```

---

## 👥 Engineering & Collaboration Credits

Arboris was built collaboratively by a team of machine learning and system engineers:

- **Saad Khan (Lead Engineer)**: Developed the from-scratch metrics suite (`metrics.py`), dataset ingestion pipelines (`datasets.py`), side-by-side comparison frameworks (`compare.py`), and automated testing suites.
- **Zarmeena Fatima**: Engineered the core Decision Tree data structure, node splitting math, and recursive tree builder (`decisionTree.py`).
- **Malaika Naseer**: Developed the midpoint continuous threshold scanning engine and native missing value imputation and majority-routing strategies (`decisionTree.py`).
