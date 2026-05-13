# Customer Purchase Behavior Analysis

**Data Mining Homework 7: Unsupervised Learning, Bagging & Boosting**  
**Roll Number:** i232548

## 📌 Project Overview
This project explores and implements core Unsupervised Learning techniques alongside advanced Ensemble Methods (Bagging and Boosting). The objective is to analyze and predict customer purchase behavior at a campus store using a dataset of 300 transactions. 

The project applies dimensionality reduction and clustering to discover hidden structures in unlabelled data, evaluates clustering quality using multiple internal/external metrics, and compares single classifiers against powerful ensemble techniques.

## 🚀 Features & Techniques Implemented

### 1. Data Preprocessing
- **Multi-hot Encoding:** Processed sequential transaction items (e.g., `Notebook>Pen>Eraser`) into binary feature vectors.
- **Ordinal Encoding:** Converted categorical `TimeOfDay` into numerical hierarchies.
- **Scaling:** Applied `StandardScaler` to normalize the high-dimensional feature matrix.

### 2. Dimensionality Reduction
- **PCA (Principal Component Analysis):** Projected features down to principal components, determined the $85\%$ variance threshold, and mapped the top influential features.
![PCA Scree Plot](images/scree_plot_pca.png)
![PCA 2D Projection](images/pca_2d_projection.png)

- **t-SNE:** Leveraged non-linear manifold learning to visualize highly-dimensional category clusters in 2D space.
![t-SNE 2D Projection](images/tsne_2d_projection.png)

### 3. Clustering
- **K-Means Clustering:** Utilized Elbow Curve and Silhouette Score heuristics to find the optimal number of clusters ($k=6$).
![K-Means Elbow & Silhouette Curve](images/kmeans_elbow_silhouette.png)
![K-Means Clusters](images/kmeans_clusters_pca.png)

- **Hierarchical Agglomerative Clustering:** Implemented Ward's linkage and visualized the cluster hierarchy via dendrograms. 
![Hierarchical Dendrogram](images/hierarchical_dendrogram.png)

- **DBSCAN:** Performed hyperparameter tuning across `eps` and `min_samples` grids to detect arbitrary-shaped densities.

### 4. Ensemble Classification Methods
Trained, tuned (via `GridSearchCV`), and evaluated robust classifiers to predict the transaction `Category`:
- **Bagging:** Random Forest (with feature importance mapping).
![Random Forest Feature Importances](images/rf_feature_importances.png)
![Random Forest Confusion Matrix](images/rf_confusion_matrix.png)

- **Boosting:** AdaBoost, Gradient Boosting (with validation loss curves), and XGBoost.
![Gradient Boosting Error Curve](images/gb_train_val_error.png)

## 📊 Key Results
- **Clustering:** Ward's Hierarchical Clustering achieved the highest cluster purity (~56%), proving that distance-based partitions are highly effective for this sparse, multi-hot encoded feature space. DBSCAN struggled to identify continuous dense regions, identifying the data largely as noise.
- **Classification:** Ensemble methods vastly outperformed single classifiers (like Decision Trees or SVMs). **Gradient Boosting** was the top performer, achieving a **Macro F1 Score of ~0.84** and an overall accuracy of **~83%**.

### Model Performance Comparison
![Macro F1 Comparison](images/macro_f1_comparison.png)

### Bias-Variance Tradeoff Visualization
Learning curves confirm that Random Forest drastically reduces the high variance inherent in individual Decision Trees, while Gradient Boosting systematically corrects bias for high generalization.
![Bias Variance Learning Curves](images/bias_variance_learning_curves.png)

## 💻 Setup & Installation

To run this notebook locally, it is recommended to use a virtual environment. 

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <repository-directory>
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy jupyter nbformat
   ```

4. **Run the Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
   Open `i232548_HW7.ipynb` and click **"Run All"** to execute the pipeline.

## 📝 License
This project was completed as an academic assignment for Data Mining.
