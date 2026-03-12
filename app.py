import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_blobs, make_moons, make_classification
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Algorithm Explorer",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size:2.5rem; font-weight:700; color:#1a237e; text-align:center; margin-bottom:0.3rem; }
    .sub-header  { font-size:1.05rem; color:#555; text-align:center; margin-bottom:1.5rem; }
    .algo-card   { background:linear-gradient(135deg,#e8eaf6,#c5cae9); border-radius:12px; padding:1rem; margin:0.5rem 0; border-left:5px solid #3f51b5; }
    .metric-box  { background:#f3f4f6; border-radius:10px; padding:0.8rem; text-align:center; border:1px solid #e5e7eb; }
    .step-box    { background:#fff8e1; border-radius:8px; padding:0.8rem 1rem; margin:0.3rem 0; border-left:4px solid #ffc107; }
    .stButton>button { background:linear-gradient(135deg,#3f51b5,#1a237e); color:white; border:none; border-radius:8px; padding:0.5rem 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12']
CMAP2  = ListedColormap(['#ffcccc', '#cce5ff'])
CMAP3  = ListedColormap(['#ffcccc', '#cce5ff', '#ccffcc'])

def plot_decision_boundary(model, X, y, ax, cmap=CMAP2, alpha=0.3):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=alpha, cmap=cmap)
    for i, color in enumerate(COLORS[:len(np.unique(y))]):
        mask = y == i
        ax.scatter(X[mask, 0], X[mask, 1], c=color, edgecolors='white', linewidths=0.5, s=60)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🔭 ML Algorithm Visual Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Interactively visualize and understand Machine Learning algorithms step-by-step</div>', unsafe_allow_html=True)

# ── Algorithm selector ────────────────────────────────────────────────────────
algo = st.selectbox("🤖 Choose an Algorithm to Explore", [
    "📈 Linear Regression",
    "🔵 K-Means Clustering",
    "🌳 Decision Tree Classifier",
    "🔴 Logistic Regression",
    "🔷 K-Nearest Neighbors (KNN)",
    "⚡ Support Vector Machine (SVM)"
])

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LINEAR REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
if algo == "📈 Linear Regression":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("### 📈 Linear Regression")
        st.markdown("""
        **What it does:** Finds the best-fit straight line through data points.

        **Best for:** Predicting continuous values (house prices, temperature, sales).

        **Formula:** `y = mx + b`
        - `m` = slope (how steep the line is)
        - `b` = intercept (where it crosses y-axis)
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        noise    = st.slider("📊 Data Noise Level", 0.5, 5.0, 2.0, 0.5)
        n_points = st.slider("📍 Number of Points", 20, 200, 80)
        true_slope = st.slider("📐 True Slope", 0.5, 3.0, 1.5, 0.1)

        st.markdown("### 🔢 How it works:")
        steps = ["1️⃣ Collect data points (X, y)", "2️⃣ Draw a random line", "3️⃣ Measure error for each point",
                 "4️⃣ Adjust line to minimize total error", "5️⃣ Repeat until best fit found (Gradient Descent)"]
        for s in steps:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        np.random.seed(42)
        X_raw = np.linspace(0, 10, n_points) + np.random.normal(0, 0.3, n_points)
        y_raw = true_slope * X_raw + 3 + np.random.normal(0, noise, n_points)
        X_2d  = X_raw.reshape(-1, 1)
        model = LinearRegression().fit(X_2d, y_raw)
        y_pred = model.predict(X_2d)
        r2 = r2_score(y_raw, y_pred)
        mse = mean_squared_error(y_raw, y_pred)

        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score",  f"{r2:.3f}")
        m2.metric("MSE",       f"{mse:.2f}")
        m3.metric("Slope",     f"{model.coef_[0]:.2f}")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        # Scatter + regression line
        axes[0].scatter(X_raw, y_raw, color='#3498db', alpha=0.7, s=50, edgecolors='white', lw=0.5, label='Data')
        axes[0].plot(X_raw, y_pred, color='#e74c3c', lw=2.5, label=f'Regression Line (slope={model.coef_[0]:.2f})')
        for xi, yi, ypi in zip(X_raw, y_raw, y_pred):
            axes[0].plot([xi, xi], [yi, ypi], color='gray', alpha=0.25, lw=0.8)
        axes[0].set_title('Linear Regression — Best Fit Line', fontweight='bold')
        axes[0].set_xlabel('X'); axes[0].set_ylabel('y')
        axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[0].spines['top'].set_visible(False); axes[0].spines['right'].set_visible(False)

        # Residuals
        residuals = y_raw - y_pred
        axes[1].scatter(y_pred, residuals, color='#9b59b6', alpha=0.7, s=50, edgecolors='white', lw=0.5)
        axes[1].axhline(0, color='#e74c3c', lw=2, linestyle='--')
        axes[1].set_title('Residuals Plot (errors should be random)', fontweight='bold')
        axes[1].set_xlabel('Predicted Values'); axes[1].set_ylabel('Residuals')
        axes[1].grid(alpha=0.3)
        axes[1].spines['top'].set_visible(False); axes[1].spines['right'].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 2. K-MEANS CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════
elif algo == "🔵 K-Means Clustering":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("### 🔵 K-Means Clustering")
        st.markdown("""
        **What it does:** Groups data into K clusters by minimizing distance to cluster centers.

        **Best for:** Customer segmentation, document grouping, image compression.

        **Key parameter:** K = number of clusters.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        k        = st.slider("🔢 Number of Clusters (K)", 2, 6, 3)
        n_pts    = st.slider("📍 Data Points", 100, 500, 200)
        std_val  = st.slider("📊 Cluster Spread", 0.3, 2.5, 1.0, 0.1)
        show_elbow = st.checkbox("📈 Show Elbow Curve", True)

        st.markdown("### 🔢 How it works:")
        for s in ["1️⃣ Choose K (number of clusters)", "2️⃣ Place K centroids randomly",
                  "3️⃣ Assign each point to nearest centroid", "4️⃣ Move centroid to cluster mean",
                  "5️⃣ Repeat steps 3–4 until centroids stop moving"]:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        X_blob, y_blob = make_blobs(n_samples=n_pts, centers=k, cluster_std=std_val, random_state=42)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_blob)
        inertia = km.inertia_

        m1, m2 = st.columns(2)
        m1.metric("Inertia (lower=better)", f"{inertia:.0f}")
        m2.metric("Clusters Found", k)

        ncols = 3 if show_elbow else 2
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))

        # Raw data
        axes[0].scatter(X_blob[:, 0], X_blob[:, 1], color='#95a5a6', alpha=0.6, s=40, edgecolors='white', lw=0.3)
        axes[0].set_title('Raw Data (no labels)', fontweight='bold')
        axes[0].set_xlabel('Feature 1'); axes[0].set_ylabel('Feature 2')
        axes[0].grid(alpha=0.3)

        # Clustered
        for i in range(k):
            mask = labels == i
            axes[1].scatter(X_blob[mask, 0], X_blob[mask, 1], c=COLORS[i], s=50,
                            edgecolors='white', lw=0.5, alpha=0.8, label=f'Cluster {i+1}')
        axes[1].scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
                        c='black', marker='X', s=200, zorder=5, label='Centroids')
        axes[1].set_title(f'K-Means Clustering (K={k})', fontweight='bold')
        axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

        if show_elbow:
            ks = range(1, 10)
            inertias = [KMeans(n_clusters=ki, random_state=42, n_init=10).fit(X_blob).inertia_ for ki in ks]
            axes[2].plot(ks, inertias, 'bo-', lw=2, markersize=8)
            axes[2].axvline(k, color='red', linestyle='--', alpha=0.7, label=f'Current K={k}')
            axes[2].set_title('Elbow Curve (find optimal K)', fontweight='bold')
            axes[2].set_xlabel('Number of Clusters (K)'); axes[2].set_ylabel('Inertia')
            axes[2].legend(); axes[2].grid(alpha=0.3)

        for ax in axes:
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 3. DECISION TREE
# ═══════════════════════════════════════════════════════════════════════════════
elif algo == "🌳 Decision Tree Classifier":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("### 🌳 Decision Tree Classifier")
        st.markdown("""
        **What it does:** Makes decisions by splitting data on feature thresholds — like a flowchart.

        **Best for:** Classification tasks, interpretable models, feature importance.

        **Key parameter:** Max depth controls complexity.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        max_depth  = st.slider("🌲 Max Tree Depth", 1, 8, 3)
        n_classes  = st.slider("🎯 Number of Classes", 2, 3, 2)
        dataset    = st.selectbox("📊 Dataset", ["Blobs (easy)", "Moons (complex)"])

        for s in ["1️⃣ Start with all data at root node", "2️⃣ Find feature+threshold that best splits data",
                  "3️⃣ Split data into two groups", "4️⃣ Repeat for each branch",
                  "5️⃣ Stop when max depth reached or pure leaf"]:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        if dataset == "Moons (complex)":
            X_c, y_c = make_moons(n_samples=300, noise=0.25, random_state=42)
        else:
            X_c, y_c = make_blobs(n_samples=300, centers=n_classes, random_state=42)
            y_c = (y_c % n_classes)

        X_tr, X_te, y_tr, y_te = train_test_split(X_c, y_c, test_size=0.3, random_state=42)
        dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        dt.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, dt.predict(X_te))

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy",   f"{acc:.1%}")
        m2.metric("Max Depth",  max_depth)
        m3.metric("Leaf Nodes", dt.get_n_leaves())

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        cmap_use = CMAP2 if n_classes == 2 else CMAP3
        plot_decision_boundary(dt, X_c, y_c, axes[0], cmap=cmap_use)
        axes[0].set_title(f'Decision Boundary (depth={max_depth})', fontweight='bold')
        axes[0].set_xlabel('Feature 1'); axes[0].set_ylabel('Feature 2')
        axes[0].grid(alpha=0.2)

        plot_tree(dt, ax=axes[1], filled=True, feature_names=['Feature 1', 'Feature 2'],
                  class_names=[str(i) for i in np.unique(y_c)],
                  rounded=True, proportion=False, fontsize=8)
        axes[1].set_title('Decision Tree Structure', fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 4. LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
elif algo == "🔴 Logistic Regression":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("""
        ### 🔴 Logistic Regression
        **What it does:** Predicts probability of class membership using the sigmoid function.

        **Best for:** Binary classification (spam/not spam, pass/fail, churn prediction).

        **Output:** Probability between 0 and 1.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        C_val = st.select_slider("🎚️ Regularization (C)", [0.01, 0.1, 1, 10, 100], value=1)

        for s in ["1️⃣ Model log-odds as a linear function", "2️⃣ Apply sigmoid to get probability",
                  "3️⃣ Use threshold (0.5) to classify", "4️⃣ Optimize with gradient descent",
                  "5️⃣ Evaluate with log-loss"]:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        X_lr, y_lr = make_classification(n_samples=300, n_features=2, n_redundant=0,
                                         n_clusters_per_class=1, random_state=42)
        X_tr, X_te, y_tr, y_te = train_test_split(X_lr, y_lr, test_size=0.3, random_state=42)
        lr = LogisticRegression(C=C_val, random_state=42)
        lr.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, lr.predict(X_te))

        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{acc:.1%}")
        m2.metric("C (regularization)", C_val)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        plot_decision_boundary(lr, X_lr, y_lr, axes[0])
        axes[0].set_title(f'Logistic Regression Decision Boundary (C={C_val})', fontweight='bold')
        axes[0].set_xlabel('Feature 1'); axes[0].set_ylabel('Feature 2'); axes[0].grid(alpha=0.2)

        # Sigmoid
        z = np.linspace(-8, 8, 300)
        sigmoid = 1 / (1 + np.exp(-z))
        axes[1].plot(z, sigmoid, color='#e74c3c', lw=2.5, label='Sigmoid(z)')
        axes[1].axhline(0.5, color='gray', lw=1.2, linestyle='--', label='Decision boundary (0.5)')
        axes[1].axhline(0,   color='black', lw=0.5)
        axes[1].axvline(0,   color='black', lw=0.5)
        axes[1].fill_between(z, sigmoid, 0.5, where=sigmoid > 0.5, alpha=0.15, color='#2ecc71', label='Predict class 1')
        axes[1].fill_between(z, sigmoid, 0.5, where=sigmoid < 0.5, alpha=0.15, color='#e74c3c', label='Predict class 0')
        axes[1].set_title('Sigmoid Function', fontweight='bold')
        axes[1].set_xlabel('z (linear combination)'); axes[1].set_ylabel('Probability')
        axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

        for ax in axes: ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 5. KNN
# ═══════════════════════════════════════════════════════════════════════════════
elif algo == "🔷 K-Nearest Neighbors (KNN)":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("""
        ### 🔷 K-Nearest Neighbors
        **What it does:** Classifies a point by majority vote of its K nearest neighbors.

        **Best for:** Small datasets, recommendation systems, anomaly detection.

        **Key idea:** "You are who your neighbors are."
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        k_val  = st.slider("🔢 K (neighbors)", 1, 20, 5)
        metric = st.selectbox("📏 Distance Metric", ["euclidean", "manhattan"])

        for s in ["1️⃣ Store all training data", "2️⃣ For a new point, compute distance to all training points",
                  "3️⃣ Pick K closest points", "4️⃣ Majority vote determines class",
                  "5️⃣ No training needed! (lazy learner)"]:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        X_knn, y_knn = make_blobs(n_samples=300, centers=3, cluster_std=1.2, random_state=42)
        y_knn = y_knn % 2
        X_tr, X_te, y_tr, y_te = train_test_split(X_knn, y_knn, test_size=0.3, random_state=42)
        knn = KNeighborsClassifier(n_neighbors=k_val, metric=metric)
        knn.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, knn.predict(X_te))

        m1, m2 = st.columns(2)
        m1.metric("Accuracy",    f"{acc:.1%}")
        m2.metric("K neighbors", k_val)

        ks   = range(1, 21)
        accs = [accuracy_score(y_te, KNeighborsClassifier(n_neighbors=ki).fit(X_tr, y_tr).predict(X_te)) for ki in ks]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        plot_decision_boundary(knn, X_knn, y_knn, axes[0])
        axes[0].set_title(f'KNN Decision Boundary (K={k_val})', fontweight='bold')
        axes[0].set_xlabel('Feature 1'); axes[0].set_ylabel('Feature 2'); axes[0].grid(alpha=0.2)

        axes[1].plot(list(ks), accs, 'go-', lw=2, markersize=8)
        axes[1].axvline(k_val, color='red', linestyle='--', alpha=0.7, label=f'Current K={k_val}')
        axes[1].set_title('Accuracy vs K', fontweight='bold')
        axes[1].set_xlabel('K (neighbors)'); axes[1].set_ylabel('Accuracy')
        axes[1].legend(); axes[1].grid(alpha=0.3)

        for ax in axes: ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 6. SVM
# ═══════════════════════════════════════════════════════════════════════════════
elif algo == "⚡ Support Vector Machine (SVM)":
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown('<div class="algo-card">', unsafe_allow_html=True)
        st.markdown("""
        ### ⚡ Support Vector Machine
        **What it does:** Finds the hyperplane that maximizes the margin between classes.

        **Best for:** High-dimensional data, text classification, image recognition.

        **Key idea:** Maximize the gap between classes.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        C_svm   = st.select_slider("🎚️ C (soft margin)", [0.1, 1, 10, 100], value=1)
        kernel  = st.selectbox("🔧 Kernel", ["linear", "rbf", "poly"])
        dataset = st.selectbox("📊 Dataset", ["Blobs (linear)", "Moons (non-linear)"])

        for s in ["1️⃣ Find support vectors (closest points to boundary)", "2️⃣ Maximize margin between classes",
                  "3️⃣ Use kernel trick for non-linear boundaries", "4️⃣ C controls trade-off: margin vs misclassification",
                  "5️⃣ Only support vectors define the boundary"]:
            st.markdown(f'<div class="step-box">{s}</div>', unsafe_allow_html=True)

    with col2:
        if dataset == "Moons (non-linear)":
            X_s, y_s = make_moons(n_samples=300, noise=0.2, random_state=42)
        else:
            X_s, y_s = make_classification(n_samples=300, n_features=2, n_redundant=0,
                                           n_clusters_per_class=1, random_state=42)
        scaler = StandardScaler()
        X_s_sc = scaler.fit_transform(X_s)
        X_tr, X_te, y_tr, y_te = train_test_split(X_s_sc, y_s, test_size=0.3, random_state=42)
        svm = SVC(C=C_svm, kernel=kernel, random_state=42)
        svm.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, svm.predict(X_te))

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy",          f"{acc:.1%}")
        m2.metric("Support Vectors",   svm.n_support_.sum())
        m3.metric("Kernel",            kernel)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        plot_decision_boundary(svm, X_s_sc, y_s, axes[0])
        # highlight support vectors
        sv = svm.support_vectors_
        axes[0].scatter(sv[:, 0], sv[:, 1], s=150, linewidths=1.5, facecolors='none',
                        edgecolors='black', zorder=5, label='Support Vectors')
        axes[0].set_title(f'SVM — {kernel} kernel (C={C_svm})', fontweight='bold')
        axes[0].set_xlabel('Feature 1'); axes[0].set_ylabel('Feature 2')
        axes[0].legend(fontsize=8); axes[0].grid(alpha=0.2)

        # C comparison
        Cs  = [0.01, 0.1, 1, 10, 100]
        acc_C = [accuracy_score(y_te, SVC(C=c, kernel=kernel).fit(X_tr, y_tr).predict(X_te)) for c in Cs]
        axes[1].semilogx(Cs, acc_C, 'ro-', lw=2, markersize=8)
        axes[1].axvline(C_svm, color='blue', linestyle='--', alpha=0.7, label=f'Current C={C_svm}')
        axes[1].set_title('Accuracy vs C Parameter', fontweight='bold')
        axes[1].set_xlabel('C (log scale)'); axes[1].set_ylabel('Accuracy')
        axes[1].legend(); axes[1].grid(alpha=0.3)

        for ax in axes: ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#888; font-size:0.9rem; padding:1rem;'>
    🔭 <b>ML Algorithm Visual Explorer</b> — Built with Python, Streamlit & scikit-learn<br>
    By <b>Pragati Dharmale</b> | CS Faculty, San Jose City College
</div>
""", unsafe_allow_html=True)
