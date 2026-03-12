# 🔭 ML Algorithm Visual Explorer

> Interactively visualize and understand Machine Learning algorithms step-by-step

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![Algorithms](https://img.shields.io/badge/Algorithms-6-blueviolet)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

**ML Algorithm Visual Explorer** is an interactive educational tool that visualizes how popular Machine Learning algorithms work — in real time, with adjustable parameters. Perfect for students, educators, and anyone learning ML!

### ✨ Algorithms Covered

| Algorithm | Type | Visualization |
|---|---|---|
| 📈 Linear Regression | Supervised | Best-fit line + residuals |
| 🔵 K-Means Clustering | Unsupervised | Cluster assignments + elbow curve |
| 🌳 Decision Tree | Supervised | Decision boundary + tree structure |
| 🔴 Logistic Regression | Supervised | Decision boundary + sigmoid function |
| 🔷 K-Nearest Neighbors | Supervised | Decision boundary + accuracy vs K |
| ⚡ Support Vector Machine | Supervised | Decision boundary + C parameter curve |

---

## 🖥️ Demo

Each algorithm page includes:
- 📖 **Concept explanation** — what it does, best use cases
- 🔢 **Step-by-step breakdown** — how it works
- 🎚️ **Interactive sliders** — tweak parameters and see instant results
- 📊 **Live visualizations** — decision boundaries, plots, performance curves
- 📈 **Metrics** — accuracy, R², inertia and more

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/pragatiusstudies/ml-visual-explorer.git
cd ml-visual-explorer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` and start exploring!

---

## 📁 Project Structure

```
ml-visual-explorer/
│
├── app.py               # Main Streamlit application (all algorithms)
├── requirements.txt     # Python dependencies
└── README.md            # Documentation
```

---

## 📦 Requirements

```
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 🎓 Educational Use

This project was designed with **classroom use** in mind. Each algorithm is taught through:

1. **Plain-English explanation** — what the algorithm does
2. **Best use cases** — when to apply it
3. **Step-by-step algorithm walkthrough** — like a recipe
4. **Interactive visualization** — tweak and see instantly
5. **Performance metrics** — evaluate the model

Instructors can use this as a **live demo tool** in class.

---

## 🛣️ Roadmap

- [ ] Add Neural Network visualization (feedforward + backprop)
- [ ] Add Random Forest visualization
- [ ] Upload your own CSV dataset
- [ ] Add cross-validation curves
- [ ] Add comparison mode (two algorithms side-by-side)

---

## 🤝 Contributing

Pull requests are welcome! Please open an issue first to discuss what you'd like to change.

---

## 👩‍💻 Author

**Pragati Dharmale**  
CS Faculty | San Jose City College  
Expertise: Data Science, Machine Learning, Python

---

## 📄 License

MIT License — free to use, teach with, and modify.
