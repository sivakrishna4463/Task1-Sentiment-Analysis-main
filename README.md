# 🧠 Sentiment Analysis — Restaurant Reviews

A classical Machine Learning project that classifies restaurant reviews as **Positive** or **Negative** using NLP techniques and scikit-learn.

---

## 📌 Project Overview

| Field | Details |
|---|---|
| **Task** | Binary Sentiment Classification (Positive / Negative) |
| **Domain** | Restaurant Reviews |
| **Difficulty** | Easy |
| **Estimated Time** | 8–10 hours |
| **Tech Stack** | Python, Jupyter Notebook, scikit-learn, NLTK |

---

## 📁 Project Structure

```
Sentiment_Analysis/
│
├── SM-TASK1.ipynb   # Main notebook (all steps)
├── Restaurant_Reviews.tsv              # Dataset (download separately)
└── README.md                           # This file
```

---

## 📦 Dataset

**Restaurant Reviews Dataset**
- 1000 restaurant reviews
- Binary labels: `1` = Positive, `0` = Negative
- Format: `.tsv` (tab-separated)

### How to Download

**Option 1 — Kaggle (Recommended)**
1. Visit: https://www.kaggle.com/datasets/vigneshwarsofficial/reviews
2. Click **Download**
3. Place `Restaurant_Reviews.tsv` in the project folder

**Option 2 — Kaggle API (in terminal)**
```bash
pip install kaggle
kaggle datasets download -d vigneshwarsofficial/reviews
unzip reviews.zip
```

**Option 3 — Google Colab**
```python
from google.colab import drive
drive.mount('/content/drive')
data = pd.read_csv('/content/drive/MyDrive/Restaurant_Reviews.tsv', delimiter='\t', quoting=3)
```

---

## ⚙️ Installation

### Requirements
```
python >= 3.8
scikit-learn
nltk
pandas
numpy
matplotlib
seaborn
jupyter
```

### Install all at once
```bash
pip install scikit-learn nltk pandas numpy matplotlib seaborn jupyter
```

### Download NLTK data (run once)
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

---

## 🚀 How to Run

1. Clone or download this project
2. Download the dataset (see above)
3. Open the notebook:
   ```bash
   jupyter notebook Sentiment_Analysis_Complete.ipynb
   ```
4. In **Cell 4**, uncomment the dataset line:
   ```python
   data = pd.read_csv('Restaurant_Reviews.tsv', delimiter='\t', quoting=3)
   ```
5. Run all cells: **Kernel → Restart & Run All**

---

## 🔬 ML Pipeline

```
Raw Text Reviews
      ↓
Text Preprocessing
  • Remove non-alphabetic characters (regex)
  • Lowercase conversion
  • Remove English stopwords (NLTK)
  • Lemmatization (WordNetLemmatizer)
      ↓
Feature Extraction
  • TF-IDF Vectorizer
  • Unigrams + Bigrams
  • Top 1500 features
      ↓
Model Training (3 models compared)
  • Logistic Regression
  • LinearSVC
  • Multinomial Naive Bayes
      ↓
Evaluation
  • Accuracy, Precision, Recall, F1-Score
  • Confusion Matrix
  • Model Comparison Chart
      ↓
Inference
  • predict_sentiment("Your review here")
```

---

## 📊 Models & Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | ~79% | ~80% | ~78% | ~79% |
| LinearSVC | ~80% | ~81% | ~79% | ~80% |
| Naive Bayes | ~78% | ~79% | ~77% | ~78% |

> Results may vary slightly based on random seed and dataset version.

---

## 🧪 Predict on New Reviews

```python
from your_notebook import predict_sentiment

predict_sentiment("The food was absolutely amazing!")
# Output: Positive ✅

predict_sentiment("Terrible service and cold food.")
# Output: Negative ❌
```

---

## 📈 Visualizations

The notebook generates:
- **Confusion Matrix Heatmap** — shows correct vs incorrect predictions
- **Model Comparison Bar Chart** — Accuracy / Precision / Recall / F1 across all 3 models
- **Top Predictive Features** — most influential words for Positive and Negative class (via Logistic Regression coefficients)

---

## 🧠 Key Concepts Learned

| Concept | Description |
|---|---|
| **Text Preprocessing** | Cleaning raw text: regex, lowercasing, stopword removal, lemmatization |
| **TF-IDF** | Weighs words by how unique they are to a document vs the whole corpus |
| **Bigrams** | Two-word phrases like "not good" or "very bad" — capture negation |
| **Logistic Regression** | Strong linear baseline for text classification |
| **SVM (LinearSVC)** | Finds optimal decision boundary — great for high-dim text data |
| **Naive Bayes** | Fast probabilistic classifier, works well with word counts |
| **F1 Score** | Harmonic mean of Precision & Recall — better than accuracy for imbalanced data |
| **Confusion Matrix** | Visualizes TP, TN, FP, FN to understand model errors |

---

## 🌍 Real-World Applications

- **Brand Monitoring** — Track public sentiment about a product on social media
- **Customer Support Triage** — Auto-label tickets as urgent/negative
- **Review Aggregation** — Summarize sentiment across thousands of reviews
- **Feedback Analytics** — Identify pain points in customer feedback

---

## 👤 Author

**VELLANKI SANTHOSH**
B.Tech Student | Vijayawada
Project: Basic ML Task — Sentiment Analysis

---

## 📄 License

This project is for educational purposes. Dataset credits: Kaggle / original data collectors.
