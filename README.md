# News Category Classifier

A text classification project that predicts the category of a news article (e.g. politics, sports, tech) from its text content. Multiple classical ML models are trained and compared using both Count and TF-IDF vectorization.

## Overview

This project walks through a complete text-classification pipeline:

1. **Data & Preprocessing** — load the dataset, inspect class distribution, clean text (lowercase, remove punctuation, remove stopwords), and create a stratified 80/20 train/test split.
2. **Vectorization** — convert text to numerical features using both `CountVectorizer` and `TfidfVectorizer`.
3. **Naive Bayes** — train `MultinomialNB` on both vectorizations and compare performance.
4. **Logistic Regression** — train multiclass logistic regression (`multi_class='ovr'`) on both vectorizations.
5. **SVM** — train Support Vector Machines with Linear and RBF kernels, tuning `C` (and `gamma` for RBF) via `GridSearchCV`.
6. **Evaluation & Comparison** — compute Accuracy, Precision, Recall, and F1-score (macro-averaged) for every model and compare them in a single bar chart.

## Models Trained

| Model | Vectorization |
|---|---|
| Multinomial Naive Bayes | TF-IDF |
| Multinomial Naive Bayes | Count |
| Logistic Regression (OvR) | TF-IDF |
| Logistic Regression (OvR) | Count |
| SVM (Linear kernel) | TF-IDF |
| SVM (Linear kernel) | Count |
| SVM (RBF kernel) | TF-IDF |
| SVM (RBF kernel) | Count |

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- imbalanced-learn (SMOTE)
- NLTK (stopword removal)
- matplotlib, seaborn (visualization)

## Dataset

The notebook expects a CSV file with `text` and `category` columns, e.g.:

```
df = pd.read_csv('news_category_dataset.csv')
```

Update the file path in the notebook to point to your local copy of the dataset before running.

## Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn nltk
```

### Running

1. Clone the repo:
   ```bash
   git clone https://github.com/arrahmanriju/<repo-name>.git
   cd <repo-name>
   ```
2. Place the dataset (`news_category_dataset.csv`) in the project directory and update the path in the notebook if needed.
3. Open and run `newsCategoryClassifier.ipynb` in Jupyter Notebook / JupyterLab / Google Colab.

## Results

All models are evaluated on accuracy, precision, recall, and F1-score, with results summarized in a comparison table and bar chart at the end of the notebook.

> **Note:** All models achieved near-perfect (100%) accuracy on this dataset, which suggests the dataset may be easily separable or could involve some data leakage. For real-world deployment, this would warrant a closer review of the data preparation process to ensure the models generalize well to unseen data.

## Future Improvements

- Investigate potential data leakage / separability of the dataset
- Test on an independent, real-world dataset to validate generalization
- Experiment with word embeddings (Word2Vec, GloVe) or transformer-based models (BERT)
- Deploy the best-performing model as an API or web app

## License

This project is open source and available under the [MIT License](LICENSE).
