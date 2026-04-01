# Lab Assignment 4 - NLP Text Classification

## Student Details
- Name: Krishna Rane
- PRN: 202301040133
- GitHub Link: https://github.com/krishnarane2005/Assignsment4

## Project Title
NLP Preprocessing and Text Classification using Machine Learning

## Objective
The objective of this assignment is to implement Natural Language Processing (NLP) preprocessing techniques and build a text classification model using machine learning algorithms. The task transforms raw text into numerical features and uses a classifier to predict message categories.

## Learning Outcomes
- Understand and apply NLP preprocessing:
  - Tokenization
  - Stopword removal
  - Stemming
  - Lemmatization
- Implement text vectorization methods:
  - CountVectorizer
  - TF-IDF
- Build and train a machine learning model for text classification
- Evaluate model quality using:
  - Accuracy
  - Precision
  - Recall
  - F1-score

## Dataset Description
This assignment uses the SMS Spam Collection dataset (`spam.csv`) with labeled messages:
- `spam` (mapped to `1`): Unwanted messages
- `ham` (mapped to `0`): Legitimate messages

### Dataset Columns Used
- `v1`: Label column (`ham` / `spam`)
- `v2`: Message text

In the notebook, the data is reshaped as:
- `label`: numeric target (`0` or `1`)
- `text`: original SMS message
- `clean_text`: preprocessed SMS message

## Tools and Libraries
### Core
- Python 3
- pandas
- numpy
- re
- string
- matplotlib

### NLP
- nltk
  - stopwords
  - PorterStemmer
  - WordNetLemmatizer

### Machine Learning
- scikit-learn
  - train_test_split
  - CountVectorizer
  - TfidfVectorizer
  - MultinomialNB
  - accuracy_score
  - classification_report
  - confusion_matrix

## Workflow Implemented
1. Import required libraries.
2. Download NLTK resources (`stopwords`, `wordnet`).
3. Load `spam.csv` and keep only `v1`, `v2` columns.
4. Rename columns to `label`, `text`.
5. Convert labels: `ham -> 0`, `spam -> 1`.
6. Preprocess text:
   - Convert to lowercase
   - Remove punctuation
   - Tokenize text
   - Remove English stopwords
   - Apply stemming
   - Apply lemmatization
7. Split data into train and test sets (`test_size=0.2`, `random_state=42`).
8. Create features using:
   - CountVectorizer
   - TF-IDF Vectorizer
9. Train Naive Bayes models:
   - Model A on CountVectorizer features
   - Model B on TF-IDF features
10. Evaluate model performance using:
   - Accuracy
   - Confusion matrix
   - Classification report
11. Compare TF-IDF vs CountVectorizer accuracy.
12. Visualize comparison with a bar chart.

## Files in This Assignment
- `Lab_Assignment_4_NLP.ipynb`: Main notebook containing complete implementation.
- `README.md`: Project documentation.
- `spam.csv`: Dataset file (required at runtime; upload in Colab or keep in same local folder).

## How to Run
### Option 1: Google Colab (as in notebook)
1. Open `Lab_Assignment_4_NLP.ipynb` in Colab.
2. Run the import cell to install/download resources.
3. Run dataset cell and upload `spam.csv` when prompted (`files.upload()`).
4. Run remaining cells in sequence.

### Option 2: Local Jupyter Setup
1. Place `spam.csv` in the same folder as the notebook.
2. (Recommended) Comment/remove the Colab-specific lines:
   - `from google.colab import files`
   - `uploaded = files.upload()`
3. Install dependencies:

```bash
pip install pandas numpy matplotlib nltk scikit-learn jupyter
```

4. Launch Jupyter and run the notebook:

```bash
jupyter notebook
```

## Expected Outputs
- Data preview after loading and preprocessing.
- Accuracy and classification report for CountVectorizer model.
- Accuracy, confusion matrix, and classification report for TF-IDF model.
- Comparison table showing both accuracies.
- Bar chart: TF-IDF vs CountVectorizer performance.

## Results Summary
- The model classifies SMS messages into spam and ham categories.
- TF-IDF performs better than CountVectorizer in this assignment.
- Naive Bayes is effective and computationally efficient for text classification tasks.

## Conclusion
This assignment demonstrates a full NLP pipeline from raw text preprocessing to model training and evaluation. Preprocessing improves text quality, and TF-IDF feature extraction improves classifier effectiveness. The Naive Bayes classifier performs well for spam detection.

## Future Scope
- Use deep learning models such as LSTM and BERT.
- Apply more advanced preprocessing and feature engineering.
- Extend to multi-class text classification.
- Deploy the model in a web application.

## Notes
- Ensure NLTK resources are downloaded before preprocessing.
- If running locally, confirm `spam.csv` path is correct.
- For reproducibility, keep `random_state=42` in train-test split.
