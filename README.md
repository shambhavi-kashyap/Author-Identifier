# Author Identifier 🖋️

A Natural Language Processing (NLP) pipeline designed to identify the author of a text document based on linguistic patterns. This project implements and compares multiple supervised machine learning models to classify text from the Reuters C50 dataset (50 distinct authors).

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-orange?logo=scikitlearn)

### ✨ Features

- Author identification using NLP techniques
- Text preprocessing with NLTK
- Bag of Words feature extraction
- Multiple machine learning classifiers for comparison
- Deep learning implementation using CNN (Keras/TensorFlow)
- Performance evaluation using Accuracy and Confusion Matrix
  
### 🌟 Project Pipeline
This repository processes raw text documents through a complete NLP pipeline before classification:
1. **Text Cleaning:** Regex-based removal of punctuation and non-alphabetic characters.
2. **Preprocessing:** Lowercasing, tokenization, and stopword removal using `nltk`.
3. **Morphological Analysis:** Implementation of both Stemming (`PorterStemmer`) and Lemmatization (`WordNetLemmatizer`) to reduce words to their base forms.
4. **Feature Extraction:** Conversion of text data into numerical arrays using the Bag of Words (BoW) model via `CountVectorizer`.
5. **Evaluation:** Model performance is measured using Scikit-Learn's `accuracy_score` and `confusion_matrix` on a 80/20 train-test split.

### 🧠 Models Implemented
The repository contains independent scripts for various classifiers to compare their effectiveness on the Bag of Words features:
* `svm.py` - Support Vector Machine (using a `linear` kernel).
* `rf.py` - Random Forest Classifier (configured with `n_estimators=10`).
* `dt_classifier.py` - Decision Tree Classifier (using `entropy` criterion).
* `logistic_regression.py` - Logistic Regression baseline.
* `naive_bayes.py` - Gaussian Naive Bayes classifier.
* `cnn.py` - A Keras-based Convolutional Neural Network (Sequential) implementation.

### 🛠️ Tech Stack
* **Python 3**
* **NLTK (Natural Language Toolkit)** - For corpus parsing and linguistic processing.
* **Scikit-Learn** - For feature extraction, traditional ML model training, and performance metrics.
* **Keras / TensorFlow** - For deep learning architectures.
* **NumPy** - For array manipulation.

### 📁 Project Structure

```
Author-Identifier/
│── code/
│   ├── svm.py
│   ├── rf.py
│   ├── logistic_regression.py
│   ├── naive_bayes.py
│   ├── dt_classifier.py
│   ├── cnn.py
│── README.md
```

---

### 📂 Dataset
This project uses the **Reuters C50 Author Identification Dataset**, which contains documents from **50 different authors**.

Download the dataset and place the following folders in your project:

```
C50train/
C50test/
```

Update the dataset paths in the model scripts before running.

### 🚀 Setup and Installation

#### 1. Clone the repository
```bash
git clone https://github.com/shambhavi-kashyap/Author-Identifier.git
cd Author-Identifier/code
```

#### 2. Install Dependencies
Ensure you have the required libraries installed:

```bash
pip install numpy scikit-learn nltk keras tensorflow matplotlib
```

#### 3. Download NLTK Data
The scripts require the NLTK stopwords corpus. Run this in your Python environment once:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

#### 4. Configuration
The dataset paths are currently configured for a specific local environment. Before running the NLP scripts (svm.py, rf.py, etc.), open the file and update path1 and path2 to point to the C50train and C50test directories on your machine:

```python
# Update the dataset paths inside the model scripts.
path1 = '/path/to/your/datasets/C50train/'
path2 = '/path/to/your/datasets/C50test/'
```

#### 5. Run a Model
Execute any of the model scripts to parse the data, train the classifier, and output the accuracy:

```bash
python svm.py
python rf.py
python logistic_regression.py
python naive_bayes.py
python dt_classifier.py
python cnn.py
```
