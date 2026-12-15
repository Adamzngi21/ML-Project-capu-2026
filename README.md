# Machine Learning Project

## Numerical, Image, and Text Data with an Interactive Prediction GUI

> **Fact-check markers:** Any statement followed by **`<fact check this>`** is based on notes or partial context and must be checked against the final code and notebooks before submission.
> **Evidence rule:** Report only features that are implemented and tested. Replace every `[TODO: ...]` before submitting.

---

# Cover Information

| Field | Details |
| :--- | :--- |
| Project title | Machine Learning Project |
| Course | `[TODO: course name and code]` |
| Faculty / University | `[TODO]` |
| Academic year / semester | `[TODO]` |
| Instructor | `[TODO]` |
| Submission / discussion date | `[TODO]` |

## Team Members

| Name | Role |
| :--- | :--- |
| Youssef Ashraf Abdelkader Abdelhady | `[TODO: role]` |
| Beshoy Atef Hanna Gerges | `[TODO: role]` |
| Ahmed Assem Abdelaal | `[TODO: role]` |
| George Hany Louis Riad | `[TODO: role]` |
| Ahmed Abdelaziz Selim | `[TODO: role]` |
| Adam Amr Mohamed Mahmoud El-Leader | `[TODO: role]` |

---

# Abstract

This project applies classical machine learning to three kinds of data and wraps the trained models in one prediction tool.

- **Part A, Numerical data:** predict used-car prices in Egypt from the Hatla2ee 2026 listings using K-Nearest Neighbors (KNN) regression, a KNN ensemble, Linear Regression, and Ridge Regression.
- **Part B, Image data:** group and classify flower images from the TF Flowers dataset using hand-crafted color and shape features, with K-Means clustering as the main unsupervised model and KNN and Logistic Regression for supervised classification.
- **Part C, Text data:** classify Arabic news documents into six categories using TF-IDF features with Linear SVM and Logistic Regression, after an experimental study of Arabic text preprocessing.
- **Part D, GUI:** a command-line tool and a Streamlit web app that load the saved models and make predictions on new cars, images, and articles.

Each part follows the same workflow: explore and clean the data, engineer features, split into training, validation, and test sets, tune on the validation set, and evaluate on the test set.

**Keywords:** regression, KNN, Linear Regression, Ridge, K-Means, PCA, HOG, TF-IDF, Linear SVM, Logistic Regression, Arabic NLP, Streamlit.

---

# Table of Contents

1. [Project Overview](#1-project-overview)
2. [Part A: Numerical Data, Used Car Price Prediction](#2-part-a-numerical-data--used-car-price-prediction)
3. [Part B: Image Data, Flower Clustering and Classification](#3-part-b-image-data--flower-clustering-and-classification)
4. [Part C: Text Data, Arabic Text Classification](#4-part-c-text-data--arabic-text-classification)
5. [Part D: Prediction GUI](#5-part-d-prediction-gui)
6. [Results Summary](#6-results-summary)
7. [Technologies and Libraries](#7-technologies-and-libraries)
8. [Project Structure](#8-project-structure)
9. [How to Run](#9-how-to-run)
10. [Limitations and Future Work](#10-limitations-and-future-work)
11. [Team Contributions](#11-team-contributions)
12. [Final Submission Checklist](#12-final-submission-checklist)

---

# 1. Project Overview

## 1.1 Objectives

- Apply machine learning techniques to numerical, image, and text data.
- Practice data exploration, cleaning, and preprocessing.
- Extract useful features from each data type.
- Train, tune, and compare several models.
- Evaluate models with metrics suited to each task.
- Understand the difference between supervised and unsupervised learning.
- Make the trained models usable through a simple interface.

## 1.2 Common Methodology

| Step | What we did |
| :--- | :--- |
| Exploration | Inspect size, quality, and distributions; visualize samples |
| Cleaning | Handle missing values, duplicates, invalid entries, and outliers |
| Feature engineering | Derived columns (cars), TF-IDF (text), color and HOG features (images) |
| Splitting | Training, validation, and test sets; the test set is used only for final evaluation |
| Tuning | Hyperparameters chosen by validation performance |
| Saving | Models stored with the preprocessing objects needed to reuse them |

## 1.3 Implementation Checklist

| Functionality | Part | Implemented? | Evidence |
| :--- | :---: | :---: | :--- |
| Data cleaning and feature engineering | A | `Yes` | `[TODO: file or screenshot]` |
| KNN regression with Grid Search | A | `Yes` | `[TODO]` |
| KNN ensemble (`VotingRegressor`) | A | `Yes` | `[TODO]` |
| Linear and Ridge Regression | A | `Yes` | `[TODO]` |
| Image feature extraction (HSV, center HSV, HOG) | B | `Yes` | `[TODO]` |
| K-Means with PCA and cluster-to-class mapping | B | `Yes` | `[TODO]` |
| KNN and Logistic Regression for flowers | B | `Yes` `<fact check this>` | `[TODO]` |
| Logistic Regression from scratch (NumPy) | B | `Yes` `<fact check this>` | `[TODO]` |
| Dataset cleaning and manifest | C | `Yes` | `[TODO]` |
| Preprocessing experiments | C | `Yes` | `[TODO]` |
| Linear SVM and Logistic Regression | C | `Yes` | `[TODO]` |
| Evaluation module | C | `Yes` | `[TODO]` |
| Command-line prediction tool | D | `Yes` | `Gui/app.py` |
| Streamlit web app | D | `Yes` | `Gui/streamlit_app.py` |

---

# 2. Part A: Numerical Data, Used Car Price Prediction

## 2.1 Description

Predict a used car's price in EGP from its listing features, using regression.

## 2.2 Dataset

Loaded from Hugging Face: `mo-hug-me/used-car-listings-dataset-from-hatla2ee2026`

## 2.3 Data Processing

- Removed the description column (mostly redundant).
- Removed rows with missing prices.
- Filled missing fuel values with the most frequent value.
- Converted price and mileage to numeric values.
- Created `car_age` from the manufacturing year.
- Created a combined `brand_model` feature.
- Treated suspicious zero-kilometer values for older cars as missing.
- Handled missing mileage values.
- Removed duplicates and applied limits for outliers in price and mileage.
- Used histograms, scatter plots, and box plots to study relationships with price.

## 2.4 Preprocessing Pipeline

| Feature type | Treatment |
| :--- | :--- |
| Numerical | Median imputation and standardization |
| Fuel, transmission | One-Hot Encoding |
| Brand, `brand_model` | Target Encoding |
| Target (price) | Logarithmic transformation |

## 2.5 Models

**K-Nearest Neighbors regression**

- Baseline with `DummyRegressor`, then a default KNN.
- Tested different values of K, distance metrics, and weighting methods.
- Tuned with `GridSearchCV` (cross-validation).
- Compared the single tuned KNN against a `VotingRegressor` ensemble of KNN models. The ensemble gave only a very small improvement, so the tuned single model was kept.
- Best configuration: **K = 10, weights = distance, p = 1**.

**Linear Regression**

- Ordinary Least Squares and Ridge Regression with several regularization values.
- Same style of preprocessing as KNN.
- Includes an actual vs. predicted plot and an analysis of the 20 largest errors.

## 2.6 Evaluation Metrics

MAE, RMSE, R², and Median Absolute Percentage Error (Median APE).

## 2.7 Results

| Metric | KNN Tuned (test set) |
| :--- | :--- |
| MAE | 255,373 EGP |
| RMSE | 758,924 EGP |
| R² | 0.77 |
| Median APE | 11.67% |

The RMSE is much larger than the MAE, so a few expensive cars have very large errors.

> `[TODO: add Linear Regression and Ridge validation and test results. The notebook has the implementation, but no results were recorded.]`

---

# 3. Part B: Image Data, Flower Clustering and Classification

## 3.1 Description

Group visually similar flower images without using labels during training (K-Means), and also classify flowers with supervised models.

## 3.2 Dataset

**TF Flowers**, loaded through TensorFlow Datasets.

## 3.3 Image Processing

- Loaded the dataset and checked the number of images and classes.
- Visualized samples and examined image sizes and pixel values.
- Resized images to 128 × 128 and normalized pixels to [0, 1] `<fact check this>`.
- Split into training, validation, and test sets.

## 3.4 Feature Extraction

| Feature | Purpose |
| :--- | :--- |
| Full-image HSV histograms | Color of the whole image |
| Center HSV histograms | Color of the center, where the flower usually is |
| HOG features | Edges and shapes |

These are combined into one vector of **1,956 features per image**. Features are saved and reused by all models.

## 3.5 Models

**K-Means pipeline:** `StandardScaler → PCA → K-Means`

- Baseline K-Means, then tuning using the validation Silhouette Score.
- Final model trained on training plus validation data.
- Clusters visualized in PCA space.
- Clusters compared with true labels using ARI and NMI. True labels are used only for evaluation.
- A cluster-to-class mapping turns cluster assignments into class predictions, so classification accuracy can be computed.

**Supervised models** `<fact check this>`

- **KNN:** tested values of K, distance metrics, and weighting; chosen by validation accuracy.
- **Logistic Regression (Scikit-learn):** tested regularization C and class weighting.
- **Logistic Regression from scratch (NumPy):** softmax, cross-entropy loss, mini-batch gradient descent, L2 regularization.

## 3.6 Saved Model Contents

Each saved classifier includes the trained model, feature normalization values, class names, image size, and feature extraction settings, so it can be used on new images without retraining.

## 3.7 Results

> `[TODO: add Silhouette Score, ARI, NMI, cluster-to-class accuracy, and KNN / Logistic Regression test accuracy. No numbers were recorded in the notes.]`

---

# 4. Part C: Text Data, Arabic Text Classification

## 4.1 Description

Classify Arabic news documents into six categories: **Finance, Sports, Culture, Tech, Politics, Medical**.

## 4.2 Dataset Exploration and Cleaning

- Detected empty files, duplicates, and documents appearing under conflicting categories.
- Investigated very short or invalid documents and removed unsuitable files.
- Generated a cleaned dataset manifest and dataset statistics.
- Final dataset: **71,167 documents across six categories**.

## 4.3 Text Preprocessing

We compared preprocessing options instead of applying everything automatically: HTML and markup, punctuation, tatweel, diacritics, letter normalization, digits, stopwords, hashtags, and URLs, emails, and mentions.

The final pipeline is in `preprocess.py`. It includes whitespace normalization, selected Arabic letter normalization (Alef, Yaa, Kaf variants), removal of invisible characters, and conversion of hashtags into `HASHTAG_` markers.

Key findings from the experiments (TF-IDF with LinearSVC, validation and 5-fold cross-validation):

- Keeping hashtags as markers helped.
- Letter normalization shrank the vocabulary without hurting performance.
- Removing diacritics, URLs, or mentions gave no meaningful gain.
- The final pipeline performed close to the raw-text baseline.
- We checked for near-duplicate documents across splits to avoid inflated results.

## 4.4 Models

| Model | Features | Selection |
| :--- | :--- | :--- |
| Linear SVM | TF-IDF (unigrams, unigrams + bigrams) | Best validation Macro-F1 |
| Logistic Regression | TF-IDF, with tuned C, vocabulary size, n-gram range | Best validation Macro-F1 |

Trained models and TF-IDF vectorizers are saved for reuse.

## 4.5 Evaluation

Macro-F1 is the main comparison metric, with accuracy and vocabulary size. `Evaluation.py` computes accuracy, precision, recall, F1-score, and the confusion matrix, and saves metrics in a structured format.

**Data split:** stratified 80/10/10 for training, validation, and test `<fact check this: an earlier project report said 70/15/15; confirm which split the final notebooks use>`.

## 4.6 Results

> `[TODO: add test accuracy, Macro-F1, and confusion matrix for Linear SVM and Logistic Regression.]`

---

# 5. Part D: Prediction GUI

The `Gui/` package loads the trained models from a registry and offers two front ends that share the same backend: a command-line tool and a Streamlit web app.

## 5.1 Components

| File | Role |
| :--- | :--- |
| `Gui/registry.py` | Lists the available models (`ModelSpec`: id, name, input type, description, output label, availability) |
| `Gui/predictors.py` | `predict(model_id, input)`, `load_bundle(model_id)`, and `get_numeric_schema()` (brands, models per brand, fuels, transmissions) |
| `Gui/app.py` | Interactive menu and single-shot command-line tool |
| `Gui/streamlit_app.py` | Streamlit web interface |

> `registry.py` and `predictors.py` were not part of the files used to write this section; check their contents before submitting. `<fact check this>`

## 5.2 Supported Input Types

| Input type | What the user provides | What they get |
| :--- | :--- | :--- |
| `numeric` | One car listing (brand, model, year, mileage, fuel, transmission) or a CSV of listings | Predicted price; for CSV, a results table |
| `image` | A flower image (`.jpg`, `.jpeg`, `.png`, `.webp`) | Predicted species, confidence, and class probabilities; for K-Means, the assigned cluster |
| `text` | Pasted Arabic text or a `.txt` file | Predicted category, confidence, and probabilities |

Models that are not available (for example, missing saved files) are marked `[UNAVAILABLE]` in the CLI with the reason, and hidden in the Streamlit app.

## 5.3 Streamlit App Features

- **Sidebar:** filter models by input type (All, numeric, image, text), choose a model, and see its input type, output, and description.
- **Cars:** a *Single Car Listing* tab with dropdowns for brand and model, year, fuel, transmission, and a "Mileage unknown" option, and a *Batch CSV* tab with upload (or the bundled `part_a_numerical/test_snippet.csv` sample), preview, prediction, and a **Download predictions.csv** button. The preprocessed features sent to the model can be inspected.
- **Flowers:** image upload with preview, a metric card for the predicted species, a confidence or "Cluster Class Share" metric, the cluster number for K-Means, and a probability bar chart.
- **Arabic news:** quick Arabic sample texts (Sports, Finance, Medical, Tech), `.txt` upload, a text area, predicted category, confidence, a probability chart, and a preview of the preprocessed text. Linear SVM shows no probabilities because it uses decision margins.
- Models and the numeric schema are cached to keep the app fast.

## 5.4 Screenshots

> `[TODO: add screenshots: model selection sidebar, car prediction, batch CSV, flower classification, Arabic text classification.]`

---

# 6. Results Summary

| Part | Best model | Key metric | Status |
| :--- | :--- | :--- | :--- |
| A, Cars | KNN (K = 10, distance weights, p = 1) | R² = 0.77, MAE = 255,373 EGP, Median APE = 11.67% | Recorded |
| A, Cars | Linear / Ridge Regression | `[TODO]` | Missing |
| B, Flowers | K-Means, KNN, Logistic Regression | `[TODO]` | Missing |
| C, Text | Linear SVM, Logistic Regression | `[TODO]` | Missing |

---

# 7. Technologies and Libraries

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, TensorFlow, TensorFlow Datasets, OpenCV, Scikit-image, NLTK, Hugging Face Datasets, Joblib, **Streamlit**, Jupyter Notebook.

> `[TODO: list the Python version and add a requirements.txt.]`

---

# 8. Project Structure

The GUI code expects folders named `part_a_numerical/` and `part_c_text/` and a `Gui/` package. `<fact check this: an earlier draft used Numerical/, Image/, and Text/; use whichever names the repository really has>`

```text
Machine-Learning-Project/
│
├── part_a_numerical/
│   ├── hatla2ee2026_adam.ipynb
│   ├── Knn_reg_ML_cApu.ipynb
│   ├── linear_regression.ipynb
│   ├── wrangle.py
│   └── test_snippet.csv            # sample used by the GUI
│
├── part_b_image/
│   └── Kmeans_clustring_on_TF_flowers_V2.ipynb
│
├── part_c_text/
│   ├── data/                       # one folder per category, e.g. Sports/0000.txt
│   ├── analysis.ipynb
│   ├── preprocessing.ipynb
│   ├── preprocess.py
│   ├── LinearSVM.py
│   ├── LogisticRegression.py
│   └── Evaluation.py
│
├── Gui/
│   ├── app.py                      # command-line tool
│   ├── streamlit_app.py            # Streamlit web app
│   ├── predictors.py
│   └── registry.py
│
└── README.md
```

---

# 9. How to Run

## 9.1 Installation

```bash
git clone [REPOSITORY_URL]          # TODO: add the repository URL
cd [PROJECT_DIRECTORY]
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate, Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt     # TODO: create this file
```

## 9.2 Notebooks

1. Open the notebooks with Jupyter Notebook or Google Colab.
2. Download or load the datasets (Hugging Face for cars, TensorFlow Datasets for flowers, the Arabic news folders for text).
3. Run the notebooks in their intended order. Some depend on generated files (cleaned manifests, saved features, saved models), so make sure these exist at the paths the notebooks expect.

## 9.3 Streamlit App

Run from the repository root:

```bash
streamlit run Gui/streamlit_app.py
```

## 9.4 Command-Line Tool

Interactive menu:

```bash
python Gui/app.py
```

List registered models and whether they are ready:

```bash
python Gui/app.py --list
```

Single predictions:

```bash
# Cars from a CSV file
python Gui/app.py --model car_linear_regression --input part_a_numerical/test_snippet.csv

# Cars from inline JSON
python Gui/app.py --model car_linear_regression --json '{"brand":"Kia","model":"Rio","year":2013,"km":122000,"fuel":"Gas","transmission":"Automatic"}'

# Arabic article from a file
python Gui/app.py --model news_linear_svm --file part_c_text/data/Sports/0000.txt

# Arabic article from inline text
python Gui/app.py --model news_linear_svm --text "حقق منتخب مصر الفوز في مباراة كرة القدم"
```

| Option | Use |
| :--- | :--- |
| `--list` | List models and exit |
| `--model` | Model id from the registry |
| `--input` | Path to a CSV, image, or text file |
| `--text` | Inline text (text models) |
| `--file` | Path to a `.txt` file (text models) |
| `--json` | Inline JSON dict or list (numeric models) |

Use `--list` to see the exact model ids, including the flower models.

---

# 10. Limitations and Future Work

## Limitations

- Final test results are recorded only for the tuned KNN car model.
- Hand-crafted image features (color histograms and HOG) have limited power compared with learned features.
- KNN car predictions have large errors on expensive cars.
- The text split and the final Arabic results need to be confirmed against the notebooks.

## Future Work

- Try tree-based models (Random Forest, Gradient Boosting) for car prices and handle extreme prices separately.
- Use CNNs or transfer learning for flower images, with data augmentation.
- Add Arabic stemming or lemmatization, character n-grams, and transformer-based Arabic models for text.
- Add cross-validation to every part and document error analysis (confusion matrices, largest errors).
- Add a flower and a car comparison view to the GUI.

---

# 11. Team Contributions

| Team member | Implementation | Testing / documentation | Evidence (files, commits) |
| :--- | :--- | :--- | :--- |
| Youssef Ashraf Abdelkader Abdelhady | `[TODO]` | `[TODO]` | `[TODO]` |
| Beshoy Atef Hanna Gerges | `[TODO]` | `[TODO]` | `[TODO]` |
| Ahmed Assem Abdelaal | `[TODO]` | `[TODO]` | `[TODO]` |
| George Hany Louis Riad | `[TODO]` | `[TODO]` | `[TODO]` |
| Ahmed Abdelaziz Selim | `[TODO]` | `[TODO]` | `[TODO]` |
| Adam Amr Mohamed Mahmoud | `[TODO]` | `[TODO]` | `[TODO]` |

Describe actual contributions, not just planned responsibilities.

---

# 12. Final Submission Checklist

- [ ] Every `[TODO]` and `<fact check this>` marker is resolved.
- [ ] Results are filled in for all parts.
- [ ] Folder names in the README match the repository.
- [ ] `requirements.txt` exists and installation steps were tested.
- [ ] The Streamlit app and CLI commands were run successfully.
- [ ] Screenshots show the submitted application.
- [ ] Team names, roles, and contributions are complete.
