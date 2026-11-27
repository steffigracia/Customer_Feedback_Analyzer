# Customer Feedback Analyzer

## Project Overview

Customer Feedback Analyzer is a Python-based application that analyzes customer reviews and predicts their sentiment as positive or negative.

The project uses Natural Language Processing (NLP) techniques and Machine Learning to process customer feedback and classify text. A Streamlit frontend allows users to enter customer reviews and view the predicted sentiment.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- CountVectorizer
- Logistic Regression
- Streamlit
- Joblib

## Project Features

- Analyzes customer review text.
- Applies NLP preprocessing techniques.
- Converts text into numerical features using CountVectorizer.
- Uses Logistic Regression for sentiment classification.
- Provides an interactive Streamlit interface.
- Displays the predicted sentiment for customer reviews.
- Loads a previously trained model without retraining it every time the application runs.

## Datasets

This project uses two datasets:

- Customer_Sentiment.csv
- Customer_Sentiment_Supplement.csv

These datasets contain customer review information and sentiment labels used for sentiment analysis.

## Project Structure

```text
Customer_Sentiment_Project/
├── app.py
├── train_model.py
├── Customer_Sentiment.csv
├── Customer_Sentiment_Supplement.csv
├── sentiment_model.pkl
├── sentiment_vectorizer.pkl
└── requirements.txt
```

## Connect Your Trained Model

At the end of your training script, after `model.fit(...)`, save the trained model and vectorizer using Joblib:

```python
import joblib

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "sentiment_vectorizer.pkl")
```

Save both files in the same folder as `app.py`.

The Streamlit application loads these saved files to make predictions. It does not retrain the model every time the application runs.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/steffigracia/Customer_Feedback_Analyzer
```

### 2. Navigate to the Project Folder

```bash
cd Customer_Sentiment_Project
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Model Information

The project uses Logistic Regression for binary sentiment classification.

CountVectorizer converts the preprocessed customer review text into numerical features before it is passed to the trained model.

The application expects the same preprocessing logic used during model training and a binary positive/negative classifier.

## Future Improvements

- Experiment with additional machine learning algorithms.
- Explore combining and expanding the existing datasets.
- Improve model performance through further experimentation.
- Explore TF-IDF and transformer-based text representations.
- Extend sentiment classification to additional categories.
- Update the trained model as the project evolves.

## Learning Outcomes

- Gained practical experience in NLP and text preprocessing.
- Learned text feature extraction using CountVectorizer.
- Applied Logistic Regression for sentiment classification.
- Understood how to save and load trained machine learning models.
- Developed an interactive application using Streamlit.
- Learned how to integrate a trained ML model into a frontend application.

## Author

Steffi Gracia
