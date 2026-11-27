# Customer Feedback Analyzer

## Project Overview

Customer Feedback Analyzer is a Python-based application that analyzes customer reviews and predicts their sentiment as positive or negative.

The project uses Natural Language Processing (NLP) techniques and Machine Learning to process customer feedback and classify text. A Streamlit interface allows users to enter reviews and view the predicted sentiment.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- CountVectorizer
- Logistic Regression
- Streamlit
- Pickle

## Project Features

- Analyzes customer review text.
- Applies text processing and feature extraction techniques.
- Uses CountVectorizer to convert text into numerical features.
- Uses a Logistic Regression model for sentiment classification.
- Provides an interactive interface using Streamlit.
- Displays the predicted sentiment for the entered review.

## Datasets

This project includes two datasets:

- Customer_Sentiment.csv
- Customer_Sentiment_Supplement.csv

Both datasets contain customer review information and sentiment labels.

## Project Structure

- Customer_Sentiment.csv
- Customer_Sentiment_Supplement.csv
- sentiment_model.pkl
- sentiment_vectorizer.pkl
- app.py

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/steffigracia/Customer_Feedback_Analyzer
```

### 2. Navigate to the Project Folder

```bash
cd customer-feedback-analyzer
```

### 3. Install Required Libraries

```bash
pip install pandas scikit-learn streamlit
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Machine Learning Model

The project uses Logistic Regression for sentiment classification.

CountVectorizer is used to transform customer review text into numerical features that can be processed by the machine learning model.

The trained model and vectorizer are saved as pickle files and loaded by the application.

## Future Improvements

- Experiment with additional machine learning algorithms.
- Improve model performance through further experimentation.
- Explore TF-IDF and transformer-based text representations.
- Expand the datasets with additional customer reviews.
- Explore additional sentiment categories.
- Update and improve the trained model as the project evolves.

## Learning Outcomes

- Gained practical experience in NLP and text preprocessing.
- Learned text feature extraction using CountVectorizer.
- Applied Logistic Regression for text classification.
- Developed an interactive application using Streamlit.
- Understood how trained machine learning models can be integrated into Python applications.

## Author

Steffi Gracia
