# Customer Sentiment Frontend

## Project structure

```text
Customer_Sentiment_Project/
├── app.py
├── train_model.py
├── Customer_Sentiment.csv
├── sentiment_model.pkl
├── sentiment_vectorizer.pkl
└── requirements.txt
```

## Connect your trained model

At the end of your training script, after `model.fit(...)`, add:

```python
import joblib
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "sentiment_vectorizer.pkl")
```

Save both files in the same folder as `app.py`.

## Install and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects the same preprocessing logic used during model training and a binary positive/negative classifier. It loads the saved model; it does not retrain it.
