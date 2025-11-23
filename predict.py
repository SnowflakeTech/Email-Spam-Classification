import joblib

tfidf = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("spam_classifier.pkl")

def predict_email(text):
    vector = tfidf.transform([text])
    pred = model.predict(vector)
    return "Spam" if pred[0] == 1 else "Not Spam"

print(predict_email("Free entry to win cash now!"))
