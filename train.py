import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score

# 🔴 CRITICAL (must be same everywhere)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Flipkart_Sentiment_Analysis")

# Load data
df = pd.read_csv("data/processed/cleaned_reviews.csv")
df = df.dropna(subset=["clean_review", "sentiment"])
df["clean_review"] = df["clean_review"].astype(str)

X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "NaiveBayes": MultinomialNB(),
    "SVM": LinearSVC(),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

for model_name, model in models.items():
    with mlflow.start_run(run_name=model_name):

        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_param("model", model_name)
        mlflow.log_metric("f1_score", f1)

        # save vectorizer + model together
        mlflow.sklearn.log_model(
            model,
            artifact_path="model"
        )

        mlflow.sklearn.log_model(
            vectorizer,
            artifact_path="vectorizer"
        )

        print(f"{model_name} | F1 Score: {f1:.4f}")

