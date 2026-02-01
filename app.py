import streamlit as st
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

# SAME tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")


st.set_page_config(page_title="Flipkart Sentiment Analysis")

st.title("Flipkart Sentiment Analysis App")
st.write("Enter a product review to predict sentiment")

@st.cache_resource
def load_best_model():
    client = MlflowClient()

    experiments = client.search_experiments()
    if not experiments:
        return None, None

    exp_id = experiments[0].experiment_id

    runs = client.search_runs(
        experiment_ids=[exp_id],
        order_by=["metrics.f1_score DESC"],
        max_results=1
    )

    if not runs:
        return None, None

    run_id = runs[0].info.run_id

    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    vectorizer = mlflow.sklearn.load_model(f"runs:/{run_id}/vectorizer")

    return model, vectorizer

model, vectorizer = load_best_model()

if model is None:
    st.error("No MLflow experiments found. Train the model first.")
    st.stop()

review = st.text_area("Enter review")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter text")
    else:
        vec = vectorizer.transform([review])
        pred = model.predict(vec)[0]

        if pred == 1:
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")




