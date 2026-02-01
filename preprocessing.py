import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download("stopwords")

# Load raw data
df = pd.read_csv(r"data\raw\data.csv") 
# Rating → Sentiment
def rating_to_sentiment(rating):
    if rating >= 4:
        return 1
    elif rating <= 2:
        return 0
    else:
        return None

df["sentiment"] = df["Ratings"].apply(rating_to_sentiment)
df = df.dropna(subset=["sentiment"])
df["sentiment"] = df["sentiment"].astype(int)

# Text cleaning
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_review"] = df["Review text"].apply(clean_text)

print(df[["Review text", "clean_review"]].head())

# Save processed data
output_path = "data/processed/cleaned_reviews.csv"
df.to_csv(output_path, index=False)

print(f"Processed data saved to {output_path}")

