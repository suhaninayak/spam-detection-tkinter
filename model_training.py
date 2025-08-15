import pandas as pd
import string
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------- 1. Load dataset ----------
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df.rename(columns={"v1": "label", "v2": "message"})
df = df[["label", "message"]]

# ---------- 2. Preprocess text ----------
def preprocess_text(text):
    text = text.lower()  # lowercase
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = " ".join(text.split())  # remove extra spaces
    return text

df["message"] = df["message"].apply(preprocess_text)

# Encode labels (spam=1, ham=0)
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# ---------- 3. Train-test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# ---------- 4. Vectorization ----------
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)  # bigrams included
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- 5. Train model ----------
model = LogisticRegression(class_weight="balanced", max_iter=200)
model.fit(X_train_vec, y_train)

# ---------- 6. Evaluation ----------
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------- 7. Save model & vectorizer ----------
with open("spam_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("vectorizer.pkl", "wb") as vec_file:
    pickle.dump(vectorizer, vec_file)

print("✅ Model and vectorizer saved successfully!")
