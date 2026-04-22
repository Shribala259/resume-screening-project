"""
train_model.py
==============
Run this script ONCE to train the model and save it.
It reads your CSV, cleans the resumes, trains the classifier,
and saves two files: model/clf.pkl and model/tfidf.pkl

Usage:
    python train_model.py
"""

import re
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# ─── Step 1: Load the dataset ────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("UpdatedResumeDataset.csv")
print(f"  ✓ Loaded {len(df)} resumes across {df['Category'].nunique()} categories")

# ─── Step 2: Clean resumes ────────────────────────────────────────────────────
def cleanResume(txt):
    """Remove URLs, hashtags, mentions, punctuation, and extra spaces."""
    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', '  ', cleanText)
    cleanText = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@\[\]^_`{|}~]', ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText.strip()

print("Cleaning resume text...")
df['Resume'] = df['Resume'].apply(cleanResume)
print("  ✓ Cleaning done")

# ─── Step 3: Encode category labels ──────────────────────────────────────────
print("Encoding categories...")
le = LabelEncoder()
le.fit(df['Category'])

# Save the mapping before transforming (so we can decode predictions later)
category_mapping = {idx: name for idx, name in enumerate(le.classes_)}
print("  ✓ Categories:", list(le.classes_))

df['Category'] = le.transform(df['Category'])

# ─── Step 4: TF-IDF Vectorization ────────────────────────────────────────────
print("Vectorizing with TF-IDF...")
tfidf = TfidfVectorizer(stop_words='english')
tfidf.fit(df['Resume'])
X = tfidf.transform(df['Resume'])
y = df['Category']
print(f"  ✓ Feature matrix shape: {X.shape}")

# ─── Step 5: Train/Test Split & Training ─────────────────────────────────────
print("Training model...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf = OneVsRestClassifier(KNeighborsClassifier())
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"  ✓ Model accuracy: {acc * 100:.2f}%")

# ─── Step 6: Save the model and vectorizer ────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/clf.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("model/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("model/category_mapping.pkl", "wb") as f:
    pickle.dump(category_mapping, f)

print("\n✅ All files saved successfully:")
print("   model/clf.pkl            — trained classifier")
print("   model/tfidf.pkl          — fitted TF-IDF vectorizer")
print("   model/category_mapping.pkl — label decoder")
print("\nYou can now run the web app: python app.py")
