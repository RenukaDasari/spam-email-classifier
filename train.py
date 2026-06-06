# ============================================================
# train.py — Train and save the model
# Run this FIRST before launching the app
# ============================================================

import os
import sys
import urllib.request
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path   = os.path.join(script_dir, "spam.tsv")
models_dir = os.path.join(script_dir, "models")

print("="*52)
print("       SPAM CLASSIFIER — TRAINING")
print("="*52)

# Step 1: Download dataset
if os.path.exists(csv_path):
    print("\n[OK] Dataset already exists.")
else:
    print("\nDownloading dataset...")
    try:
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        urllib.request.urlretrieve(url, csv_path)
        print("[OK] Dataset downloaded!")
    except Exception as e:
        print(f"ERROR: {e}")
        input("Press Enter to exit...")
        sys.exit(1)

# Step 2: Load data
df = pd.read_csv(csv_path, sep='\t', header=None, names=['label', 'text'])
df.dropna(inplace=True)

print(f"\nDataset: {len(df)} messages")
print(f"  Ham  : {(df['label'] == 'ham').sum()}")
print(f"  Spam : {(df['label'] == 'spam').sum()}")

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# Step 4: Train
print("\nTraining model...")
model = MultinomialNB(alpha=0.1)
model.fit(X_train_tfidf, y_train)

# Step 5: Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)

print(f"[OK] Accuracy: {acc * 100:.2f}%")
print()
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"  True Ham  : {cm[0][0]}   False Spam : {cm[0][1]}")
print(f"  False Ham : {cm[1][0]}   True Spam  : {cm[1][1]}")

# Step 6: Save
os.makedirs(models_dir, exist_ok=True)

with open(os.path.join(models_dir, 'spam_model.pkl'), 'wb') as f:
    pickle.dump(model, f)

with open(os.path.join(models_dir, 'vectorizer.pkl'), 'wb') as f:
    pickle.dump(vectorizer, f)

# Save accuracy for app display
with open(os.path.join(models_dir, 'metrics.pkl'), 'wb') as f:
    pickle.dump({'accuracy': acc, 'cm': cm}, f)

print("\n[OK] Model saved to models/")
print("="*52)
print("\nNow launch the app:")
print("  streamlit run app.py")
print("="*52)
input("\nPress Enter to exit...")
