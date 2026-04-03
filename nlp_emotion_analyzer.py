# 🔥 Import libraries
import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

train['Text'] = train['Text'].apply(clean_text)
test['Text'] = test['Text'].apply(clean_text)

X = train['Text']
y = train['Emotion']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


vectorizer = TfidfVectorizer(
    max_features=60000,
    ngram_range=(1,4),
    stop_words='english',
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)

# 🤖 Model
model = LinearSVC(C=2.5, class_weight='balanced')
model.fit(X_train_vec, y_train)


val_pred = model.predict(X_val_vec)
print("Validation Accuracy:", accuracy_score(y_val, val_pred))

# =========================
# 🔥 FINAL TRAIN ON FULL DATA
# =========================

X_full = vectorizer.fit_transform(train['Text'])
y_full = train['Emotion']

model.fit(X_full, y_full)

test_vec = vectorizer.transform(test['Text'])
test_pred = model.predict(test_vec)

output = pd.DataFrame({
    'ID': test['ID'],
    'Emotion': test_pred
})

output.to_csv('output.csv', index=False)