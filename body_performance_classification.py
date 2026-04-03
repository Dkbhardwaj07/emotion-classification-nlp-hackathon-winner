# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# ===============================
# 2. LOAD DATA
# ===============================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

test_ids = test['ID']

# Drop ID
train = train.drop('ID', axis=1)
test = test.drop('ID', axis=1)

# ===============================
# 3. HANDLE CATEGORICAL
# ===============================
le_gender = LabelEncoder()
train['gender'] = le_gender.fit_transform(train['gender'])
test['gender'] = le_gender.transform(test['gender'])

# ===============================
# 4. SPLIT
# ===============================
X = train.drop('class', axis=1)
y = train['class']

le = LabelEncoder()
y = le.fit_transform(y)

# ===============================
# 5. FEATURE ENGINEERING 🔥
# ===============================
for df in [X, test]:
  
    df['BMI'] = df['weight_kg'] / ((df['height_cm']/100)**2)
    

    df['power_ratio'] = df['broad jump_cm'] / df['weight_kg']
    df['strength_ratio'] = df['gripForce'] / df['weight_kg']
    

    df['bp_diff'] = df['systolic'] - df['diastolic']
    

    df['fitness_score'] = (
        df['gripForce'] + 
        df['sit-ups counts'] + 
        df['broad jump_cm']
    )
    

    df['sum'] = df.sum(axis=1)
    df['mean'] = df.mean(axis=1)
    df['std'] = df.std(axis=1)

# ===============================
# 6. K-FOLD TRAINING 🔥
# ===============================
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

test_preds = np.zeros((len(test), 4))  # 4 classes

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"Fold {fold+1}")
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective='multi:softprob',
        num_class=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    print("ACC:", accuracy_score(y_val, val_pred))

    test_preds += model.predict_proba(test) / 5

# ===============================
# 7. FINAL PREDICTION
# ===============================
final_pred = np.argmax(test_preds, axis=1)
final_pred = le.inverse_transform(final_pred)

# ===============================
# 8. SAVE OUTPUT
# ===============================
output = pd.DataFrame({
    'ID': test_ids,
    'class': final_pred
})

output.to_csv('output.csv', index=False)
