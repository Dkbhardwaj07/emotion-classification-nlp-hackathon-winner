# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

# ===============================
# 2. LOAD DATA
# ===============================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Save test ids
test_ids = test['id']

# Drop id
train = train.drop('id', axis=1)
test = test.drop('id', axis=1)

# ===============================
# 3. SPLIT FEATURES & TARGET
# ===============================
X = train.drop('Class', axis=1)
y = train['Class']

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# ===============================
# 4. FEATURE ENGINEERING 🔥
# ===============================
for df in [X, test]:
    df['sum'] = df.sum(axis=1)
    df['mean'] = df.mean(axis=1)
    df['std'] = df.std(axis=1)
    df['max'] = df.max(axis=1)
    df['min'] = df.min(axis=1)
    df['range'] = df['max'] - df['min']

# ===============================
# 5. SCALING
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(X)
test = scaler.transform(test)

# ===============================
# 6. K-FOLD TRAINING 🔥
# ===============================
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

test_preds_xgb = np.zeros(len(test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"Fold {fold+1}")
    
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    model = XGBClassifier(
        n_estimators=800,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0.1,
        reg_lambda=1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    print("ACC:", accuracy_score(y_val, val_pred))

    test_preds_xgb += model.predict(test) / 5

# ===============================
# 7. RANDOM FOREST (ENSEMBLE)
# ===============================
rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(X, y)

test_preds_rf = rf.predict(test)

# ===============================
# 8. FINAL ENSEMBLE 🔥
# ===============================
test_preds_xgb = np.round(test_preds_xgb).astype(int)

final_pred = []
for i in range(len(test_preds_xgb)):
    if test_preds_xgb[i] == test_preds_rf[i]:
        final_pred.append(test_preds_xgb[i])
    else:
        final_pred.append(test_preds_xgb[i])

final_pred = np.array(final_pred)


final_pred = le.inverse_transform(final_pred)

# ===============================
# 9. SAVE OUTPUT
# ===============================
output = pd.DataFrame({
    'id': test_ids,
    'Class': final_pred
})

output.to_csv('output.csv', index=False)
