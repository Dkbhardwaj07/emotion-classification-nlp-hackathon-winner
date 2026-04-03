# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from xgboost import XGBRegressor

# ===============================
# 2. LOAD DATA
# ===============================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

test_ids = test['id']

# Drop id
train = train.drop('id', axis=1)
test = test.drop('id', axis=1)

# ===============================
# 3. SPLIT
# ===============================
X = train.drop('Sales', axis=1)
y = train['Sales']

# ===============================
# 4. FEATURE ENGINEERING 🔥
# ===============================
for df in [X, test]:
    df['total_ad'] = df['TV'] + df['Radio'] + df['Newspaper']
    df['TV_radio'] = df['TV'] * df['Radio']
    df['TV_news'] = df['TV'] * df['Newspaper']
    df['radio_news'] = df['Radio'] * df['Newspaper']

# ===============================
# 5. K-FOLD TRAINING 🔥
# ===============================
kf = KFold(n_splits=5, shuffle=True, random_state=42)

test_preds = np.zeros(len(test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"Fold {fold+1}")
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = XGBRegressor(
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print("RMSE:", rmse)

    test_preds += model.predict(test) / 5

# ===============================
# 6. SAVE OUTPUT
# ===============================
output = pd.DataFrame({
    'id': test_ids,
    'Sales': test_preds
})

output.to_csv('output.csv', index=False)
