import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import warnings

warnings.simplefilter(action='ignore')

print("Step 2: Training the Hybrid Mismatch Model...")

df = pd.read_csv('ufc-master.csv')
df['date'] = pd.to_datetime(df['date'])

# Target Variable: 1 if the fight ends via KO/TKO or Submission, 0 if it goes to Decision
df['Is_Finish'] = df['finish'].apply(lambda x: 1 if 'KO/TKO' in str(x).upper() or 'SUB' in str(x).upper() else 0)

# Feature Engineering: Encoding contextual fight data
df['title_bout'] = df['title_bout'].astype(int)
df['Is_Womens_Bout'] = df['weight_class'].apply(lambda x: 1 if isinstance(x, str) and 'Women' in x else 0)
df['Is_Opposite_Stance'] = (df['R_Stance'].fillna('O') != df['B_Stance'].fillna('O')).astype(int)

# Lethality Core: Averaging the historical finish rates of both fighters
r_rate = (df['R_win_by_KO/TKO'] + df['R_win_by_Submission']) / df['R_wins'].replace(0, 1)
b_rate = (df['B_win_by_KO/TKO'] + df['B_win_by_Submission']) / df['B_wins'].replace(0, 1)
df['Mean_Of_Finishing_Rate'] = (r_rate.fillna(0) + b_rate.fillna(0)) / 2

# Absolute Differences: Identifying physiological and statistical mismatches
df['Abs_Age_Dif'] = np.abs(df['age_dif'])
df['Abs_Reach_Dif'] = np.abs(df['reach_dif'])
df['Abs_Win_Streak_Dif'] = np.abs(df['win_streak_dif'])
df['Abs_Sig_Str_Dif'] = np.abs(df['sig_str_dif'])
df['Abs_TD_Dif'] = np.abs(df['R_avg_TD_landed'] - df['B_avg_TD_landed'])
df['Abs_Sub_Att_Dif'] = np.abs(df['R_avg_SUB_ATT'] - df['B_avg_SUB_ATT'])

features = ['Abs_Age_Dif', 'Abs_Reach_Dif', 'Abs_Win_Streak_Dif', 'title_bout', 
            'Is_Womens_Bout', 'Is_Opposite_Stance', 'Mean_Of_Finishing_Rate', 
            'Abs_Sig_Str_Dif', 'Abs_TD_Dif', 'Abs_Sub_Att_Dif']

# Data Split: Strict temporal split to prevent future data leakage into the training phase
train_data = df[df['date'].dt.year < 2026].dropna(subset=features + ['Is_Finish'])
test_data = df[(df['date'] >= '2026-01-01')].dropna(subset=features + ['Is_Finish'])

X_train = train_data[features]
y_train = train_data['Is_Finish']
X_test = test_data[features]
y_test = test_data['Is_Finish']

# Model Initialization and Training
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Evaluation and Output
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Training completed successfully.")
print(f"Model Accuracy on 2026 Blind Test Data: {accuracy * 100:.2f}%")

joblib.dump(model, 'ufc_mismatch_model.pkl')
