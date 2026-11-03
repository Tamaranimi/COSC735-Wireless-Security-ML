from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
X_train, y_train = joblib.load(ROOT / 'train_full.joblib')
feature_names = pd.read_csv(ROOT / 'AWID3_full_feature_names_v3.csv')['Feature'].to_numpy()

selector = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced_subsample',
)
selector.fit(X_train, y_train)

importance = selector.feature_importances_
order = np.argsort(importance)[::-1]
cumulative = np.cumsum(importance[order])
n_selected = int(np.searchsorted(cumulative, 0.95) + 1)
selected_idx = order[:n_selected]

selected = pd.DataFrame({
    'Feature': feature_names[selected_idx],
    'Importance': importance[selected_idx],
    'Cumulative_Importance': cumulative[:n_selected],
    'Rank': np.arange(1, n_selected + 1),
})
selected.to_csv(ROOT / 'AWID3_selected_features.csv', index=False)
joblib.dump(selected_idx, ROOT / 'AWID3_selected_feature_indices.joblib')
joblib.dump(selector, ROOT / 'AWID3_feature_selector_rf.joblib')

print('Full features:', len(feature_names))
print('Selected:', n_selected)
print('Reduction:', f'{(1 - n_selected/len(feature_names))*100:.2f}%')
print('Cumulative importance:', cumulative[n_selected-1])
