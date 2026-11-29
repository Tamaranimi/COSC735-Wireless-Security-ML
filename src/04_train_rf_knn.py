from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from run_paths import run_root, REPO
ROOT = run_root()
X_train, y_train = joblib.load(ROOT / 'train_full.joblib')
selected_idx = joblib.load(ROOT / 'AWID3_selected_feature_indices.joblib')
X_train_reduced = X_train[:, selected_idx]

models = {
    'rf_full': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
    'rf_reduced': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
    'knn_full': KNeighborsClassifier(n_neighbors=5, weights='distance', metric='minkowski', p=2, n_jobs=-1),
    'knn_reduced': KNeighborsClassifier(n_neighbors=5, weights='distance', metric='minkowski', p=2, n_jobs=-1),
}

models['rf_full'].fit(X_train, y_train)
models['rf_reduced'].fit(X_train_reduced, y_train)
models['knn_full'].fit(X_train, y_train)
models['knn_reduced'].fit(X_train_reduced, y_train)

for name, model in models.items():
    joblib.dump(model, ROOT / f'{name}.joblib')
    print('saved', name)
