from pathlib import Path
from time import perf_counter
import copy
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    f1_score,
)

from run_paths import run_root, REPO
ROOT = run_root()
LABELS = ["Evil_Twin", "Normal", "RogueAP"]
LABEL_TO_INT = {label: i for i, label in enumerate(LABELS)}

# ---------------------------------------------------------------------
# Frozen 28 encoded features from the original final experiment.
# These are reconstructed by NAME so today's 30-feature selector output
# cannot contaminate this ablation.
# ---------------------------------------------------------------------
FROZEN_28 = [
    "categorical__wlan.tag_1-1-1-1-1",
    "numeric__wlan.fc.protected",
    "numeric__wlan_radio.duration",
    "categorical__wlan.tag_1-1-1-1-1-1-1-1-1-1-1-1-1",
    "numeric__wlan_radio.signal_dbm",
    "numeric__radiotap.timestamp.ts",
    "numeric__frame.len",
    "numeric__wlan_radio.data_rate",
    "numeric__wlan.duration",
    "numeric__wlan.fc.type",
    "numeric__radiotap.dbm_antsignal",
    "numeric__radiotap.mactime",
    "numeric__wlan_radio.timestamp",
    "numeric__wlan_radio.end_tsf",
    "numeric__wlan_radio.start_tsf",
    "numeric__frame.time_delta",
    "numeric__wlan.fc.subtype",
    "numeric__radiotap.datarate",
    "numeric__wlan_radio.phy",
    "categorical__radiotap.present.tsft_0-0-0",
    "numeric__radiotap.length",
    "numeric__frame.time_delta_displayed",
    "categorical__wlan.fc.ds_0x00000000",
    "categorical__wlan.fc.ds_0x00000002",
    "numeric__tcp.seq",
    "categorical__radiotap.present.tsft_1-0-0",
    "numeric__ip.ttl",
    "numeric__tcp.dstport",
]

REMOVE_6 = [
    "numeric__radiotap.timestamp.ts",
    "numeric__radiotap.mactime",
    "numeric__wlan_radio.timestamp",
    "numeric__wlan_radio.end_tsf",
    "numeric__wlan_radio.start_tsf",
    "numeric__tcp.seq",
]

ABLATION_22 = [f for f in FROZEN_28 if f not in REMOVE_6]

assert FROZEN_28 == pd.read_csv(REPO / "results" / "AWID3_selected_features.csv").sort_values("Rank")["Feature"].tolist()
assert len(FROZEN_28) == 28
assert len(REMOVE_6) == 6
assert len(ABLATION_22) == 22

# ---------------------------------------------------------------------
# Reconstruct exact indices from the freshly reproduced 252-feature set.
# ---------------------------------------------------------------------
feature_names = pd.read_csv(ROOT / "AWID3_full_feature_names_v3.csv")["Feature"].tolist()
assert len(set(feature_names)) == 252
assert len(feature_names) == 252, f"Expected 252 encoded features; found {len(feature_names)}"

missing_28 = [f for f in FROZEN_28 if f not in feature_names]
if missing_28:
    raise RuntimeError(
        "Frozen features missing from today's 252-feature matrix:\n" +
        "\n".join(missing_28)
    )

name_to_idx = {name: i for i, name in enumerate(feature_names)}
idx28 = np.array([name_to_idx[f] for f in FROZEN_28], dtype=int)
idx22 = np.array([name_to_idx[f] for f in ABLATION_22], dtype=int)

pd.DataFrame({"Feature": FROZEN_28}).to_csv(
    ROOT / "AWID3_frozen28_features_by_name.csv", index=False
)
pd.DataFrame({"Feature": ABLATION_22}).to_csv(
    ROOT / "AWID3_ablation22_features.csv", index=False
)
joblib.dump(idx28, ROOT / "AWID3_frozen28_feature_indices_by_name.joblib")
joblib.dump(idx22, ROOT / "AWID3_ablation22_feature_indices.joblib")

print("Verified encoded feature count:", len(feature_names))
print("Frozen original feature count:", len(idx28))
print("Ablation feature count:", len(idx22))
print("\nRemoved six features:")
for f in REMOVE_6:
    print("  -", f)

# ---------------------------------------------------------------------
# Load the exact train/validation/test matrices just reproduced by
# 02_prepare_features.py.
# ---------------------------------------------------------------------
X_train, y_train = joblib.load(ROOT / "train_full.joblib")
X_val, y_val = joblib.load(ROOT / "validation_full.joblib")
X_test, y_test = joblib.load(ROOT / "test_full.joblib")

assert X_train.shape == (162162, 252), X_train.shape
assert X_val.shape == (17044, 252), X_val.shape
assert X_test.shape == (33068, 252), X_test.shape

X_train_22 = X_train[:, idx22]
X_val_22 = X_val[:, idx22]
X_test_22 = X_test[:, idx22]

print(
    "\nAblation matrix shapes:",
    X_train_22.shape,
    X_val_22.shape,
    X_test_22.shape,
)

# ---------------------------------------------------------------------
# Classical models: EXACT same settings as original reduced models.
# ---------------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

knn = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    metric="minkowski",
    p=2,
    n_jobs=-1,
)

print("\nTraining RF Ablation22...")
t0 = perf_counter()
rf.fit(X_train_22, y_train)
rf_fit_seconds = perf_counter() - t0
joblib.dump(rf, ROOT / "rf_ablation22.joblib")
print("RF Ablation22 fit seconds:", rf_fit_seconds)

print("\nTraining KNN Ablation22...")
t0 = perf_counter()
knn.fit(X_train_22, y_train)
knn_fit_seconds = perf_counter() - t0
joblib.dump(knn, ROOT / "knn_ablation22.joblib")
print("KNN Ablation22 fit seconds:", knn_fit_seconds)

# ---------------------------------------------------------------------
# CNN: EXACT same architecture and training settings as 05_train_cnn.py
# ---------------------------------------------------------------------
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.head(self.net(x))


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


print("\nTraining CNN Ablation22...")
torch.manual_seed(42)

Xtr_tensor = torch.tensor(
    dense(X_train_22), dtype=torch.float32
).unsqueeze(1)
Xv_tensor = torch.tensor(
    dense(X_val_22), dtype=torch.float32
).unsqueeze(1)

ytr_int = torch.tensor(
    [LABEL_TO_INT[x] for x in y_train], dtype=torch.long
)
yv_int = np.array([LABEL_TO_INT[x] for x in y_val])

counts = np.bincount(ytr_int.numpy(), minlength=3)
weights = len(ytr_int) / (3 * counts)

print("CNN class counts:", counts.tolist())
print("CNN class weights:", weights.tolist())

cnn = CNN1D()
loss_fn = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32)
)
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.001)

loader = DataLoader(
    TensorDataset(Xtr_tensor, ytr_int),
    batch_size=256,
    shuffle=True,
)

best_state = None
best_f1 = -1.0
best_epoch = None
patience_left = 3

cnn_start = perf_counter()

for epoch in range(1, 16):
    cnn.train()

    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(cnn(xb), yb)
        loss.backward()
        optimizer.step()

    cnn.eval()
    with torch.no_grad():
        val_pred = cnn(Xv_tensor).argmax(1).cpu().numpy()

    val_macro_f1 = f1_score(
        yv_int, val_pred, average="macro"
    )

    print(
        "CNN Ablation22",
        "epoch", epoch,
        "val_macro_f1", val_macro_f1,
    )

    if val_macro_f1 > best_f1:
        best_f1 = val_macro_f1
        best_epoch = epoch
        best_state = copy.deepcopy(cnn.state_dict())
        patience_left = 3
    else:
        patience_left -= 1
        if patience_left == 0:
            print("Early stopping.")
            break

cnn_fit_seconds = perf_counter() - cnn_start
cnn.load_state_dict(best_state)
torch.save(cnn.state_dict(), ROOT / "cnn_ablation22.pt")

print("CNN best epoch:", best_epoch)
print("CNN best validation Macro F1:", best_f1)
print("CNN fit seconds:", cnn_fit_seconds)

# ---------------------------------------------------------------------
# Final held-out test evaluation: same calculations as script 06.
# Five timing repetitions are performed on THIS laptop.
# ---------------------------------------------------------------------
def macro_fpr(y_true, y_pred):
    values = []
    for label in LABELS:
        yt = np.asarray(y_true) == label
        yp = np.asarray(y_pred) == label
        fp = np.sum(~yt & yp)
        tn = np.sum(~yt & ~yp)
        values.append(fp / (fp + tn))
    return float(np.mean(values)), values


def evaluate(name, predict_fn, feature_count):
    timings = []
    pred = None

    for repeat in range(1, 6):
        t0 = perf_counter()
        pred = predict_fn()
        elapsed = perf_counter() - t0
        timings.append(elapsed)
        print(
            name,
            "timing repeat",
            repeat,
            "seconds",
            elapsed,
        )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_test,
        pred,
        labels=LABELS,
        average="weighted",
        zero_division=0,
    )

    mfpr, per_class_fpr = macro_fpr(y_test, pred)
    average_time = float(np.mean(timings))
    cm = confusion_matrix(y_test, pred, labels=LABELS)

    return {
        "Model": name,
        "Feature_Count": feature_count,
        "Accuracy": accuracy_score(y_test, pred),
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": f1,
        "Weighted_F1": weighted_f1,
        "Macro_FPR": mfpr,
        "Evil_Twin_FPR": per_class_fpr[0],
        "Normal_FPR": per_class_fpr[1],
        "RogueAP_FPR": per_class_fpr[2],
        "Average_Inference_Time_Seconds": average_time,
        "Median_Inference_Time_Seconds": float(np.median(timings)),
        "Latency_Per_Sample_ms": average_time / len(y_test) * 1000,
        "Confusion_Matrix": cm.tolist(),
        "Timing_Repeats_Seconds": timings,
    }


rows = []

rows.append(
    evaluate(
        "RF Ablation22",
        lambda: rf.predict(X_test_22),
        22,
    )
)

rows.append(
    evaluate(
        "KNN Ablation22",
        lambda: knn.predict(X_test_22),
        22,
    )
)

cnn.eval()
Xtest_tensor = torch.tensor(
    dense(X_test_22), dtype=torch.float32
).unsqueeze(1)


def cnn_predict():
    with torch.no_grad():
        out = cnn(Xtest_tensor).argmax(1).cpu().numpy()
    return np.array([LABELS[i] for i in out])


rows.append(
    evaluate(
        "CNN Ablation22",
        cnn_predict,
        22,
    )
)

# ---------------------------------------------------------------------
# Save new ablation outputs. ORIGINAL experiment files are not replaced.
# ---------------------------------------------------------------------
summary_rows = [
    {
        k: v
        for k, v in row.items()
        if k not in ["Confusion_Matrix", "Timing_Repeats_Seconds"]
    }
    for row in rows
]

pd.DataFrame(summary_rows).to_csv(
    ROOT / "AWID3_ABLATION22_TEST_RESULTS.csv",
    index=False,
)

with (ROOT / "AWID3_ABLATION22_DETAILS.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(
        {
            "Frozen_28_Features": FROZEN_28,
            "Removed_6_Features": REMOVE_6,
            "Ablation_22_Features": ABLATION_22,
            "RF_Fit_Seconds": rf_fit_seconds,
            "KNN_Fit_Seconds": knn_fit_seconds,
            "CNN_Fit_Seconds": cnn_fit_seconds,
            "CNN_Best_Epoch": best_epoch,
            "CNN_Best_Validation_Macro_F1": best_f1,
            "Results": rows,
        },
        f,
        indent=2,
    )

print("\n" + "=" * 78)
print("FINAL 22-FEATURE ABLATION RESULTS")
print("=" * 78)

for row in rows:
    print("\n", row["Model"])
    print("Accuracy:", row["Accuracy"])
    print("Macro F1:", row["Macro_F1"])
    print("Macro FPR:", row["Macro_FPR"])
    print("Latency ms/sample:", row["Latency_Per_Sample_ms"])
    print("Confusion Matrix:")
    for cm_row in row["Confusion_Matrix"]:
        print(" ", cm_row)

print("\nSaved:")
print("  AWID3_frozen28_features_by_name.csv")
print("  AWID3_ablation22_features.csv")
print("  AWID3_ablation22_feature_indices.joblib")
print("  rf_ablation22.joblib")
print("  knn_ablation22.joblib")
print("  cnn_ablation22.pt")
print("  AWID3_ABLATION22_TEST_RESULTS.csv")
print("  AWID3_ABLATION22_DETAILS.json")
