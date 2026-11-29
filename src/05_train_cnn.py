from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

from run_paths import run_root, REPO
ROOT = run_root()
LABELS = ['Evil_Twin', 'Normal', 'RogueAP']
label_to_int = {label:i for i,label in enumerate(LABELS)}

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.20), nn.Linear(32, 3))
    def forward(self, x):
        return self.head(self.net(x))

def dense(x):
    return x.toarray() if hasattr(x, 'toarray') else np.asarray(x)

def train_one(Xtr, ytr, Xv, yv, out_path):
    torch.manual_seed(42)
    Xtr = torch.tensor(dense(Xtr), dtype=torch.float32).unsqueeze(1)
    Xv = torch.tensor(dense(Xv), dtype=torch.float32).unsqueeze(1)
    ytr_i = torch.tensor([label_to_int[x] for x in ytr], dtype=torch.long)
    yv_i = np.array([label_to_int[x] for x in yv])
    counts = np.bincount(ytr_i.numpy(), minlength=3)
    weights = len(ytr_i) / (3 * counts)
    model = CNN1D()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(Xtr, ytr_i), batch_size=256, shuffle=True)
    best_state, best_f1, patience_left = None, -1, 3
    for epoch in range(1, 16):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pred = model(Xv).argmax(1).cpu().numpy()
        score = f1_score(yv_i, pred, average='macro')
        print(out_path.name, 'epoch', epoch, 'val_macro_f1', score)
        if score > best_f1:
            best_f1 = score; best_state = copy.deepcopy(model.state_dict()); patience_left = 3
        else:
            patience_left -= 1
            if patience_left == 0: break
    model.load_state_dict(best_state); torch.save(model.state_dict(), out_path)

Xtr, ytr = joblib.load(ROOT / 'train_full.joblib')
Xv, yv = joblib.load(ROOT / 'validation_full.joblib')
idx = joblib.load(ROOT / 'AWID3_selected_feature_indices.joblib')
train_one(Xtr, ytr, Xv, yv, ROOT / 'cnn_full.pt')
train_one(Xtr[:,idx], ytr, Xv[:,idx], yv, ROOT / 'cnn_reduced.pt')
