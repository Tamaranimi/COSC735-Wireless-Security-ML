from pathlib import Path
import json
import pandas as pd

from run_paths import run_root, REPO
ROOT = run_root()
DATA = ROOT / "AWID3_EvilTwin_RogueAP_WithSource.csv"
MANIFEST = REPO / "split_manifest.json"

with MANIFEST.open() as f:
    manifest = json.load(f)

df = pd.read_csv(DATA, low_memory=False)

groups = {
    "train": set(manifest["train_groups"]),
    "validation": set(manifest["validation_groups"]),
    "test": set(manifest["test_groups"]),
}

assert not (groups["train"] & groups["validation"])
assert not (groups["train"] & groups["test"])
assert not (groups["validation"] & groups["test"])

splits = {
    name: df[df["SourceFile"].isin(source_files)].copy()
    for name, source_files in groups.items()
}

expected = {
    "train": {"rows": 162162, "Normal": 73976, "Evil_Twin": 87266, "RogueAP": 920},
    "validation": {"rows": 17044, "Normal": 15551, "Evil_Twin": 1297, "RogueAP": 196},
    "test": {"rows": 33068, "Normal": 16610, "Evil_Twin": 16264, "RogueAP": 194},
}

for name, part in splits.items():
    counts = part["Label"].value_counts().to_dict()
    assert len(part) == expected[name]["rows"]
    for label in ["Normal", "Evil_Twin", "RogueAP"]:
        assert counts.get(label, 0) == expected[name][label]
    part.to_csv(ROOT / f"AWID3_{name}.csv", index=False)
    print(name, len(part), counts, "sources=", part["SourceFile"].nunique())
