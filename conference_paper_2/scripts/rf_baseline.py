"""Random-forest baseline (Weber et al. 2019 setting: 50 trees, max_features=50) on the same
chronological split, tau* frozen on validation. Run from repo root."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data_loader import EllipticDatasetLoader  # noqa: E402
from src.evaluate import find_optimal_threshold  # noqa: E402
d = EllipticDatasetLoader().load(ROOT / "data/processed/elliptic_graph.pt")
X, y, t = d.x.numpy(), d.y.numpy(), d.time.numpy()
lab = y != -1
tr, va, te = lab & (t <= 34), lab & (t >= 35) & (t <= 40), lab & (t >= 41)
out = {}
for name, cols in [("RF (local features)", slice(0, 93)), ("RF (all features)", slice(0, 165))]:
    rf = RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=0).fit(X[tr][:, cols], y[tr])
    pv, pt = rf.predict_proba(X[va][:, cols])[:, 1], rf.predict_proba(X[te][:, cols])[:, 1]
    tau, _ = find_optimal_threshold(y[va], pv)
    pred = (pt >= tau).astype(int)
    out[name] = dict(tau=float(tau), f1=f1_score(y[te], pred), precision=precision_score(y[te], pred),
                     recall=recall_score(y[te], pred), auc=roc_auc_score(y[te], pt), auprc=average_precision_score(y[te], pt))
(ROOT / "artifacts/logs/rf_baseline.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
