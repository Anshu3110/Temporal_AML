"""Reviewer-revision experiments (comment 11): explanation fidelity and
smurfing label-circularity checks for the trained TemporalAML checkpoint.

Run from repo root:  .venv/bin/python conference_paper_2/scripts/revision_experiments.py
Writes artifacts/logs/revision_experiments.json and Figures/fig4_fidelity.pdf.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data_loader import EllipticDatasetLoader  # noqa: E402
from src.evaluate import find_optimal_threshold  # noqa: E402
from src.explain import get_feature_name, optimize_explanation_masks  # noqa: E402
from src.models import MultiTaskHead, TemporalNeighborSampler, TGATEncoder  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
OPEN, SHUT = 30.0, -30.0  # sigmoid(+-30) ~ 1 / 0: hard keep / hard drop of an edge
N_EXPLAIN, K_EDGES, K_FEATS, N_RANDOM = 100, 1, 10, 5  # median computation graph has 2 edges

data = EllipticDatasetLoader().load(ROOT / "data/processed/elliptic_graph.pt")
x, t_all, y = data.x, data.time.float(), data.y
sampler = TemporalNeighborSampler(data.edge_index, t_all[data.edge_index[0]], num_neighbors=20)
enc = TGATEncoder(in_dim=x.shape[1], hidden_dim=128, time_dim=64, num_layers=2, num_heads=4,
                  max_neighbors=20, time_encoder_type="learnable", sampler=sampler)
head = MultiTaskHead(128, 64)
ck = torch.load(ROOT / "artifacts/models/temporalaml_best.pth", map_location="cpu", weights_only=False)
enc.load_state_dict(ck["encoder_state_dict"]); head.load_state_dict(ck["head_state_dict"])
enc.eval(); head.eval()

val = (t_all >= 35) & (t_all <= 40) & (y != -1)
test = (t_all >= 41) & (y != -1)
train = (t_all <= 34)


@torch.no_grad()
def predict(nodes):
    out = [[], [], []]
    for i in range(0, len(nodes), 1024):
        b = nodes[i:i + 1024]
        for o, p in zip(out, head(enc(x, b, t_all[b]))):
            o.append(p)
    return [torch.cat(o).numpy() for o in out]


val_idx, test_idx = val.nonzero().squeeze(1), test.nonzero().squeeze(1)
pv = predict(val_idx)
pt = predict(test_idx)
tau, _ = find_optimal_threshold(y[val_idx].numpy(), pv[0])


# ---------------- 1. Explanation fidelity (illicit head) ----------------
@torch.no_grad()
def prob_with(node, em1, em2, feat):
    """Forward pass of the 2-hop computation graph with hard edge/feature masks.
    Mirrors optimize_explanation_masks so a fully open mask equals inference."""
    nt, tt = torch.tensor([node]), t_all[[node]]
    n1, t1, m1 = sampler.sample_batch(nt, tt)
    n1f, t1f = n1.view(-1), t1.view(-1)
    n2, t2, m2 = sampler.sample_batch(n1f, t1f)
    h0 = enc.feat_proj(feat.unsqueeze(0))
    h1 = enc.layers[0](h_target=enc.feat_proj(x[n1f]), t_target=t1f, h_neighbors=enc.feat_proj(x[n2]),
                       t_neighbors=t2, mask=m2, edge_mask=em2).view(1, n1.shape[1], enc.hidden_dim)
    h2 = enc.layers[1](h_target=h0, t_target=tt, h_neighbors=h1, t_neighbors=t1, mask=m1, edge_mask=em1)
    return torch.sigmoid(head.head_illicit(h2).squeeze()).item()


def masks_from(keep, shape1, shape2):
    flat = torch.full((shape1[1] + shape2[0] * shape2[1],), SHUT)
    flat[keep] = OPEN
    return flat[:shape1[1]].view(shape1), flat[shape1[1]:].view(shape2)


flagged = test_idx[(pt[0] >= tau) & (y[test_idx].numpy() == 1)]
chosen = flagged[torch.from_numpy(rng.permutation(len(flagged))[:N_EXPLAIN])]
train_mean = x[train].mean(0)
rows, sizes, t0 = [], [], time.time()
for node in chosen.tolist():
    r = optimize_explanation_masks(enc, head.head_illicit, x, sampler, node, float(t_all[node]))
    m1, m2 = r["mask_1"][None, :], r["mask_2"]
    valid = np.concatenate([m1.ravel(), m2.ravel()]).astype(bool)
    score = np.concatenate([r["edge_mask_hop1"].ravel(), r["edge_mask_hop2"].ravel()])
    n_edges = int(valid.sum())
    sizes.append(n_edges)
    if n_edges <= K_EDGES:  # edge fidelity undefined without an edge to leave out
        continue
    vidx = np.flatnonzero(valid)
    top = vidx[np.argsort(-score[vidx])[:K_EDGES]]
    s1, s2 = tuple(m1.shape), tuple(m2.shape)
    p_full = prob_with(node, *masks_from(vidx, s1, s2), x[node])
    p_keep = prob_with(node, *masks_from(top, s1, s2), x[node])
    p_drop = prob_with(node, *masks_from(np.setdiff1d(vidx, top), s1, s2), x[node])
    p_noedge = prob_with(node, *masks_from(np.array([], dtype=int), s1, s2), x[node])
    rk, rd = [], []
    for _ in range(N_RANDOM):
        rnd = rng.choice(vidx, K_EDGES, replace=False)
        rk.append(prob_with(node, *masks_from(rnd, s1, s2), x[node]))
        rd.append(prob_with(node, *masks_from(np.setdiff1d(vidx, rnd), s1, s2), x[node]))
    # feature deletion: replace the top-k features of the target node by their train mean
    fm = r["feat_mask"]
    topf = np.argsort(-fm)[:K_FEATS]
    fx = x[node].clone(); fx[topf] = train_mean[topf]
    p_fdrop = prob_with(node, *masks_from(vidx, s1, s2), fx)
    rf = []
    for _ in range(N_RANDOM):
        rnd = rng.choice(len(fm), K_FEATS, replace=False)
        fx = x[node].clone(); fx[rnd] = train_mean[rnd]
        rf.append(prob_with(node, *masks_from(vidx, s1, s2), fx))
    rows.append(dict(node=node, n_edges=n_edges, p_full=p_full,
                     fid_plus=p_full - p_drop, all_edges_removed=p_full - p_noedge, fid_minus=p_full - p_keep,
                     rand_fid_plus=p_full - np.mean(rd), rand_fid_minus=p_full - np.mean(rk),
                     feat_fid_plus=p_full - p_fdrop, rand_feat_fid_plus=p_full - np.mean(rf),
                     edge_mask_std=float(score[vidx].std()), feat_mask_std=float(fm.std()),
                     binary_frac=float(((score[vidx] < 0.1) | (score[vidx] > 0.9)).mean())))
secs = (time.time() - t0) / max(len(chosen), 1)


def ms(k):
    v = np.array([r[k] for r in rows])
    return [float(v.mean()), float(v.std())]


fidelity = {k: ms(k) for k in rows[0] if k != "node"}
fidelity.update(n_explained=len(rows), n_flagged=int(len(flagged)), k_edges=K_EDGES, k_feats=K_FEATS,
                tau_star=float(tau), seconds_per_explanation=secs,
                sparsity=float(np.mean([1 - K_EDGES / r["n_edges"] for r in rows])),
                comp_graph_edges_percentiles_0_25_50_75_100=np.percentile(sizes, [0, 25, 50, 75, 100]).tolist(),
                frac_comp_graph_no_edges=float(np.mean(np.array(sizes) == 0)))

# Figure 4: explainer fidelity vs a random selection of the same size
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42})  # match the paper's Computer Modern
labels = ["Fid$^{+}$ (edge)", "Fid$^{-}$ (edge)", "Fid$^{+}$ (top-10 features)"]
expl = [fidelity[k] for k in ("fid_plus", "fid_minus", "feat_fid_plus")]
rand = [fidelity[k] for k in ("rand_fid_plus", "rand_fid_minus", "rand_feat_fid_plus")]
pos, w = np.arange(3), 0.38
fig, ax = plt.subplots(figsize=(4.8, 2.6), dpi=300)
ax.bar(pos - w / 2, [m for m, _ in expl], w, yerr=[sd for _, sd in expl], capsize=2, color="#4a6fa5",
       label="GNNExplainer selection")
ax.bar(pos + w / 2, [m for m, _ in rand], w, yerr=[sd for _, sd in rand], capsize=2, color="#c9c9c9",
       label="Random selection (same size)")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(pos, labels)
ax.set_ylabel("Change in $p_{illicit}$")
ax.legend(fontsize=7, frameon=False, loc="upper right")
ax.set_title(f"n = {len(rows)} correctly flagged illicit test transactions", fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "conference_paper_2/Figures/fig4_fidelity.pdf")

# ---------------- 2. Smurfing label circularity ----------------
ys = torch.load(ROOT / "data/processed/pattern_labels.pt")["y_smurf"].numpy().astype(int)
yl = torch.load(ROOT / "data/processed/pattern_labels.pt")["y_lay"].numpy().astype(int)
N = x.shape[0]
src, dst = data.edge_index
deg = np.maximum(np.bincount(src.numpy(), minlength=N), np.bincount(dst.numpy(), minlength=N))
X = x.numpy()
tr, te = train.numpy(), (t_all >= 41).numpy()
rho = np.array([spearmanr(X[tr][::5, j], deg[tr][::5]).statistic for j in range(X.shape[1])])
rho = np.nan_to_num(rho)


def probe(cols):
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr][:, cols], ys[tr])
    p = clf.predict_proba(X[te][:, cols])[:, 1]
    return {"auc": float(roc_auc_score(ys[te], p)), "auprc": float(average_precision_score(ys[te], p))}


all_cols = np.arange(X.shape[1])
circ = {
    "label_rate_test": float(ys[te].mean()),
    "degree_only_auc": float(roc_auc_score(ys[te], deg[te])),
    "max_abs_spearman_feature_vs_degree": float(np.abs(rho).max()),
    "top_degree_features": [[get_feature_name(int(j)), float(rho[j])] for j in np.argsort(-np.abs(rho))[:5]],
    "probe_all_features": probe(all_cols),
}
for thr in (0.3, 0.2, 0.1):
    keep = all_cols[np.abs(rho) < thr]
    circ[f"probe_drop_abs_rho_ge_{thr}"] = dict(probe(keep), n_features=int(len(keep)))
# external validity: do typology labels / head scores carry illicit signal?
yt = y[test_idx].numpy()
ti = test_idx.numpy()
circ["illicit_rate_smurf1"] = float(yt[ys[ti] == 1].mean())
circ["illicit_rate_smurf0"] = float(yt[ys[ti] == 0].mean())
circ["illicit_rate_lay1"] = float(yt[yl[ti] == 1].mean())
circ["illicit_rate_lay0"] = float(yt[yl[ti] == 0].mean())
circ["p_smurf_vs_illicit_auc"] = float(roc_auc_score(yt, pt[2]))
circ["p_lay_vs_illicit_auc"] = float(roc_auc_score(yt, pt[1]))
circ["p_illicit_auc_check"] = float(roc_auc_score(yt, pt[0]))
circ["p_illicit_auprc_check"] = float(average_precision_score(yt, pt[0]))

out = {"fidelity": fidelity, "smurf_circularity": circ}
(ROOT / "artifacts/logs/revision_experiments.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
# self-check: an all-open mask must reproduce plain inference
assert abs(rows[0]["p_full"] - float(predict(torch.tensor([rows[0]["node"]]))[0][0])) < 1e-4
