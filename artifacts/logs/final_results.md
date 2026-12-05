# 🔬 TemporalAML Comprehensive Benchmark Results

**Evaluation Dataset:** Elliptic Bitcoin Dataset — Test Split (Time Steps 41–49)
**Test Set Size:** 9,973 labeled transactions (524 Illicit, 9,449 Licit)

> **Methodology Note on Threshold Selection:**  
> Decision threshold $\tau^*$ is calibrated exclusively to maximize F1 on the chronological validation split (time steps 35–40) and frozen before test evaluation. Ground-truth test labels are never observed during threshold calibration.

## 1. Overall Illicit Class Detection Performance

| Model                           |   F1 (tau=0.50) |   F1 (tau* val) |   Val tau* |   Precision |   Recall |   AUC-ROC |     AUPRC |
|:--------------------------------|----------------:|----------------:|-----------:|------------:|---------:|----------:|----------:|
| RuleBasedHeuristic              |        0.121315 |        0.144578 |       0.76 |   0.0789335 | 0.858779 |  0.653865 | 0.0753603 |
| GCN (2-layer)                   |        0.176837 |        0.181924 |       0.74 |   0.130616  | 0.299618 |  0.735304 | 0.118843  |
| GraphSAGE (2-layer)             |        0.204114 |        0.215932 |       0.58 |   0.136993  | 0.509542 |  0.784729 | 0.146921  |
| LSTM-GNN (GCN+LSTM)             |        0.213564 |        0.244444 |       0.51 |   0.180657  | 0.377863 |  0.740024 | 0.174498  |
| Static-TGAT (Fixed Fourier)     |        0.447635 |        0.494331 |       0.6  |   0.608939  | 0.416031 |  0.851169 | 0.482182  |
| TemporalAML (Ablation: No Time) |        0.5311   |        0.530612 |       0.51 |   0.71521   | 0.421756 |  0.862762 | 0.482214  |
| TemporalAML (Learnable Fourier) |        0.47557  |        0.469298 |       0.51 |   0.551546  | 0.408397 |  0.821052 | 0.405204  |

---

## 2. TemporalAML Per-Pattern Typology Performance

| Pattern Typology     |   Tau* |   F1-Score |   Precision |   Recall |   AUC-ROC |    AUPRC |
|:---------------------|-------:|-----------:|------------:|---------:|----------:|---------:|
| Layering Chain       |   0.53 |   0.669393 |    0.640709 | 0.700766 |  0.877782 | 0.705583 |
| Smurfing Structuring |   0.53 |   0.725543 |    0.729508 | 0.721622 |  0.984944 | 0.797159 |

---

## 3. Statistical Significance Audit: TemporalAML vs Static-TGAT

- **Method:** Paired Bootstrap Resampling (1,000 iterations)
- **Observed F1 (TemporalAML):** `0.4693`
- **Observed F1 (Static-TGAT):** `0.4943`
- **Mean F1 Delta (ΔF1):** `-0.0246`
- **95% Confidence Interval on ΔF1:** `[-0.0492, +0.0002]`
- **Empirical p-value (H₀: ΔF1 ≤ 0):** `0.9720`
- **Significance Verdict:** **Difference not strictly bounded above zero at α=0.05**
