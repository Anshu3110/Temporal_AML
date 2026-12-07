# Response to Reviewers

**Paper:** Explainable Temporal Subgraph Learning for Multi-Pattern Cryptocurrency Laundering Detection

We thank the reviewers for their careful reading. Their comments led us to re-run the whole evaluation, and in doing so we found and corrected an implementation error that affected the headline result of the original submission (see Comment 9). Every number in the revised manuscript comes from the released code. The responses below follow the order of the comments.

---

**Comment 1: The abstract should be more concise and state purpose and contribution rather than numerical results.**

The abstract has been rewritten (about 170 words). It now states the problem, the framework, the evaluation protocol and the three diagnostic contributions, and it contains no numerical results.

**Comment 2: Fig. 4 shows named features (transaction_fee, input_count, …), but Elliptic's features are anonymised. Explain where the names come from.**

The reviewer is right. The names did not come from the dataset. They were labels we had assigned for display, and they have no basis in the data. Elliptic publishes only that the first 93 features are local and the remaining 72 are one-hop aggregates. We have removed every semantic name. Features are now referred to as `Local_k` and `Aggregated_k` throughout the paper and the code (Sect. 3.1). The original Fig. 4 has been replaced by a quantitative fidelity figure (see Comment 11).

**Comment 3: Formatting inconsistencies, alignment issues and typographical errors.**

The manuscript has been re-edited in full and rebuilt from the Springer `svproc` class.
- All tables were reset with `booktabs` and fit the text width with no overflow.
- Every symbol is defined once and used consistently. In particular, the time-encoding dimensions now match the implementation.
- Section cross-references and figure and table numbering were checked.
- The section structure follows the original submission (Sects. 1–6 with the same subsections), so the changes are easy to locate.
- The page count is 14, within the 15-page limit.

**Comment 4: Repeated affiliation and honorifics.**

The three identical affiliations have been merged into one, and "Dr" has been removed from all author names, following Springer style.

**Comment 5: Figures should be reformatted with readable labels, higher resolution and meaningful plots.**

All figures are new.
- **Figs. 1 and 2** are vector TikZ drawings. Fig. 1 now shows the actual structure of Elliptic, with all edges inside one time step and Δt = 0. The earlier version showed nonzero gaps that do not occur in the data. Fig. 2 now matches the implementation: ω ∈ ℝ^{d_T/2}, no phase term, output in ℝ^{64}.
- **Fig. 3** is a vector plot of test AUPRC with a chance line and seed error bars.
- **Fig. 4** is a vector plot of explanation fidelity against a random baseline.

**Comment 6: More relevant and recent citations; ensure all references are cited.**

We added 15 references, including:
- Elliptic++ (KDD 2023), Elliptic2 (KDD MLF 2024), Multi-GNN for directed multigraphs (AAAI 2024) and the IBM synthetic AML datasets (NeurIPS 2023)
- CAWN (ICLR 2021), GraphMixer (ICLR 2023), TGB (NeurIPS 2023) and JODIE (KDD 2019)
- the GNN-explainability survey (TPAMI 2023), GraphXAI (Sci. Data 2023) and PGExplainer (NeurIPS 2020)
- address clustering (IMC 2013), focal loss, PR-curve methodology and the FATF 2021 guidance

All 28 bibliography entries are cited in the text, checked with `scripts/check_citations.py`.

**Comment 7: The conclusion should acknowledge limitations and outline future research.**

A new Sect. 5.2, *Threats to Validity and Limitations*, lists five limitations. The conclusion restates the main ones and ends with a *Future work* paragraph giving five concrete directions.

**Comment 8: Novelty versus TGAT.**

We now state plainly (Sect. 2.2, Table 1) that TemporalAML does **not** propose a new time encoding: its encoder follows TGAT, and we compare it against a fixed-frequency variant in the style of GraphMixer. The contribution lies elsewhere:
1. multi-task supervision with laundering-typology heads
2. explanations computed on exactly the sampled computation graph used at inference, compiled into SAR drafts
3. an evaluation protocol that tests whether the temporal component carries signal at all, a question TGAT's benchmarks did not raise because their timestamps are fine-grained

**Comment 9: The proposed model achieves considerably lower AUPRC than GraphSAGE.**

Investigating this comment exposed an implementation error. The neighbour sampler required t_j < t_i. Because every Elliptic edge joins transactions in the same time step (Δt = 0), this returned **no neighbours for any node**, so the attention model was effectively an MLP. We corrected the sampler to t_j ≤ t_i, retrained every model under one protocol, and report the attention variants over three seeds (Tables 3 and 4).
- All three attention variants now clearly outperform GraphSAGE: AUPRC 0.44–0.49 against 0.147. At its frozen threshold, TemporalAML raises 174 false alarms (1.8% of licit traffic) while recovering 41% of illicit transactions.
- The variant **without** a time encoding is the best attention model. This agrees with our analysis that Δt = 0 reduces any time encoding to a constant (Sect. 5.1).
- To address practical effectiveness directly, we added a random-forest baseline on the same split. It outperforms all graph models (AUPRC 0.635), which reproduces Weber et al. (2019). We report this openly and discuss what it implies (Sect. 4.2, *Practical effectiveness*). The paper's claims now rest on the framework and the evaluation diagnostics, not on raw accuracy.

**Comment 10: Clarity on typology label generation, threshold calibration and chronological splitting.**

- *Splitting* (Sect. 3.1, Table 2): exact time steps, transaction counts, labelled and illicit counts per split, and the role of each split. Because all edges are within a single time step, no edge crosses a split boundary, so the test setting is inductive by construction. We also corrected the original text: the features are used as released, already standardised by the provider. We do not fit a scaler, and the original claim that one was fitted on the training split was wrong. The split sizes in the original submission were also wrong and have been corrected.
- *Typology labels* (Sect. 3.3): exact rules, parameters and per-split prevalence for the layering and smurfing labels. We explain why circular-transfer labels cannot exist on a UTXO transaction graph, and why that head was removed.
- *Threshold calibration* (Sect. 4.1): τ* is chosen from a 91-point grid on [0.05, 0.95] to maximise **validation** F1 (time steps 35–40), then frozen before the test split is scored. The original text wrongly called this the "training set", and its table repeated the τ = 0.5 values in the τ* column. Both errors are fixed.

**Comment 11: Smurfing label circularity, and quantitative evaluation of explanation fidelity and regulatory usefulness.**

We ran two new experiments, both reproducible with `scripts/revision_experiments.py`.
- *Label circularity* (Sect. 4.4, Table 6):
  - A logistic probe that never sees the graph recovers the smurfing labels from node features with AUC 0.972. It still reaches 0.966 after removing every feature correlated with degree (|ρ| ≥ 0.2), so the circularity is confirmed: degree information is spread across many features.
  - Smurfing-positive transactions are *less* often illicit than the rest (0.8% vs. 5.4%), and both typology heads predict the illicit label at chance level (AUC 0.52 and 0.46).
  - We therefore present the typology heads as structural descriptors, not as evidence of laundering.
- *Explanation fidelity* (Sect. 4.5, Table 7, Fig. 4): Fid⁺ and Fid⁻ for 72 correctly flagged illicit transactions, each compared with a random selection of the same size. The result is negative: GNNExplainer's selections are not more faithful than random ones, and removing all edges changes the prediction by only 0.056 on average. The manuscript states this and cautions against presenting these attributions in a SAR as the model's reasons.
- *Regulatory usefulness* would need a study with compliance officers. This was not possible within the revision period, so it is listed as a limitation and as future work.
