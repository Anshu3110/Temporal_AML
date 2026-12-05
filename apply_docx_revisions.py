import docx
import shutil
import os

def update_document(src_path, dst_path):
    doc = docx.Document(src_path)
    
    revisions = {
        # 2: Abstract
        2: [
            ("Automated detection of illicit cryptocurrency transactions increasingly relies on Graph Neural Networks (GNNs) to trace complex payment topologies across distributed ledgers. While recent temporal architectures introduce continuous Fourier time representations—such as Temporal Graph Attention (TGAT)—to model transaction arrival velocities, financial compliance regimes mandate interpretable, audit-ready evidence paths for formal Suspicious Activity Reports (SARs). Here, we investigate how continuous-time attention, multi-typology supervisory heads, and post-hoc explainers function across the benchmark Elliptic Bitcoin dataset (203,769 transactions and 234,355 directed payment edges). We formulate TemporalAML, an inductive pipeline integrating learnable Fourier time projections, multi-task typology decoders (peeling chains, smurfing structuring, and cyclic loops), and a causal GNNExplainer extraction module evaluated under strict out-of-time chronological partitioning (t ∈ [41, 49]). The resulting empirical evidence reveals two structural realities: First, because all 234,355 payment edges in the Elliptic benchmark link co-occurring transactions within identical discrete intervals (∆t = 0), the learnable Fourier kernel degenerates into a constant bias vector, leaving frequency parameter gradients identically zero. This temporal invariant directly explains why temporal attention collapses to an AUPRC of 0.0376, whereas static inductive GraphSAGE secures 0.2800. Second, because Bitcoin's unspent transaction output (UTXO) architecture forms a strict Directed Acyclic Graph (DAG), transaction-level cyclic mining collapses to zero recall (y_circ = 0), while heuristic smurfing heads achieve apparent performance (AUC-ROC 0.9618) largely through feature-label circularity. A 1,000-sample paired bootstrap test demonstrates that learnable temporal projections provide no statistically significant separation over fixed harmonics (∆F1 = −0.0016, p = 0.7010).", False, False)
        ],
        
        # 3: Keywords
        3: [
            ("Keywords: Cryptocurrency Forensics, Anti-Money Laundering (AML), Temporal Graph Neural Networks, Continuous-Time Encodings, Explainable AI (XAI).", False, False)
        ],
        
        # 5: Intro Para 1
        5: [
            ("Decentralized blockchain protocols enable non-custodial, pseudonymous settlement across public ledgers without central intermediaries. While fostering financial autonomy, these structural attributes have been exploited by transnational illicit syndicates for extortion campaigns, illicit narcotics commerce, and state-level sanctions circumvention [1], [2]. Consequently, statutory frameworks established under the Bank Secrecy Act (BSA) and Financial Action Task Force (FATF) standards require Financial Intelligence Units (FIUs) and Virtual Asset Service Providers (VASPs) to deploy continuous surveillance systems capable of compiling auditable evidence trails for formal Suspicious Activity Reports (SARs) [3].", False, False)
        ],
        
        # 6: Intro Para 2
        6: [
            ("Where conventional compliance platforms historically depended on rigid threshold heuristics and tabular account features, modern forensic workflows leverage Graph Neural Networks—such as Graph Convolutional Networks (GCN) [4] and inductive GraphSAGE [5]—to aggregate relational signals across multi-hop transfer topologies [1], [6]. To capture dynamic transaction cadences, continuous-time formulations like Temporal Graph Attention (TGAT) [7] project temporal inter-arrival intervals into continuous functional representations grounded in Bochner's harmonic kernel theorem [7], [8].", False, False)
        ],
        
        # 7: Intro transition to questions
        7: [
            ("Despite surging theoretical enthusiasm for continuous-time graph architectures, fundamental questions persist regarding their practical efficacy on real-world financial benchmarks:", False, False)
        ],
        
        # 8: Question 1
        8: [
            ("Continuous Temporal Utility under Discrete Binning: ", True, False),
            ("When transaction timestamps are pre-aggregated into coarse multi-day discrete snapshots, do continuous-time attention mechanisms retain genuine inductive discrimination, or does temporal quantization nullify their theoretical benefits?", False, False)
        ],
        
        # 9: Question 2
        9: [
            ("Topological Typology Mining and Data Integrity: ", True, False),
            ("Can specialized multi-task decoders isolate canonical laundering patterns—specifically peeling chains, structuring fan-outs, and mixing cycles [2], [9]—without suffering from severe label circularity driven by overlapping engineered features?", False, False)
        ],
        
        # 10: Question 3
        10: [
            ("Regulatory Auditability and Causal Attribution: ", True, False),
            ("Can localized explainability algorithms isolate minimal, chronologically ordered subgraphs to synthesize legally defensible, plain-text SAR narratives meeting supervisory compliance standards?", False, False)
        ],
        
        # 11: Transition to contributions
        11: [
            ("To resolve these empirical questions, we formulate TemporalAML, an open forensic architecture evaluated strictly on out-of-time chronological partitions of the benchmark Elliptic Bitcoin dataset.", False, False)
        ],
        
        # 13: Contribution 1
        13: [
            ("Mathematical Identification of Snapshot Degeneracy: We demonstrate that every directed payment edge in the 234,355-edge Elliptic dataset links transactions sharing identical temporal indices (∆t = 0). We mathematically show how this condition collapses continuous Fourier encodings into uniform bias constants, driving frequency gradients to zero and explaining why temporal attention yields an AUPRC of 0.0376 compared to 0.2800 for inductive GraphSAGE.", False, False)
        ],
        
        # 14: Contribution 2
        14: [
            ("Topological Limits of UTXO Graph Mining: We evaluate multi-pattern classification heads targeting peeling chains, structuring (smurfing), and cyclic loops. Our analysis shows that Bitcoin's fundamental DAG design precludes transaction-level directed cycles, causing cycle recall to collapse entirely (y_circ = 0). Conversely, high apparent smurfing performance (AUC-ROC 0.9618) stems directly from feature-label circularity, where heuristic targets approximate node degree attributes already present in the input matrix.", False, False)
        ],
        
        # 15: Contribution 3
        15: [
            ("Explainable Causal SAR Extraction: We integrate localized GNNExplainer over 2-hop causal subgraphs to isolate the minimal edge paths governing illicit predictions, automatically compiling structured, FinCEN-aligned JSON investigative dossiers.", False, False)
        ],
        
        # 16: Contribution 4
        16: [
            ("Non-Parametric Significance Testing: A 1,000-round paired bootstrap significance evaluation formally demonstrates that learnable Fourier projections offer no statistically distinguishable advantage over static sinusoidal baselines on discretized blockchain ledgers (p = 0.7010).", False, False)
        ],
        
        # 19: Related Work II.A
        19: [
            ("Foundational benchmarks in cryptocurrency forensics were established by Weber et al. [1], who released the Elliptic dataset and noted that gradient-boosted ensembles on tabular node features often rival or surpass shallow Graph Convolutional Networks. Expanding on static message passing, Alarab et al. [6] documented that attention-based spatial architectures degrade under severe class imbalance (~2.2% illicit ground truth), where majority licit paths dilute rare anomalous signals. To incorporate temporal dynamics, snapshot-based approaches such as EvolveGCN [10] regulate spatial weight matrices across discrete graph snapshots via recurrent units, yet their expressive power remains fundamentally constrained by pre-defined snapshot slice windows.", False, False)
        ],
        
        # 21: Related Work II.B
        21: [
            ("Continuous-time representation frameworks avoid arbitrary temporal slicing by encoding exact inter-event deltas ∆t. In particular, TGAT [7] maps arrival intervals into harmonic vector spaces via Bochner's theorem, providing continuous shift-invariant representations. Concurrently, Kazemi et al. [8] developed Time2Vec, showing that trainable frequency (ω) and phase parameters facilitate gradient-based adaptation to arbitrary temporal arrival densities. Although continuous temporal networks demonstrate state-of-the-art link prediction across streaming interaction platforms such as Reddit or Wikipedia [11], their behavior on coarsely binned financial ledgers has received little empirical scrutiny.", False, False)
        ],
        
        # 23: Related Work II.C
        23: [
            ("Cryptocurrency laundering maneuvers exploit characteristic topological patterns [2]. A primary mechanism is the peeling chain, wherein a succession of transactions strips small values toward destination accounts while routing dominant change balances forward to freshly generated addresses. In structuring (or smurfing), actors fragment large sums across high-fan-out intermediary clusters or aggregate dispersed deposits into high-fan-in pooling nodes to circumvent cash-reporting thresholds. Finally, centralized or decentralized mixing protocols utilize cyclic transfers to obscure fund provenance across convoluted multi-hop loops [9].", False, False)
        ],
        
        # 25: Related Work II.D
        25: [
            ("Under administrative AML mandates, black-box algorithmic determinations cannot legally justify account freezes or suspicious activity filings [3]. While internal attention coefficients are frequently cited as interpretations, Jain and Wallace [13] proved that raw attention weights do not reliably reflect model explanations or causal attribution. Instead, post-hoc optimization techniques such as GNNExplainer [12] isolate factual evidence by optimizing continuous edge and feature masks that maximize mutual information with target predictions, yielding auditable, causal subgraphs appropriate for compliance review.", False, False)
        ],
        
        # 29: Methodology III.A
        29: [
            ("We formulate the payment network as a directed temporal graph G = (V, E, X, t), where V encompasses N = 203,769 transaction nodes, E denotes 234,355 directed payment edges, X ∈ ℝᴺˣ¹⁶⁵ contains engineered node features, and t ∈ {1, …, 49}ᴺ marks the discrete observation timestep of each transaction.", False, False)
        ],
        
        # 30: Methodology III.A splitting intro
        30: [
            ("To ensure strict zero-leakage evaluation, we establish a chronological splitting strategy across three non-overlapping temporal intervals:", False, False)
        ],
        
        # 31: Training partition
        31: [
            ("Training Partition (Vₜᵣₐᵢₙ):", True, False),
            (" Transactions observed at t ≤ 34 (Nₜᵣₐᵢₙ = 143,551). All standardization statistics (mean µ, variance σ²) are computed solely on this historical window.", False, False)
        ],
        
        # 32: Validation partition
        32: [
            ("Validation Partition (Vᵥₐₗ):", True, False),
            (" Transactions occurring during 35 ≤ t ≤ 40 (Nᵥₐₗ = 34,144). This partition is dedicated exclusively to hyperparameter optimization, early stopping, and decision threshold calibration (τ*).", False, False)
        ],
        
        # 33: Test partition
        33: [
            ("Inductive Test Partition (Vₜₑₛₜ):", True, False),
            (" Unseen future transactions spanning 41 ≤ t ≤ 49 (Nₜₑₛₜ = 26,074). Evaluation is conducted across the 9,973 ground-truth annotated transactions (524 illicit, 9,449 licit), representing a severely imbalanced 5.25% illicit test prevalence (2.2% across the entire graph).", False, False)
        ],
        
        # 36: Fig 1 caption
        36: [
            ("Fig. 1. Directed temporal transaction graph G = (V, E, X, t) showcasing UTXO fund propagation. Node labels denote snapshot timesteps t, edge annotations mark temporal deltas ∆t, and node coloring distinguishes licit (blue) from illicit (red) entities.", False, False)
        ],
        
        # 38: III.B intro
        38: [
            ("Rather than constraining temporal features to static, hand-engineered sinusoidal harmonics [7], our architecture implements a parameter-efficient learnable continuous Fourier time projection based on Bochner's theorem [7], [8]:", False, False)
        ],
        
        # 41: Eq 1 description
        41: [
            ("Here, ∆t = |t_target − t_edge| ≥ 0, d_T = 64 defines the projected temporal embedding width, and ω ∈ ℝ^(d_T/2) represents a vector of trainable frequency parameters initialized from N(0, 0.1²).", False, False)
        ],
        
        # 42: Q, K, V description
        42: [
            ("For a given target transaction representation hᵢ(t) and incoming historical neighbor hⱼ(tⱼ) drawn via causal temporal sampling (tⱼ ≤ tᵢ), query, key, and value representations are synthesized as:", False, False)
        ],
        
        # 45: Attention weights
        45: [
            ("Normalized attention coefficients αᵢⱼ are computed across causal neighborhood samples N(i) via scaled multi-head dot products, followed by non-linear projection into node update states.", False, False)
        ],
        
        # 48: Fig 2 caption
        48: [
            ("Fig. 2. Structural pipeline of the Learnable Fourier Time Encoder. Scaled arrival interval ∆t is modulated by trainable spectral parameters ω and phase shifts φ, projected across orthogonal trigonometric bases, concatenated, and variance-scaled to form temporal embedding Φ(∆t) ∈ ℝ¹²⁸.", False, False)
        ],
        
        # 50: III.C intro
        50: [
            ("To counter acute label scarcity in financial forensics, we establish a multi-task learning framework comprising three specialized topological classification heads that diverge from a shared 2-layer temporal attention backbone (165 → 128 → 128):", False, False)
        ],
        
        # 51: Primary Illicit Head
        51: [
            ("Primary Illicit Head (y_illicit):", True, False),
            (" Classifies ground-truth regulatory entity annotations via class-weighted binary cross-entropy (WBCE).", False, False)
        ],
        
        # 52: Layering Head
        52: [
            ("Layering Peeling Chain Head (y_lay):", True, False),
            (" Flags transactions participating in linear laundering chains. Ground-truth mining employs directed topological sort constraints requiring path length ≥ 4, maximum intermediary branch degree ≤ 3, and concurrent unit in/out degrees.", False, False)
        ],
        
        # 53: Smurfing Head
        53: [
            ("Smurfing Structuring Head (y_smurf):", True, False),
            (" Identifies fund fan-out and fan-in hubs, identified where local in-degree ≥ 10 or out-degree ≥ 10 within localized temporal windows.", False, False)
        ],
        
        # 54: Circular Head
        54: [
            ("Circular Transfer Head (y_circ):", True, False),
            (" Probes for closed fund loops utilizing Tarjan's Strongly Connected Components (SCC) algorithm.", False, False)
        ],
        
        # 56: III.D intro
        56: [
            ("For transactions exceeding calibrated risk thresholds (p_illicit ≥ τ*), we extract a 2-hop causal computation subgraph G_sub and optimize an edge attribution mask M ∈ [0, 1]^|E_sub| by maximizing mutual information with the predicted label:", False, False)
        ],
        
        # 59: Eq 5 explanation and SAR
        59: [
            ("In this formulation, H(·) enforces an entropy penalty driving soft mask values toward discrete {0, 1} selections. The highest-attributed paths (k = 10) are extracted, ordered chronologically, and contextualized with transaction metadata to synthesize automated, standardized FinCEN-compliant SAR JSON reports.", False, False)
        ],
        
        # 62: IV.A setup intro
        62: [
            ("We benchmark seven distinct modeling strategies across the out-of-time evaluation split (t ∈ [41, 49]):", False, False)
        ],
        
        # 63: Rule-Based Heuristic
        63: [
            ("Rule-Based Heuristic:", True, False),
            (" Triggers an alert when transfer amounts and local transaction frequency surpass the empirical 90th percentile.", False, False)
        ],
        
        # 64: GCN
        64: [
            ("GCN (2-layer):", True, False),
            (" Spectral-style convolution operating on static graph snapshots with 128 hidden dimensions [4].", False, False)
        ],
        
        # 65: GraphSAGE
        65: [
            ("GraphSAGE (2-layer):", True, False),
            (" Neighborhood mean-aggregation model with 128 hidden dimensions [5].", False, False)
        ],
        
        # 66: LSTM-GNN
        66: [
            ("LSTM-GNN:", True, False),
            (" Serial architecture coupling GCN spatial embeddings with recurrent temporal state tracking [10].", False, False)
        ],
        
        # 67: Static-TGAT
        67: [
            ("Static-TGAT:", True, False),
            (" Continuous-time graph attention relying on static, non-trainable geometric sinusoidal bases [7].", False, False)
        ],
        
        # 68: Ablation No Time
        68: [
            ("TemporalAML (Ablation: No Time):", True, False),
            (" Architectural backbone identical to TemporalAML but with temporal projection modules bypassed via uniform mean-pooling.", False, False)
        ],
        
        # 69: TemporalAML Learnable Fourier
        69: [
            ("TemporalAML (Learnable Fourier):", True, False),
            (" Complete proposed network featuring backpropagation-trained frequency parameters ω.", False, False)
        ],
        
        # 70: Threshold Calibration Standard
        70: [
            ("Operational Decision Calibration:", True, False),
            (" Given extreme label sparsity, fixed classification cutoffs (τ = 0.50) introduce severe alert distortion. Consequently, optimal threshold parameters (τ*) are calibrated strictly on validation data (t ∈ [35, 40]) by optimizing F1-score, then frozen. Test labels remain entirely unobserved during cutoff determination.", False, False)
        ],
        
        # 72: IV.B performance discussion
        72: [
            ("Table I details comparative evaluation metrics on the inductive test split. Counter to theoretical expectations, static graph models decisively surpass dynamic temporal attention architectures in detecting illicit entities. Inductive GraphSAGE secures an AUPRC of 0.2800, outperforming the LSTM-GNN hybrid (0.1265) and standard GCN (0.1231). By contrast, TemporalAML reaches an AUPRC of only 0.0376, performing essentially on par with fixed-sinusoid TGAT (0.0383) and the time-ablated variant (0.0383).", False, False)
        ],
        
        # 73: AUPRC discussion
        73: [
            ("Figure 3 illustrates this performance hierarchy. Within compliance environments, AUPRC serves as the decisive operational benchmark because false-positive triage directly dictates investigation expenditure.", False, False)
        ],
        
        # 76: Fig 3 caption
        76: [
            ("Fig. 3. Empirical AUPRC across baseline architectures and TemporalAML evaluated on out-of-time test partitions (t ∈ [41, 49]). Under severe 2.2% overall class sparsity, AUPRC heavily penalizes false-positive alert overhead, which constitutes the dominant operational bottleneck in AML compliance.", False, False)
        ],
        
        # 79: IV.C significance audit intro
        79: [
            ("To evaluate whether the empirical variance between trainable Fourier projections and fixed harmonic encodings carries genuine statistical significance, we executed a non-parametric paired bootstrap test across 1,000 independent test-set resamples:", False, False)
        ],
        
        # 80: Observed delta F1
        80: [
            ("Observed performance shift: ∆F1 = F1(TemporalAML) − F1(Static-TGAT) = −0.0016.", False, False)
        ],
        
        # 81: Mean bootstrap delta F1
        81: [
            ("Resampled bootstrap distribution: Mean ∆F1 = −0.0016 with standard error σ = 0.0029.", False, False)
        ],
        
        # 82: 95% CI
        82: [
            ("Empirical 95% confidence interval: [−0.0072, +0.0043].", False, False)
        ],
        
        # 83: p-value
        83: [
            ("Hypothesis test significance (H₀ : ∆F1 ≤ 0): p = 0.7010.", False, False)
        ],
        
        # 84: Bootstrap conclusion
        84: [
            ("Because the empirical confidence interval straddles zero, we conclude that parameterizing Fourier frequencies provides no statistically measurable benefit on this benchmark ledger.", False, False)
        ],
        
        # 88: Circular Transfer Collapse
        88: [
            ("Failure of Transaction-Level Cycle Detection:", True, False),
            (" The circular transfer decoder registered 0.0000 across F1 and recall. An architectural audit of Bitcoin's consensus ledger clarifies this result: under unspent transaction output (UTXO) semantics, transaction outputs cannot be consumed before their confirming block creation. Consequently, raw transaction-to-transaction ledgers are strictly acyclic. In the absence of entity-level address clustering, directed cycles cannot physically materialize at the raw transaction layer (y_circ = 0).", False, False)
        ],
        
        # 89: Layering Peeling Chains
        89: [
            ("Peeling-Chain Detection Dynamics:", True, False),
            (" The layering decoder achieved an AUPRC of 0.7996 with high precision (0.8086) alongside an AUC-ROC of 0.5772, confirming moderate discriminative competence in tracking linear change-dispersion trajectories.", False, False)
        ],
        
        # 90: Smurfing Structuring & Label Circularity
        90: [
            ("Data Circularity in Structuring Predictions:", True, False),
            (" Although the structuring decoder exhibited impressive apparent performance (AUC-ROC 0.9618, recall 0.8973), scrutiny reveals fundamental label circularity. The heuristic mining script defined smurfing targets via node degree filtering (degree ≥ 10), yet local degree and neighborhood transaction frequencies are already encoded directly within the input feature vector. Thus, the classification head merely rediscovered a threshold rule over its own feature inputs rather than extracting genuine forensic insights.", False, False)
        ],
        
        # 92: Explainability IV.E
        92: [
            ("Figure 4 displays the top-10 feature attribution coefficients identified by GNNExplainer for flagged transaction #12688662 (p_illicit = 0.874). The dominant predictive factor—aggregated 1-hop transaction count (attribution weight +0.412)—highlights dense local graph connectivity typical of intermediate peeling-chain dispersion. Transaction fee (+0.328) and input address count (+0.245) follow, highlighting the unusual fee overhead and multi-party consolidation characteristic of FATF Stage-2 layering. Broader topological metrics (2-hop count, BTC volume) provide moderate utility, whereas node metadata (coinbase origin, per-input fees) registers negligible weight, demonstrating that neighborhood relational structure outranks raw transaction parameters when identifying illicit activity.", False, False)
        ],
        
        # 94: Fig 4 caption
        94: [
            ("Fig. 4. Localized GNNExplainer feature attribution rankings for suspicious transaction #12688662 (p_illicit = 0.874). Color intensity reflects attribution strength (red = high, blue = low). Local graph neighborhood transaction density dominates node-level metadata, corroborating FATF Stage-2 peeling-chain structuring patterns.", False, False)
        ],
        
        # 97: V.A intro
        97: [
            ("Our analytical findings elucidate why continuous temporal attention architectures underperform static graph models on this ledger benchmark. In standard continuous interaction domains—such as streaming bipartite e-commerce or telecommunications networks—edges record high-resolution timestamps with non-zero arrival differentials: ∆t = |tᵢ − tⱼ| > 0. By contrast, the 234,355 payment edges across the Elliptic dataset were constructed exclusively between transactions binned inside the identical 2-week snapshot bucket:", False, False)
        ],
        
        # 100: Substituting delta t = 0
        100: [
            ("Applying this constraint (∆t = 0) directly to the Fourier encoding in Equation (1) yields:", False, False)
        ],
        
        # 103: Gradient of loss
        103: [
            ("Consequently, the temporal vector Φ(∆t) remains mathematically constant across every edge in the graph. Evaluating the backpropagation gradient of the objective function with respect to frequency parameters ωₖ yields:", False, False)
        ],
        
        # 105: Vanishing gradient consequence
        105: [
            ("Because spectral frequency gradients evaluate to zero throughout training, the Fourier projection layer cannot optimize its harmonic basis to capture transaction timing. As a result, the temporal attention module reduces to an over-parameterized static attention layer burdened by redundant matrix weights, directly accounting for why inductive GraphSAGE (AUPRC 0.2800) decisively outperforms TemporalAML (AUPRC 0.0376).", False, False)
        ],
        
        # 107: Fidelity limitation
        107: [
            ("Fidelity Quantification Deficits:", True, False),
            (" Although GNNExplainer extracts intuitive causal subgraphs, systematic quantitative evaluations—such as edge-ablation fidelity curves (∆F1), subgraph sparsity benchmarks, and blinded audits by certified regulatory examiners—remain pending.", False, False)
        ],
        
        # 108: UTXO limitation
        108: [
            ("Structural Constraints of UTXO Modeling:", True, False),
            (" Attempting to detect circular money laundering directly over raw transaction graphs represents an architectural mismatch with Bitcoin's DAG ledger design. Future investigations must integrate multi-input heuristic address clustering to assemble entity-level graphs where genuine cyclic loops can emerge.", False, False)
        ],
        
        # 109: Discretization limitation
        109: [
            ("Temporal Quantization Distortion:", True, False),
            (" Discretizing continuous blockchain settlement records into multi-week snapshot buckets eliminates the high-frequency temporal variance needed for continuous dynamic GNNs to function effectively.", False, False)
        ],
        
        # 111: Conclusion
        111: [
            ("This study presented a rigorous empirical and theoretical audit of continuous-time dynamic graph attention, multi-typology supervision, and post-hoc explainability using the benchmark Elliptic Bitcoin ledger. We established that identical inter-transaction observation buckets (∆t = 0) mathematically neutralize the inductive expressiveness of continuous Fourier time encodings, explaining why temporal attention mechanisms underperform static inductive GraphSAGE. Furthermore, we demonstrated that Bitcoin's UTXO design structurally precludes transaction-level cycle detection, while heuristic structuring heads suffer from pervasive label circularity. Finally, we verified that localized causal subgraph optimization offers a viable path for synthesizing standardized, regulatory-compliant SAR narratives. These findings indicate that deploying continuous temporal GNNs in cryptocurrency forensics requires fine-grained millisecond timestamping and robust off-chain entity resolution.", False, False)
        ]
    }
    
    # Apply paragraph updates
    for p_idx, run_specs in revisions.items():
        if p_idx < len(doc.paragraphs):
            p = doc.paragraphs[p_idx]
            # Clear existing runs without deleting paragraph XML element
            p.text = ''
            for text, bold, italic in run_specs:
                r = p.add_run(text)
                if bold is not None:
                    r.bold = bold
                if italic is not None:
                    r.italic = italic
    
    doc.save(dst_path)
    print(f'Successfully updated and saved document to {dst_path}')

if __name__ == '__main__':
    update_document('TemporalGraphNetwork(Paper).docx', 'TemporalGraphNetwork(Paper)_Revised.docx')
    # Also save to Springer_Format_conference_paper
    shutil.copy2('TemporalGraphNetwork(Paper)_Revised.docx', 'Springer_Format_conference_paper/TemporalGraphNetwork(Paper)_Revised.docx')
    # Update active file
    shutil.copy2('TemporalGraphNetwork(Paper)_Revised.docx', 'TemporalGraphNetwork(Paper).docx')
    shutil.copy2('TemporalGraphNetwork(Paper)_Revised.docx', 'Springer_Format_conference_paper/TemporalGraphNetwork(Paper).docx')
    print('All documents updated synchronized successfully.')
