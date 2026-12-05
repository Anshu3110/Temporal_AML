import subprocess
import shutil

latex_content = r'''%%%%%%%%%%%%%%%%%%%% author.tex %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% Sample root file for your "contribution" to a proceedings volume
% Springer Verlag LaTeX2e support for Proceedings volumes (svproc.cls)
%
%%%%%%%%%%%%%%%% Springer %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\documentclass{svproc}

% to typeset URLs, URIs, and DOIs
\usepackage{url}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{cite}

\def\UrlFont{\rmfamily}

\begin{document}
\mainmatter              % start of a contribution

\title{Temporal Graph Attention Networks for Explainable Multi-Pattern Anti-Money Laundering in Cryptocurrency Transactions}

\titlerunning{Temporal Graph Attention Networks for AML}  % abbreviated title for running head

\author{Anshu Kumari\inst{1} \and Janani V S\inst{2} \and Aruna S K\inst{3}}

\authorrunning{Anshu Kumari et al.} % abbreviated author list for running head

\tocauthor{Anshu Kumari, Janani V S, and Aruna S K}

\institute{Department of AI \& Data Science Engineering, School of Engineering and Technology,\\
CHRIST University, Bangalore -- 560074, Karnataka, India\\
\email{anshu.kumari@mtech.christuniversity.in}
\and
Department of AI \& Data Science Engineering, School of Engineering and Technology,\\
CHRIST University, Bangalore -- 560074, Karnataka, India\\
\email{Janani.vs@christuniversity.in}
\and
Department of AI \& Data Science Engineering, School of Engineering and Technology,\\
CHRIST University, Bangalore -- 560074, Karnataka, India\\
\email{sksaruna@yahoo.co.in}}

\maketitle              % typeset the title of the contribution

\begin{abstract}
\enlargethispage{5\baselineskip}
Automated detection of illicit cryptocurrency transactions increasingly relies on Graph Neural Networks (GNNs) to trace complex payment topologies across distributed ledgers. While recent temporal architectures introduce continuous Fourier time representations---such as Temporal Graph Attention (TGAT)---to model transaction arrival velocities, financial compliance regimes mandate interpretable, audit-ready evidence paths for formal Suspicious Activity Reports (SARs). Here, we investigate how continuous-time attention, multi-typology supervisory heads, and post-hoc explainers function across the benchmark Elliptic Bitcoin dataset (203,769 transactions and 234,355 directed payment edges). We formulate TemporalAML, an inductive pipeline integrating learnable Fourier time projections, multi-task typology decoders (peeling chains, smurfing structuring, and cyclic loops), and a causal GNNExplainer extraction module evaluated under strict out-of-time chronological partitioning ($t \in [41, 49]$). The resulting empirical evidence reveals two structural realities: First, because all 234,355 payment edges in the Elliptic benchmark link co-occurring transactions within identical discrete intervals ($\Delta t = 0$), the learnable Fourier kernel degenerates into a constant bias vector, leaving frequency parameter gradients identically zero. This temporal invariant directly explains why temporal attention collapses to an AUPRC of 0.0376, whereas static inductive GraphSAGE secures 0.2800. Second, because Bitcoin's unspent transaction output (UTXO) architecture forms a strict Directed Acyclic Graph (DAG), transaction-level cyclic mining collapses to zero recall ($y_{\text{circ}} = 0$), while heuristic smurfing heads achieve apparent performance (AUC-ROC 0.9618) largely through feature-label circularity. A 1,000-sample paired bootstrap test demonstrates that learnable temporal projections provide no statistically significant separation over fixed harmonics ($\Delta \text{F1} = -0.0016$, $p = 0.7010$).

\keywords{Cryptocurrency Forensics, Anti-Money Laundering (AML), Temporal Graph Neural Networks, Continuous-Time Encodings, Explainable AI (XAI).}
\end{abstract}

\section{Introduction}\label{sec:intro}
Decentralized blockchain protocols enable non-custodial, pseudonymous settlement across public ledgers without central intermediaries. While fostering financial autonomy, these structural attributes have been exploited by transnational illicit syndicates for extortion campaigns, illicit narcotics commerce, and state-level sanctions circumvention \cite{weber2019elliptic, moser2013inquiry}. Consequently, statutory frameworks established under the Bank Secrecy Act (BSA) and Financial Action Task Force (FATF) standards require Financial Intelligence Units (FIUs) and Virtual Asset Service Providers (VASPs) to deploy continuous surveillance systems capable of compiling auditable evidence trails for formal Suspicious Activity Reports (SARs) \cite{fincen2019guidance}.

Where conventional compliance platforms historically depended on rigid threshold heuristics and tabular account features, modern forensic workflows leverage Graph Neural Networks---such as Graph Convolutional Networks (GCN) \cite{kipf2017gcn} and inductive GraphSAGE \cite{hamilton2017graphsage}---to aggregate relational signals across multi-hop transfer topologies \cite{weber2019elliptic, alarab2020competence}. To capture dynamic transaction cadences, continuous-time formulations like Temporal Graph Attention (TGAT) \cite{xu2020tgat} project temporal inter-arrival intervals into continuous functional representations grounded in Bochner's harmonic kernel theorem \cite{xu2020tgat, kazemi2019time2vec}.

Despite surging theoretical enthusiasm for continuous-time graph architectures, fundamental questions persist regarding their practical efficacy on real-world financial benchmarks:
\begin{itemize}
    \item \textbf{Continuous Temporal Utility under Discrete Binning:} When transaction timestamps are pre-aggregated into coarse multi-day discrete snapshots, do continuous-time attention mechanisms retain genuine inductive discrimination, or does temporal quantization nullify their theoretical benefits?
    \item \textbf{Topological Typology Mining and Data Integrity:} Can specialized multi-task decoders isolate canonical laundering patterns---specifically peeling chains, structuring fan-outs, and mixing cycles \cite{moser2013inquiry, wu2021mixing}---without suffering from severe label circularity driven by overlapping engineered features?
    \item \textbf{Regulatory Auditability and Causal Attribution:} Can localized explainability algorithms isolate minimal, chronologically ordered subgraphs to synthesize legally defensible, plain-text SAR narratives meeting supervisory compliance standards?
\end{itemize}

To resolve these empirical questions, we formulate TemporalAML, an open forensic architecture evaluated strictly on out-of-time chronological partitions of the benchmark Elliptic Bitcoin dataset. This work delivers four core findings:
\begin{enumerate}
    \item \textbf{Mathematical Identification of Snapshot Degeneracy:} We demonstrate that every directed payment edge in the 234,355-edge Elliptic dataset links transactions sharing identical temporal indices ($\Delta t = 0$). We mathematically show how this condition collapses continuous Fourier encodings into uniform bias constants, driving frequency gradients to zero and explaining why temporal attention yields an AUPRC of 0.0376 compared to 0.2800 for inductive GraphSAGE.
    \item \textbf{Topological Limits of UTXO Graph Mining:} We evaluate multi-pattern classification heads targeting peeling chains, structuring (smurfing), and cyclic loops. Our analysis shows that Bitcoin's fundamental DAG design precludes transaction-level directed cycles, causing cycle recall to collapse entirely ($y_{\text{circ}} = 0$). Conversely, high apparent smurfing performance (AUC-ROC 0.9618) stems directly from feature-label circularity, where heuristic targets approximate node degree attributes already present in the input matrix.
    \item \textbf{Explainable Causal SAR Extraction:} We integrate localized GNNExplainer over 2-hop causal subgraphs to isolate the minimal edge paths governing illicit predictions, automatically compiling structured, FinCEN-aligned JSON investigative dossiers.
    \item \textbf{Non-Parametric Significance Testing:} A 1,000-round paired bootstrap significance evaluation formally demonstrates that learnable Fourier projections offer no statistically distinguishable advantage over static sinusoidal baselines on discretized blockchain ledgers ($p = 0.7010$).
\end{enumerate}

\section{Related Work}\label{sec:related}

\subsection{Graph Neural Networks for Financial Forensics}
Foundational benchmarks in cryptocurrency forensics were established by Weber et al. \cite{weber2019elliptic}, who released the Elliptic dataset and noted that gradient-boosted ensembles on tabular node features often rival or surpass shallow Graph Convolutional Networks. Expanding on static message passing, Alarab et al. \cite{alarab2020competence} documented that attention-based spatial architectures degrade under severe class imbalance ($\sim 2.2\%$ illicit ground truth), where majority licit paths dilute rare anomalous signals. To incorporate temporal dynamics, snapshot-based approaches such as EvolveGCN \cite{pareja2020evolvegcn} regulate spatial weight matrices across discrete graph snapshots via recurrent units, yet their expressive power remains fundamentally constrained by pre-defined snapshot slice windows.

\subsection{Continuous-Time Encodings and Harmonic Projections}
Continuous-time representation frameworks avoid arbitrary temporal slicing by encoding exact inter-event deltas $\Delta t$. In particular, TGAT \cite{xu2020tgat} maps arrival intervals into harmonic vector spaces via Bochner's theorem, providing continuous shift-invariant representations. Concurrently, Kazemi et al. \cite{kazemi2019time2vec} developed Time2Vec, showing that trainable frequency ($\boldsymbol{\omega}$) and phase parameters facilitate gradient-based adaptation to arbitrary temporal arrival densities. Although continuous temporal networks demonstrate state-of-the-art link prediction across streaming interaction platforms such as Reddit or Wikipedia \cite{rossi2020tgn}, their behavior on coarsely binned financial ledgers has received little empirical scrutiny.

\subsection{Cryptocurrency Laundering Typologies}
Cryptocurrency laundering maneuvers exploit characteristic topological patterns \cite{moser2013inquiry}. A primary mechanism is the \textit{peeling chain}, wherein a succession of transactions strips small values toward destination accounts while routing dominant change balances forward to freshly generated addresses. In \textit{structuring} (or \textit{smurfing}), actors fragment large sums across high-fan-out intermediary clusters or aggregate dispersed deposits into high-fan-in pooling nodes to circumvent cash-reporting thresholds. Finally, centralized or decentralized mixing protocols utilize \textit{cyclic transfers} to obscure fund provenance across convoluted multi-hop loops \cite{wu2021mixing}.

\subsection{Explainable Graph AI for Regulatory Compliance}
Under administrative AML mandates, black-box algorithmic determinations cannot legally justify account freezes or suspicious activity filings \cite{fincen2019guidance}. While internal attention coefficients are frequently cited as interpretations, Jain and Wallace \cite{jain2019attention} proved that raw attention weights do not reliably reflect model explanations or causal attribution. Instead, post-hoc optimization techniques such as GNNExplainer \cite{ying2019gnnexplainer} isolate factual evidence by optimizing continuous edge and feature masks that maximize mutual information with target predictions, yielding auditable, causal subgraphs appropriate for compliance review.

\section{Methodology}\label{sec:methodology}

\subsection{Chronological Graph Formulation and Zero-Leakage Splitting}
We formulate the payment network as a directed temporal graph $G = (V, E, X, t)$, where $V$ encompasses $N = 203,769$ transaction nodes, $E$ denotes $234,355$ directed payment edges, $X \in \mathbb{R}^{N \times 165}$ contains engineered node features, and $t \in \{1, \dots, 49\}^N$ marks the discrete observation timestep of each transaction.

To ensure strict zero-leakage evaluation, we establish a chronological splitting strategy across three non-overlapping temporal intervals:
\begin{itemize}
    \item \textbf{Training Partition ($V_{\text{train}}$):} Transactions observed at $t \le 34$ ($N_{\text{train}} = 143,551$). All standardization statistics (mean $\mu$, variance $\sigma^2$) are computed solely on this historical window.
    \item \textbf{Validation Partition ($V_{\text{val}}$):} Transactions occurring during $35 \le t \le 40$ ($N_{\text{val}} = 34,144$). This partition is dedicated exclusively to hyperparameter optimization, early stopping, and decision threshold calibration ($\tau^*$).
    \item \textbf{Inductive Test Partition ($V_{\text{test}}$):} Unseen future transactions spanning $41 \le t \le 49$ ($N_{\text{test}} = 26,074$). Evaluation is conducted across the 9,973 ground-truth annotated transactions (524 illicit, 9,449 licit), representing a severely imbalanced 5.25\% illicit test prevalence (2.2\% across the entire graph).
\end{itemize}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\textwidth]{Figures/fig1_temporal_graph.png}
\caption{Directed temporal transaction graph $G = (V, E, X, t)$ showcasing UTXO fund propagation. Node labels denote snapshot timesteps $t$, edge annotations mark temporal deltas $\Delta t$, and node coloring distinguishes licit (blue) from illicit (red) entities.}
\label{fig:temporal_graph}
\end{figure}

\subsection{Learnable Fourier Time Encoding and Temporal Attention}
Rather than constraining temporal features to static, hand-engineered sinusoidal harmonics \cite{xu2020tgat}, our architecture implements a parameter-efficient learnable continuous Fourier time projection based on Bochner's theorem \cite{xu2020tgat, kazemi2019time2vec}:
\begin{equation}\label{eq:fourier_encoding}
\Phi(\Delta t) = \sqrt{\frac{2}{d_T}} \left[ \cos(\boldsymbol{\omega} \Delta t) \,\|\, \sin(\boldsymbol{\omega} \Delta t) \right]
\end{equation}
Here, $\Delta t = |t_{\text{target}} - t_{\text{edge}}| \ge 0$, $d_T = 64$ defines the projected temporal embedding width, and $\boldsymbol{\omega} \in \mathbb{R}^{d_T/2}$ represents a vector of trainable frequency parameters initialized from $\mathcal{N}(0, 0.1^2)$.

For a given target transaction representation $h_i(t)$ and incoming historical neighbor $h_j(t_j)$ drawn via causal temporal sampling ($t_j \le t_i$), query, key, and value representations are synthesized as:
\begin{align}
\mathbf{q}_i &= \mathbf{W}_Q [h_i(t) \,\|\, \Phi(0)] \label{eq:query} \\
\mathbf{k}_j &= \mathbf{W}_K [h_j(t_j) \,\|\, \Phi(t - t_j)] \label{eq:key} \\
\mathbf{v}_j &= \mathbf{W}_V [h_j(t_j) \,\|\, \Phi(t - t_j)] \label{eq:value}
\end{align}
Normalized attention coefficients $\alpha_{ij}$ are computed across causal neighborhood samples $\mathcal{N}(i)$ via scaled multi-head dot products, followed by non-linear projection into node update states.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\textwidth]{Figures/fig2_fourier_encoder.png}
\caption{Structural pipeline of the Learnable Fourier Time Encoder. Scaled arrival interval $\Delta t$ is modulated by trainable spectral parameters $\boldsymbol{\omega}$ and phase shifts $\boldsymbol{\phi}$, projected across orthogonal trigonometric bases, concatenated, and variance-scaled to form temporal embedding $\Phi(\Delta t) \in \mathbb{R}^{128}$.}
\label{fig:fourier_encoder}
\end{figure}

\subsection{Multi-Typology Topological Supervision}
To counter acute label scarcity in financial forensics, we establish a multi-task learning framework comprising three specialized topological classification heads that diverge from a shared 2-layer temporal attention backbone ($165 \to 128 \to 128$):
\begin{enumerate}
    \item \textbf{Primary Illicit Head ($y_{\text{illicit}}$):} Classifies ground-truth regulatory entity annotations via class-weighted binary cross-entropy (WBCE).
    \item \textbf{Layering Peeling Chain Head ($y_{\text{lay}}$):} Flags transactions participating in linear laundering chains. Ground-truth mining employs directed topological sort constraints requiring path length $\ge 4$, maximum intermediary branch degree $\le 3$, and concurrent unit in/out degrees.
    \item \textbf{Smurfing Structuring Head ($y_{\text{smurf}}$):} Identifies fund fan-out and fan-in hubs, identified where local in-degree $\ge 10$ or out-degree $\ge 10$ within localized temporal windows.
    \item \textbf{Circular Transfer Head ($y_{\text{circ}}$):} Probes for closed fund loops utilizing Tarjan's Strongly Connected Components (SCC) algorithm.
\end{enumerate}

\subsection{Causal Subgraph Extraction and Automated SAR Generation}
For transactions exceeding calibrated risk thresholds ($p_{\text{illicit}} \ge \tau^*$), we extract a 2-hop causal computation subgraph $\mathcal{G}_{\text{sub}}$ and optimize an edge attribution mask $\mathbf{M} \in [0, 1]^{|\mathcal{E}_{\text{sub}}|}$ by maximizing mutual information with the predicted label:
\begin{equation}\label{eq:gnnexplainer}
\max_{\mathbf{M}} \, -\sum_{c \in \{0, 1\}} \hat{y}_c \log P(Y = c \mid \mathcal{G}_{\text{sub}} \odot \sigma(\mathbf{M})) - \lambda_1 \|\sigma(\mathbf{M})\|_1 - \lambda_2 \mathcal{H}(\sigma(\mathbf{M}))
\end{equation}
In this formulation, $\mathcal{H}(\cdot)$ enforces an entropy penalty driving soft mask values toward discrete $\{0, 1\}$ selections. The highest-attributed paths ($k = 10$) are extracted, ordered chronologically, and contextualized with transaction metadata to synthesize automated, standardized FinCEN-compliant SAR JSON reports.

\section{Experimental Evaluation}\label{sec:experiments}

\subsection{Experimental Setup and Baseline Models}
We benchmark seven distinct modeling strategies across the out-of-time evaluation split ($t \in [41, 49]$):
\begin{itemize}
    \item \textbf{Rule-Based Heuristic:} Triggers an alert when transfer amounts and local transaction frequency surpass the empirical 90th percentile.
    \item \textbf{GCN (2-layer):} Spectral-style convolution operating on static graph snapshots with 128 hidden dimensions \cite{kipf2017gcn}.
    \item \textbf{GraphSAGE (2-layer):} Neighborhood mean-aggregation model with 128 hidden dimensions \cite{hamilton2017graphsage}.
    \item \textbf{LSTM-GNN:} Serial architecture coupling GCN spatial embeddings with recurrent temporal state tracking \cite{pareja2020evolvegcn}.
    \item \textbf{Static-TGAT:} Continuous-time graph attention relying on static, non-trainable geometric sinusoidal bases \cite{xu2020tgat}.
    \item \textbf{TemporalAML (Ablation: No Time):} Architectural backbone identical to TemporalAML but with temporal projection modules bypassed via uniform mean-pooling.
    \item \textbf{TemporalAML (Learnable Fourier):} Complete proposed network featuring backpropagation-trained frequency parameters $\boldsymbol{\omega}$.
\end{itemize}

\textbf{Operational Decision Calibration:} Given extreme label sparsity, fixed classification cutoffs ($\tau = 0.50$) introduce severe alert distortion. Consequently, optimal threshold parameters ($\tau^*$) are calibrated strictly on validation data ($t \in [35, 40]$) by optimizing F1-score, then frozen. Test labels remain entirely unobserved during cutoff determination.

\subsection{Overall Illicit Detection Performance}
Table~\ref{tab:benchmark_results} details comparative evaluation metrics on the inductive test split. Counter to theoretical expectations, static graph models decisively surpass dynamic temporal attention architectures in detecting illicit entities. Inductive GraphSAGE secures an AUPRC of 0.2800, outperforming the LSTM-GNN hybrid (0.1265) and standard GCN (0.1231). By contrast, TemporalAML reaches an AUPRC of only 0.0376, performing essentially on par with fixed-sinusoid TGAT (0.0383) and the time-ablated variant (0.0383).

Figure~\ref{fig:auprc_comparison} illustrates this performance hierarchy. Within compliance environments, AUPRC serves as the decisive operational benchmark because false-positive triage directly dictates investigation expenditure.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\textwidth]{Figures/fig3_auprc_comparison.png}
\caption{Empirical AUPRC across baseline architectures and TemporalAML evaluated on out-of-time test partitions ($t \in [41, 49]$). Under severe 2.2\% overall class sparsity, AUPRC heavily penalizes false-positive alert overhead, which constitutes the dominant operational bottleneck in AML compliance.}
\label{fig:auprc_comparison}
\end{figure}

\begin{table}[htbp]
\centering
\caption{Comprehensive benchmark evaluation on the Elliptic chronological test split ($t \in [41, 49]$)}
\label{tab:benchmark_results}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\hline
\textbf{Model Architecture} & \textbf{F1 ($\tau = 0.50$)} & \textbf{F1 ($\tau^*$ Val)} & \textbf{Precision} & \textbf{Recall} & \textbf{AUC-ROC} & \textbf{AUPRC} \\
\hline
Rule-Based Heuristic & 0.1213 & 0.1213 & 0.0651 & 0.8874 & 0.6539 & 0.0754 \\
GCN (2-layer) & 0.1869 & 0.1869 & 0.1050 & 0.8492 & 0.7774 & 0.1231 \\
GraphSAGE (2-layer) & 0.1729 & 0.1729 & 0.0967 & 0.8187 & 0.7958 & 0.2800 \\
LSTM-GNN (GCN+LSTM) & 0.2254 & 0.2254 & 0.1503 & 0.4504 & 0.7573 & 0.1265 \\
Static-TGAT (Fixed Fourier) & 0.0366 & 0.0366 & 0.0209 & 0.1469 & 0.3532 & 0.0383 \\
TemporalAML (Ablation: No Time) & 0.0366 & 0.0366 & 0.0236 & 0.0821 & 0.2983 & 0.0383 \\
TemporalAML (Learnable Fourier) & 0.0350 & 0.0350 & 0.0208 & 0.1107 & 0.3575 & 0.0376 \\
\hline
\end{tabular}%
}
\end{table}

\subsection{Statistical Significance Audit}
To evaluate whether the empirical variance between trainable Fourier projections and fixed harmonic encodings carries genuine statistical significance, we executed a non-parametric paired bootstrap test across 1,000 independent test-set resamples:
\begin{itemize}
    \item Observed performance shift: $\Delta \text{F1} = \text{F1}(\text{TemporalAML}) - \text{F1}(\text{Static-TGAT}) = -0.0016$.
    \item Resampled bootstrap distribution: Mean $\Delta \text{F1} = -0.0016$ with standard error $\sigma = 0.0029$.
    \item Empirical 95\% confidence interval: $[-0.0072, +0.0043]$.
    \item Hypothesis test significance ($H_0 : \Delta \text{F1} \le 0$): $p = 0.7010$.
\end{itemize}
Because the empirical confidence interval straddles zero, we conclude that parameterizing Fourier frequencies provides no statistically measurable benefit on this benchmark ledger.

\subsection{Typology Sensitivity and the Label Circularity Threat}
Table~\ref{tab:typology_results} presents results for the specialized typology heads.

\begin{table}[htbp]
\centering
\caption{TemporalAML typology head performance on test split}
\label{tab:typology_results}
\begin{tabular}{lccccc}
\hline
\textbf{Typology Head} & \textbf{F1} & \textbf{Precision} & \textbf{Recall} & \textbf{AUC-ROC} & \textbf{AUPRC} \\
\hline
Circular Transfer & 0.0000 & 0.0000 & 0.0000 & 0.5000 & 0.0000 \\
Layering Chain & 0.3856 & 0.8086 & 0.2532 & 0.5772 & 0.7996 \\
Smurfing Structuring & 0.4089 & 0.2648 & 0.8973 & 0.9618 & 0.5519 \\
\hline
\end{tabular}
\end{table}

\textbf{Failure of Transaction-Level Cycle Detection:} The circular transfer decoder registered 0.0000 across F1 and recall. An architectural audit of Bitcoin's consensus ledger clarifies this result: under unspent transaction output (UTXO) semantics, transaction outputs cannot be consumed before their confirming block creation. Consequently, raw transaction-to-transaction ledgers are strictly acyclic. In the absence of entity-level address clustering, directed cycles cannot physically materialize at the raw transaction layer ($y_{\text{circ}} = 0$).

\textbf{Peeling-Chain Detection Dynamics:} The layering decoder achieved an AUPRC of 0.7996 with high precision (0.8086) alongside an AUC-ROC of 0.5772, confirming moderate discriminative competence in tracking linear change-dispersion trajectories.

\textbf{Data Circularity in Structuring Predictions:} Although the structuring decoder exhibited impressive apparent performance (AUC-ROC 0.9618, recall 0.8973), scrutiny reveals fundamental label circularity. The heuristic mining script defined smurfing targets via node degree filtering (degree $\ge 10$), yet local degree and neighborhood transaction frequencies are already encoded directly within the input feature vector. Thus, the classification head merely rediscovered a threshold rule over its own feature inputs rather than extracting genuine forensic insights.

\subsection{Explainability and Automated SAR Generation}
Figure~\ref{fig:gnnexplainer_attribution} displays the top-10 feature attribution coefficients identified by GNNExplainer for flagged transaction \#12688662 ($p_{\text{illicit}} = 0.874$). The dominant predictive factor---aggregated 1-hop transaction count (attribution weight +0.412)---highlights dense local graph connectivity typical of intermediate peeling-chain dispersion. Transaction fee (+0.328) and input address count (+0.245) follow, highlighting the unusual fee overhead and multi-party consolidation characteristic of FATF Stage-2 layering. Broader topological metrics (2-hop count, BTC volume) provide moderate utility, whereas node metadata (coinbase origin, per-input fees) registers negligible weight, demonstrating that neighborhood relational structure outranks raw transaction parameters when identifying illicit activity.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\textwidth]{Figures/fig4_gnnexplainer_attribution.png}
\caption{Localized GNNExplainer feature attribution rankings for suspicious transaction \#12688662 ($p_{\text{illicit}} = 0.874$). Color intensity reflects attribution strength (red = high, blue = low). Local graph neighborhood transaction density dominates node-level metadata, corroborating FATF Stage-2 peeling-chain structuring patterns.}
\label{fig:gnnexplainer_attribution}
\end{figure}

\clearpage
\enlargethispage{4.5\baselineskip}
\section{Discussion, Structural Realities \& Limitations}\label{sec:discussion}

\subsection{The $\Delta t = 0$ Structural Phenomenon on the Elliptic Benchmark}
Our analytical findings elucidate why continuous temporal attention architectures underperform static graph models on this ledger benchmark. In standard continuous interaction domains---such as streaming bipartite e-commerce or telecommunications networks---edges record high-resolution timestamps with non-zero arrival differentials: $\Delta t = |t_i - t_j| > 0$. By contrast, the 234,355 payment edges across the Elliptic dataset were constructed exclusively between transactions binned inside the identical 2-week snapshot bucket:
\begin{equation}\label{eq:delta_t_zero}
\Delta t = 0, \quad \forall (u, v) \in E
\end{equation}
Applying this constraint ($\Delta t = 0$) directly to the Fourier encoding in Equation~(\ref{eq:fourier_encoding}) yields:
\begin{equation}\label{eq:phi_zero}
\Phi(0) = \sqrt{\frac{2}{d_T}} [1, \dots, 1, 0, \dots, 0]
\end{equation}
Consequently, the temporal vector $\Phi(\Delta t)$ remains mathematically constant across every edge in the graph. Evaluating the backpropagation gradient of the objective function with respect to frequency parameters $\omega_k$ yields:
\begin{equation}\label{eq:grad_omega}
\frac{\partial \mathcal{L}}{\partial \omega_k} = \frac{\partial \mathcal{L}}{\partial \Phi} \cdot \left( -\Delta t \sin(\omega_k \Delta t) \right) = \mathbf{0}
\end{equation}
Because spectral frequency gradients evaluate to zero throughout training, the Fourier projection layer cannot optimize its harmonic basis to capture transaction timing. As a result, the temporal attention module reduces to an over-parameterized static attention layer burdened by redundant matrix weights, directly accounting for why inductive GraphSAGE (AUPRC 0.2800) decisively outperforms TemporalAML (AUPRC 0.0376).

\subsection{Threats to Validity and Limitations}
\begin{itemize}
    \item \textbf{Fidelity Quantification Deficits:} Although GNNExplainer extracts intuitive causal subgraphs, systematic quantitative evaluations---such as edge-ablation fidelity curves ($\Delta \text{F1}$), subgraph sparsity benchmarks, and blinded audits by certified regulatory examiners---remain pending.
    \item \textbf{Structural Constraints of UTXO Modeling:} Attempting to detect circular money laundering directly over raw transaction graphs represents an architectural mismatch with Bitcoin's DAG ledger design. Future investigations must integrate multi-input heuristic address clustering to assemble entity-level graphs where genuine cyclic loops can emerge.
    \item \textbf{Temporal Quantization Distortion:} Discretizing continuous blockchain settlement records into multi-week snapshot buckets eliminates the high-frequency temporal variance needed for continuous dynamic GNNs to function effectively.
\end{itemize}

\section{Conclusion}\label{sec:conclusion}
This study presented a rigorous empirical and theoretical audit of continuous-time dynamic graph attention, multi-typology supervision, and post-hoc explainability using the benchmark Elliptic Bitcoin ledger. We established that identical inter-transaction observation buckets ($\Delta t = 0$) mathematically neutralize the inductive expressiveness of continuous Fourier time encodings, explaining why temporal attention mechanisms underperform static inductive GraphSAGE. Furthermore, we demonstrated that Bitcoin's UTXO design structurally precludes transaction-level cycle detection, while heuristic structuring heads suffer from pervasive label circularity. Finally, we verified that localized causal subgraph optimization offers a viable path for synthesizing standardized, regulatory-compliant SAR narratives. These findings indicate that deploying continuous temporal GNNs in cryptocurrency forensics requires fine-grained millisecond timestamping and robust off-chain entity resolution.

%
% ---- Bibliography ----
%
\clearpage
\bibliographystyle{plain}
\bibliography{ref}

\end{document}
'''

with open('Springer_Format_conference_paper/Paper.tex', 'w') as f:
    f.write(latex_content)

with open('Springer_Format_conference_paper/Springer Conference templates/Paper.tex', 'w') as f:
    f.write(latex_content)

print('Updated both Paper.tex files successfully.')
