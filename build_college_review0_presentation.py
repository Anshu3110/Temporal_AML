import sys
import copy
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def build_presentation():
    template_path = 'TemporalAML_review_1(AnshuKumari)_Revised (1).pptx'
    prs = Presentation(template_path)
    print(f"Loaded {template_path} with {len(prs.slides)} slides.")

    # Colors matching the CHRIST college template
    DARK_NAVY = RGBColor(0, 51, 102)     # #003366 - Header bold
    DARK_CHARCOAL = RGBColor(35, 35, 35) # #232323 - Body text
    MUTED_GRAY = RGBColor(70, 70, 70)    # Sub-bullets
    BLUE_TITLE = RGBColor(0, 51, 153)    # Slide Title
    BLUE_ACCENT = RGBColor(2, 132, 199)  # Highlights
    GREEN_TXT = RGBColor(22, 101, 52)    # Completed status
    AMBER_TXT = RGBColor(146, 64, 14)    # In progress status
    SKY_TXT = RGBColor(3, 105, 161)      # Phase 2 focus

    def format_title(shape, title_text, size=34):
        shape.text_frame.clear()
        p = shape.text_frame.paragraphs[0]
        p.text = title_text
        if len(p.runs) > 0:
            p.runs[0].font.size = Pt(size)
            p.runs[0].font.bold = True
            p.runs[0].font.color.rgb = BLUE_TITLE

    def format_content(shape, items, font_size=19.5, space_after=6, space_before=2):
        tf = shape.text_frame
        tf.word_wrap = True
        tf.clear()
        
        for i, item in enumerate(items):
            p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
            p.space_after = Pt(space_after)
            p.space_before = Pt(space_before)
            
            if isinstance(item, tuple):  # (Header, Body)
                head, body = item
                if head:
                    r1 = p.add_run()
                    r1.text = head + " "
                    r1.font.bold = True
                    r1.font.size = Pt(font_size)
                    r1.font.color.rgb = DARK_NAVY
                
                if body:
                    r2 = p.add_run()
                    r2.text = body
                    r2.font.bold = False
                    r2.font.size = Pt(font_size)
                    r2.font.color.rgb = DARK_CHARCOAL
            elif isinstance(item, list):  # Sub-bullets
                for sub in item:
                    sub_p = tf.add_paragraph()
                    sub_p.level = 1
                    sub_p.space_after = Pt(3)
                    sub_p.space_before = Pt(1)
                    r = sub_p.add_run()
                    r.text = sub
                    r.font.size = Pt(font_size - 2)
                    r.font.color.rgb = MUTED_GRAY
            else:
                r = p.add_run()
                r.text = str(item)
                r.font.size = Pt(font_size)
                r.font.color.rgb = DARK_CHARCOAL

    def get_shape(slide, name):
        for s in slide.shapes:
            if s.name == name:
                return s
        return None

    def clone_slide_with_college_branding(slide_ref):
        new_slide = prs.slides.add_slide(prs.slide_layouts[6])
        for sp in slide_ref.shapes:
            # Skip old content textboxes or tables
            if sp.name in ['TextBox 11', 'TextBox 12', 'TextBox 16', 'TextBox 17', 'Table 19']:
                continue
            new_sp_elem = copy.deepcopy(sp._element)
            new_slide.shapes._spTree.append(new_sp_elem)

        # Add Title Box
        tb_title = new_slide.shapes.add_textbox(Inches(0.82), Inches(0.9), Inches(17.5), Inches(0.85))
        tb_title.name = 'TextBox 11'
        
        # Add Content Box
        tb_content = new_slide.shapes.add_textbox(Inches(0.82), Inches(1.95), Inches(18.35), Inches(7.5))
        tb_content.name = 'TextBox 12'
        return new_slide, tb_title, tb_content

    # Reference slide for cloning background vector shapes and logos
    slide_ref = prs.slides[2]

    # =========================================================================
    # SLIDE 2: Table of Contents (Updated to Review 0 Phase II Agenda)
    # =========================================================================
    s2 = prs.slides[1]
    tb2_t = get_shape(s2, 'TextBox 9')
    tb2_c = get_shape(s2, 'TextBox 10')
    if tb2_t:
        format_title(tb2_t, "Table of Contents — Dissertation Phase II (Review 0)", size=32)
    if tb2_c:
        items2 = [
            ("1. Research Foundations:", "Domain, Background Context, Problem Statement & Research Motivation"),
            ("2. Literature Review & Gap Analysis:", "Systematic Survey across 24 Key Papers & 5 Critical Gaps"),
            ("3. Research Aim & Specific Objectives:", "Formal Objectives O1 to O5 & Phase 1 vs. Phase 2 Scope Demarcation"),
            ("4. Dataset & Architectural Overview:", "Elliptic Bitcoin Network (203k nodes, 234k edges) & 5-Block TGAT Architecture"),
            ("5. Phase 1 Accomplishments (Objectives Achieved So Far):", "O1 Leak-Free Graph Pipeline, O2 Learnable Fourier Encoding, O4 Explainable SARs"),
            ("6. Multi-Pattern TGAT Status (Objective 3):", "Shared 128d Backbone, Pattern Mining Algorithms & Preliminary Validation Results"),
            ("7. Executive Status Matrix:", "Tabular Mapping of Research Objectives, Equations, Deliverables & Current Status"),
            ("8. Research Publication (MARC 2027 Conference):", "Paper Submitted to 5th MARC 2027 (Springer LNEE Proceedings, Scopus Indexed)"),
            ("9. Progress Towards Remaining Objectives (Phase 2 Focus):", "Asymptotic Convergence, Focal Loss (γ=2.0), Global Binary Head, 6 Baseline Suite"),
            ("10. Phase 2 Evaluation Framework & Ablation Plan:", "Macro-F1, AUPRC Triage, 3 Systematic Ablations & 49-Window Drift Analysis"),
            ("11. Implementation Timeline & Expected Deliverables:", "16-Week Phase 2 Execution Roadmap, Academic Thesis & Viva Readiness")
        ]
        format_content(tb2_c, items2, font_size=17, space_after=4)

    # =========================================================================
    # SLIDE 12: Objectives (O1 & O2 - Phase 1 Completed)
    # =========================================================================
    s12 = prs.slides[11]
    t12 = get_shape(s12, 'TextBox 11')
    b12 = get_shape(s12, 'TextBox 12')
    format_title(t12, "Research Objectives: O1 & O2 [Phase 1 Completed]", size=34)
    items12 = [
        ("Research Aim:", "\"To design, implement, and validate a Temporal Graph Attention Network equipped with learnable Fourier time encoding for explainable multi-pattern Anti-Money Laundering detection in cryptocurrency transaction networks.\""),
        ("Objective 1: Temporal Graph Construction & Zero-Leakage Pipeline [COMPLETED]:", "Construct a directed, weighted temporal graph from 203,769 Elliptic Bitcoin transactions across 49 sequential time windows. Remap node IDs to contiguous indices [0, 203768], build edge index tensor E in Z^(2 x 234355), engineer 6 dynamic topological features (expanding 166 to 172 dimensions), and enforce strictly chronological, leak-free partitions (t <= 34 train, 35 <= t <= 42 val, 43 <= t <= 49 test) with unit-tested zero-leakage verification."),
        ("Objective 2: Continuous Learnable Fourier Time Encoding & Causal Masking [COMPLETED]:", "Formulate and implement learnable harmonic parameters—frequencies (ω in R^64) and phase shifts (φ in R^64)—within the graph attention mechanism. Map continuous transaction time deltas Δt into a 128-dimensional embedding space, permit end-to-end gradient backpropagation (||∂L/∂ω|| > 0) to adapt to bursty transaction arrival rates, and enforce strictly causal neighbor sampling (t_j <= t_i, recency order, K=20) to prevent future message leakage.")
    ]
    format_content(b12, items12, font_size=19, space_after=8)

    # =========================================================================
    # SLIDE 13: Objectives (O3, O4, O5 - Status & Phase 2 Scope)
    # =========================================================================
    s13 = prs.slides[12]
    t13 = get_shape(s13, 'TextBox 11')
    b13 = get_shape(s13, 'TextBox 12')
    format_title(t13, "Research Objectives: O3, O4 [Implemented] & O5 [Phase 2 Scope]", size=34)
    items13 = [
        ("Objective 3: Multi-Typology TGAT Joint Architecture [IMPLEMENTED / TRAINING IN PROGRESS]:", "Construct pattern-specific detection heads atop a shared 128-dimensional temporal latent representation to simultaneously classify three structural typologies: (a) Circular Transfers, (b) Layering Chains, and (c) Smurfing/Fan-Out structures. Supervised by a class-weighted composite loss to address the severe 2.2% illicit class imbalance. Parameter reduction of ~67% relative to 3 isolated detached models."),
        ("Objective 4: Forensic Subgraph Explainability & Automated SAR Generation [IMPLEMENTED]:", "Adapt GNNExplainer via mutual information optimization (200 Adam steps) to extract compact, chronologically ordered causal evidence subgraphs for alerted transactions. Directly map predicted topological paths into automated, compliance-ready Suspicious Activity Report (SAR) narrative dossiers."),
        ("Objective 5: Comprehensive Baseline Benchmarking, Ablations & Drift [PHASE 2 CORE FOCUS]:", "Full-scale asymptotic training to convergence with Cosine Annealing learning rate schedule; comprehensive comparative benchmarking against 6 baseline architectures (Rule-Based, GCN, static GAT, GraphSAGE, GNN-LSTM, Fixed TGAT); 3 systematic ablation experiments; 49-window temporal drift analysis; and quantitative fidelity auditing.")
    ]
    format_content(b13, items13, font_size=19, space_after=8)

    # =========================================================================
    # SLIDE 17: Objective 1 Achieved (Graph Pipeline & Leak-Free Splits)
    # =========================================================================
    s17 = prs.slides[16]
    t17 = get_shape(s17, 'TextBox 16')
    b17 = get_shape(s17, 'TextBox 17')
    format_title(t17, "Objective 1 Achieved: Temporal Graph Construction & Zero Leakage", size=32)
    items17 = [
        ("Module Status:", "COMPLETED & FULLY VERIFIED (Source: src/data_loader.py, data/processed/elliptic_graph.pt)"),
        ("1. Data Ingestion & Contiguous Node Mapping:", "Successfully loaded and joined all three raw Elliptic CSV files. Remapped 203,769 transaction IDs into contiguous indices [0, 203768] via bidirectional hash mapping; assembled directed edge index tensor E in Z^(2 x 234355)."),
        ("2. Six Engineered Topological Indicators (166 -> 172 Dimensions):", "Engineered in-degree (d_in), out-degree (d_out), total degree (d_tot), fan-in ratio (d_in / (d_tot+eps)), fan-out ratio (d_out / (d_tot+eps)), and local inter-transaction elapsed delta (Δt) to capture hub consolidation and rapid peeling."),
        ("3. Strict Chronological Partitions (Eliminating Look-Ahead Bias):", "Partitioned across 49 block windows without random shuffling:"),
        [
            "• Training Split: t in [1, 34] (143,551 transactions, ~70.4% data)",
            "• Validation Split: t in [35, 42] (34,144 transactions, ~16.8% data)",
            "• Inductive Test Split: t in [43, 49] (26,074 transactions, ~12.8% data) — strictly reserved for final Phase 2 evaluation"
        ],
        ("4. Leakage-Free Normalization & Unit Testing:", "StandardScaler parameters (mean, std) fitted exclusively on training nodes (t <= 34). Automated unit tests in tests/test_no_leakage.py assert zero temporal leakage.")
    ]
    format_content(b17, items17, font_size=18.5, space_after=4)

    # =========================================================================
    # SLIDE 18: Objective 2 Achieved (Continuous Learnable Fourier Encoding)
    # =========================================================================
    s18 = prs.slides[17]
    t18 = get_shape(s18, 'TextBox 16')
    b18 = get_shape(s18, 'TextBox 17')
    format_title(t18, "Objective 2 Achieved: Continuous Learnable Fourier Time Encoding", size=32)
    items18 = [
        ("Module Status:", "COMPLETED & MATHEMATICALLY VERIFIED (Source: src/models.py — LearnableFourierTimeEncoder, TGATConv)"),
        ("1. Mathematical Formulation:", "Continuous harmonic projection mapping edge time interval Δt = t_i - t_j into R^128:"),
        [
            "• Φ(Δt) = (1 / √d) [ cos(ω_1 Δt + φ_1), ..., cos(ω_d Δt + φ_d)  ||  sin(ω_1 Δt + φ_1), ..., sin(ω_d Δt + φ_d) ]",
            "• Trainable Frequencies: ω in R^64 initialized via N(0, 0.01) declared as nn.Parameter for gradient backpropagation",
            "• Trainable Phase Shifts: φ in R^64 initialized to zero; output dimension d_T = 128"
        ],
        ("2. Verified Gradient Propagation:", "Mathematical derivative ∂L/∂ω_k = (∂L/∂Φ_k) • (-Δt sin(ω_k Δt + φ_k)) verified in gradient tracking tests: ||∂L/∂ω|| > 0 across training batches, proving harmonic frequencies autonomously adapt to cryptocurrency transfer velocities."),
        ("3. TGATConv Query, Key, Value Projections:", "Temporal representations embedded into multi-head attention: q_i = W_Q [h_i || Φ(0)], k_j = W_K [h_j || Φ(Δt)], v_j = W_V [h_j || Φ(Δt)]."),
        ("4. Causal Temporal Masking:", "TemporalNeighborSampler restricts message passing strictly to causal historical neighbors (t_j <= t_i), ordering up to K=20 most recent neighbors by recency.")
    ]
    format_content(b18, items18, font_size=18.5, space_after=4)

    # =========================================================================
    # SLIDE 19: Objective 3 Status (Multi-Pattern TGAT Architecture)
    # =========================================================================
    s19 = prs.slides[18]
    t19 = get_shape(s19, 'TextBox 16')
    b19 = get_shape(s19, 'TextBox 17')
    format_title(t19, "Objective 3 Status: Multi-Pattern TGAT Architecture & Results", size=32)
    items19 = [
        ("Module Status:", "IMPLEMENTED & PRELIMINARY TRAINING IN PROGRESS (Source: src/models.py, src/pattern_mining.py, src/train.py)"),
        ("1. Unified Multi-Task Architecture:", "Two-layer shared TGATConv backbone (172 -> 128 -> 128) with 4 attention heads, extracting a unified 128d temporal representation across 3 parallel Feed-Forward classification heads, saving ~67% parameters over isolated models."),
        ("2. Ground-Truth Pattern Mining Algorithms:", "Extracted structural laundering labels directly from transaction topologies:"),
        [
            "• Circular Transfers (Round-Tripping): Mined via Tarjan's Strongly Connected Components (SCC)",
            "• Layering Chains (Rapid Multi-Hop Relays): Mined via temporal directed BFS (path length >= 3, t_(k+1) >= t_k)",
            "• Smurfing / Peeling (Fan-Out Dispersals): Mined via degree thresholding (d_out >= 10 or d_in >= 10)"
        ],
        ("3. Preliminary Validation Performance:", "Early training checkpoints confirm feasibility:"),
        [
            "• Smurfing Head: Validation AUC-ROC ≈ 0.96 (Rapid convergence driven by engineered topological fan-out indicators)",
            "• Layering Head: Validation AUC-ROC ≈ 0.58 (Steady gradient movement; requires longer harmonic training scheduled in Phase 2)",
            "• Circular Head: Near-zero recall consistent with the strict Directed Acyclic Graph (DAG) UTXO protocol of Bitcoin transactions"
        ],
        ("4. Loss Formulation:", "Weighted Binary Cross-Entropy (WBCE) with positive class weights w_pos in [10, 50] to counteract the 2.2% class imbalance.")
    ]
    format_content(b19, items19, font_size=18, space_after=4)

    # =========================================================================
    # SLIDE 20: Objective 4 Achieved (Explainability & SAR Generation)
    # =========================================================================
    s20 = prs.slides[19]
    t20 = get_shape(s20, 'TextBox 16')
    b20 = get_shape(s20, 'TextBox 17')
    format_title(t20, "Objective 4 Achieved: Forensic Explainability & Automated SAR", size=32)
    items20 = [
        ("Module Status:", "IMPLEMENTED & FUNCTIONAL (Source: src/explain.py, app/dashboard.py, backend/main.py)"),
        ("1. Beyond Raw Attention Weights:", "Attention weights reflect feature selection during message passing but do not guarantee post-hoc decision fidelity. We adapt GNNExplainer to isolate the minimal causal subgraph driving each specific typology alert."),
        ("2. Mutual Information Edge Mask Optimization:", "Formulates edge mask learning as an optimization task:"),
        [
            "• Objective: max_M  MI(Y, G_s) = H(Y) - H(Y | G = G_s = A * σ(M))",
            "• Optimization Process: 200 gradient ascent iterations using Adam optimizer (lr = 0.01) to learn continuous mask M in [0, 1]",
            "• Edge Selection: Top-k (k=10) most influential causal edges extracted and pruned"
        ],
        ("3. Time-Ordered Forensic Evidence Subgraphs:", "Selected explanatory edges are sorted strictly by block timestamp t, reconstructing the exact chronological fund dissipation path for regulatory compliance officers."),
        ("4. Automated Regulatory SAR Narrative Generation:", "Converts causal evidence subgraphs directly into structured Suspicious Activity Report dossiers (JSON/Markdown format) containing: Flagged txId, Predicted Typology, Confidence Score, and Step-by-Step Laundering Chain."),
        ("5. Interactive Compliance Triage Dashboard:", "Integrated with FastAPI backend (port 8000) and Streamlit dashboard for real-time compliance review.")
    ]
    format_content(b20, items20, font_size=18, space_after=4)

    # =========================================================================
    # SLIDE 21 (NEW): Executive Status Matrix (Phase 1 vs. Phase 2 Scope)
    # =========================================================================
    s_matrix, t_mat, c_mat = clone_slide_with_college_branding(slide_ref)
    format_title(t_mat, "Executive Status Matrix: Phase 1 Achieved vs. Phase 2 Scope", size=32)
    
    # Remove text box and add a beautifully styled table
    c_mat._element.getparent().remove(c_mat._element)
    
    rows, cols = 7, 5
    t_left, t_top, t_w, t_h = Inches(0.82), Inches(2.0), Inches(18.35), Inches(7.5)
    tbl_shape = s_matrix.shapes.add_table(rows, cols, t_left, t_top, t_w, t_h)
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.3)   # Obj
    tbl.columns[1].width = Inches(5.2)   # Methodology
    tbl.columns[2].width = Inches(4.35)  # Key Artefact
    tbl.columns[3].width = Inches(2.6)   # Phase 1 Status
    tbl.columns[4].width = Inches(4.9)   # Phase 2 Scope

    mat_headers = ["Obj.", "Methodology & Technical Focus", "Key Deliverables & Code Artefacts", "Phase 1 Status", "Phase 2 Target Scope"]
    for j, h in enumerate(mat_headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(17)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER if j in [0, 3] else PP_ALIGN.LEFT

    matrix_rows = [
        ("O1", "Temporal Graph Construction, 6 engineered topological indicators, chronological leak-free splits",
         "src/data_loader.py; elliptic_graph.pt (172d tensor); tests/test_no_leakage.py",
         "COMPLETED", "Pipeline sealed; feeds inductive chronological test split (t in [43, 49])"),
        ("O2", "Learnable Fourier Time Encoding with trainable ω, φ; causal temporal neighbor sampling (tj <= ti)",
         "src/models.py (LearnableFourierTimeEncoder, TGATConv); gradient flow confirmed",
         "COMPLETED", "Ablation study isolating ω learnability vs. fixed sinusoidal baseline"),
        ("O3", "Shared 128d TGAT encoder + 3 FFN pattern heads; class-weighted BCE loss; pattern mining",
         "src/models.py (MultiPatternTGAT); src/pattern_mining.py; src/train.py",
         "IN PROGRESS", "Asymptotic convergence, Cosine Annealing, Focal Loss (γ=2.0), Global Binary Head"),
        ("O4", "GNNExplainer mutual info edge masking; chronological subgraph extraction; SAR generator",
         "src/explain.py; interactive Streamlit dashboard (app/dashboard.py); FastAPI backend",
         "IMPLEMENTED", "Quantitative explanation auditing (Fidelity+, Fidelity-, Subgraph Sparsity)"),
        ("O5", "Comparative Benchmarking against 6 baselines (GCN, GAT, GraphSAGE, GNN-LSTM, Fixed TGAT)",
         "src/baselines.py; evaluation harness architecture (src/evaluate.py)",
         "SCHEDULED", "Exhaustive evaluation across Macro-F1, Precision, Recall, AUC-ROC, AUPRC on test split"),
        ("O5", "Controlled Ablation Experiments, 49-Window Temporal Drift & Regulatory Compliance Validation",
         "Experiment tracking suite; draft conference paper submitted to MARC 2027",
         "SCHEDULED", "3 systematic ablations (time, multi-task, features); 49-window temporal drift analysis")
    ]

    for i, row in enumerate(matrix_rows, start=1):
        bg = RGBColor(255, 255, 255) if i % 2 == 1 else RGBColor(241, 245, 249)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(15)
            if j == 0:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.color.rgb = DARK_NAVY
            elif j == 3:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                if val == "COMPLETED":
                    p.font.color.rgb = GREEN_TXT
                elif val == "IN PROGRESS":
                    p.font.color.rgb = AMBER_TXT
                elif val == "IMPLEMENTED":
                    p.font.color.rgb = GREEN_TXT
                else:
                    p.font.color.rgb = SKY_TXT
            else:
                p.alignment = PP_ALIGN.LEFT
                p.font.color.rgb = DARK_CHARCOAL

    # =========================================================================
    # SLIDE 22 (NEW - MAJOR REQUIREMENT): Research Publication (MARC 2027 Conference)
    # =========================================================================
    s_pub, t_pub, c_pub = clone_slide_with_college_branding(slide_ref)
    format_title(t_pub, "Research Publication: Paper Submitted to MARC 2027 (Springer LNEE)", size=32)
    items_pub = [
        ("Conference Target & Acceptance Track:", "5th International Conference on Machine Learning, Advances in Computing, Renewable Energy and Communication (MARC 2027)"),
        [
            "• Host Institution: School of Science & Technology, Swami Rama Himalayan University (SRHU), Dehradun, India",
            "• Conference Dates: January 21st – 22nd, 2027 (Hybrid Mode)  |  Official Portal: https://marc2027.srhu.edu.in/",
            "• Publication Proceedings: Springer — Lecture Notes in Electrical Engineering (LNEE)",
            "• Academic Indexing: Indexed in Scopus, EI Compendex, INSPEC, and SCImago (High-Impact Academic Venue)"
        ],
        ("Paper Title & Authorship:", "\"Explainable Temporal Subgraph Learning for Multi-Pattern Cryptocurrency Laundering Detection\""),
        [
            "• Authors: Anshu Kumari (1st Author / Presenter), Dr. Janani V S (Guide), Dr. Aruna S K (Co-Guide)",
            "• Institutional Affiliation: Department of AI & Data Science Engineering, School of Engineering & Technology, CHRIST University, Bangalore",
            "• Current Submission Status: SUBMITTED (Full 12–15 Page Manuscript Draft in Springer svproc.cls LaTeX Format)"
        ],
        ("Submitted Content & Implemented Objectives Covered in Paper:", "The conference paper directly presents the verified Phase 1 research deliverables:"),
        [
            "• Objective 1: Directed temporal transaction graph construction & 172-dimensional topological feature expansion from 203,769 Elliptic transactions.",
            "• Objective 2: Continuous Learnable Fourier Time Encoding (trainable ω, φ) and causal temporal attention masking (t_j <= t_i) eliminating data leakage.",
            "• Objective 3 (Preliminary): Multi-pattern classification heads detecting smurfing (AUC-ROC ≈ 0.96) and rapid layering chains.",
            "• Objective 4: GNNExplainer forensic subgraph extraction producing time-ordered evidence dossiers for automated Suspicious Activity Report (SAR) generation."
        ]
    ]
    format_content(c_pub, items_pub, font_size=18, space_after=4)

    # =========================================================================
    # SLIDE 23 (NEW): Progress Made Towards Remaining Objectives (Phase 2 Focus)
    # =========================================================================
    s_p2, t_p2, c_p2 = clone_slide_with_college_branding(slide_ref)
    format_title(t_p2, "Progress Made Towards Remaining Objectives (Phase 2 Focus)", size=32)
    items_p2 = [
        ("1. Asymptotic Model Training & Loss Function Enhancement (O3):", "Building upon the Phase 1 preliminary training runs:"),
        [
            "• Cosine Annealing Learning Rate Schedule: Implemented cyclic annealing with warmup to navigate complex multi-task loss landscapes.",
            "• Validation-Based Early Stopping: Configured strict early-stopping (patience = 15) monitoring validation macro-F1 to prevent overfitting.",
            "• Focal Loss Integration (γ = 2.0): Transitioning from standard BCE to Focal Loss: L_focal = -α_t (1 - p_t)^γ log(p_t) to dynamically down-weight easy licit transactions and focus gradients on the hard 2.2% illicit minority class."
        ],
        ("2. Dedicated Global Binary Illicit Classification Head:", "In addition to the 3 structural typology heads, constructing a 4th classification head dedicated to global binary illicit prediction. Solves real-world compliance triage: supplies a single illicit risk score alongside structural pattern attribution."),
        ("3. Standardized Comparative Baseline Suite (O5):", "Built a unified evaluation harness in src/baselines.py and src/evaluate.py ready to benchmark against 6 competitive baselines: (1) Rule-based heuristic, (2) Static GCN, (3) Static GAT, (4) Inductive GraphSAGE, (5) Decoupled GNN-LSTM, and (6) Fixed-frequency TGAT."),
        ("4. Quantitative Explainability & Subgraph Auditing Framework (O4/O5):", "Moving from qualitative visualization to formal quantitative auditing:"),
        [
            "• Fidelity+ Metric: Measures the drop in predicted probability when explanatory subgraph edges are removed (higher drop = higher fidelity).",
            "• Fidelity- Metric: Measures prediction retention when only the explanatory subgraph is retained.",
            "• Subgraph Sparsity: Quantifies evidence compactness: Sparsity = 1 - (|E_subgraph| / |E_neighborhood|)."
        ]
    ]
    format_content(c_p2, items_p2, font_size=18, space_after=4)

    # =========================================================================
    # SLIDE 24 (NEW): Phase 2 Evaluation Framework & Ablation Plan
    # =========================================================================
    s_abl, t_abl, c_abl = clone_slide_with_college_branding(slide_ref)
    format_title(t_abl, "Phase 2 Empirical Evaluation & Ablation Framework", size=32)
    items_abl = [
        ("1. Full-Spectrum Evaluation Metrics (Evaluated on Chronological Test Split t in [43, 49]):", "Evaluated strictly on 26,074 unseen future transactions across 5 standardized random seeds:"),
        [
            "• Macro-F1 & Micro-F1: Balanced harmonic mean evaluating minority illicit detection against overwhelming licit volume.",
            "• Precision, Recall & Specificity: Critical operational measures quantifying false-positive alert burden vs. undetected crime.",
            "• Area Under Precision-Recall Curve (AUPRC): The primary benchmark metric for AML triage under 2.2% class imbalance; heavily penalizes false-positive alerts compared to easily inflated AUC-ROC scores."
        ],
        ("2. Three Systematic Controlled Ablation Experiments:", "Isolating the precise performance contribution of each architectural innovation:"),
        [
            "• Ablation 1 (Temporal Encoding): Static GAT vs. Fixed Sinusoidal TGAT vs. Learnable Fourier TGAT (proves the exact value of trainable frequencies ω).",
            "• Ablation 2 (Architecture Design): Shared 128d Multi-Task Encoder vs. Three Disjoint Single-Task Models (proves 67% parameter efficiency & inductive transfer).",
            "• Ablation 3 (Feature Engineering): Raw 166 Elliptic features vs. Expanded 172 Topological Features (proves the lift provided by O1 degree and velocity indicators)."
        ],
        ("3. Cross-Window Temporal Stability & Network Drift Analysis:", "Evaluating rolling-window performance across all 49 sequential block intervals to measure model resilience against major cryptocurrency network shocks and darknet market disruptions."),
        ("4. Statutory SAR Compliance Review:", "Conducting structured qualitative validation of generated SAR dossiers against FinCEN and FATF compliance reporting guidelines.")
    ]
    format_content(c_abl, items_abl, font_size=18, space_after=4)

    # =========================================================================
    # SLIDE 25: Phase 2 Implementation Timeline & Milestones (16-Week Roadmap)
    # =========================================================================
    s22 = prs.slides[21]
    t22 = get_shape(s22, 'TextBox 11')
    format_title(t22, "Phase 2 Implementation Timeline & Milestones (16-Week Roadmap)", size=32)
    
    # Replace old table with clean 4-stage Phase 2 timeline table
    old_tbl = get_shape(s22, 'Table 19')
    if old_tbl:
        old_tbl._element.getparent().remove(old_tbl._element)

    t22_left, t22_top, t22_w, t22_h = Inches(0.82), Inches(2.0), Inches(18.35), Inches(7.5)
    tbl22_shape = s22.shapes.add_table(5, 4, t22_left, t22_top, t22_w, t22_h)
    tbl22 = tbl22_shape.table
    tbl22.columns[0].width = Inches(3.2)   # Stage
    tbl22.columns[1].width = Inches(2.6)   # Duration
    tbl22.columns[2].width = Inches(7.55)  # Key Research Tasks & Activities
    tbl22.columns[3].width = Inches(5.0)   # Planned Deliverables & Milestones

    t22_headers = ["Phase 2 Stage", "Duration & Period", "Key Research Tasks & Implementation Activities", "Milestone Deliverables"]
    for j, h in enumerate(t22_headers):
        cell = tbl22.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(17)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER if j in [0, 1] else PP_ALIGN.LEFT

    t22_data = [
        ("STAGE 1: Convergence & Loss Calibration", "Weeks 1 – 4\n(Nov – Dec 2026)",
         "• Complete asymptotic training of MultiPatternTGAT using Cosine Annealing learning rate schedule.\n• Calibrate Focal Loss (γ=2.0) to stabilize gradient updates against 2.2% illicit imbalance.\n• Finalize dedicated global binary illicit classification head alongside typology heads.",
         "Asymptotically converged model checkpoint (temporalaml_best.pth); loss curve verification."),
        ("STAGE 2: Baseline Benchmarking", "Weeks 5 – 8\n(Dec 2026 – Jan 2027)",
         "• Execute standardized comparative benchmarking across 6 models (Heuristic, GCN, static GAT, GraphSAGE, GNN-LSTM, Fixed TGAT).\n• Evaluate on chronological inductive test split (t in [43, 49]) over 5 random seeds.\n• Compute Macro-F1, Precision, Recall, AUC-ROC, and AUPRC with paired t-tests.",
         "Full benchmark comparative performance table; statistical significance verification."),
        ("STAGE 3: Ablations, Drift & Auditing", "Weeks 9 – 11\n(Jan – Feb 2027)",
         "• Run 3 systematic controlled ablation studies (Time Encoding, Multi-Task Architecture, Features).\n• Conduct 49-window temporal drift analysis across rolling test partitions.\n• Execute quantitative explainability audits: compute Fidelity+, Fidelity-, and Subgraph Sparsity.",
         "Ablation empirical summary; drift robustness curves; quantitative explanation audit dossier."),
        ("STAGE 4: Dissemination & Thesis", "Weeks 12 – 16\n(Feb – Mar 2027)",
         "• Present accepted paper at MARC 2027 conference (Springer LNEE proceedings).\n• Conduct structured regulatory SAR narrative validation against FinCEN guidelines.\n• Compile final 5-chapter Master's dissertation thesis and prepare defense Viva presentation.",
         "Springer LNEE conference publication; final Master's dissertation thesis; Viva defense.")
    ]

    for i, row in enumerate(t22_data, start=1):
        bg = RGBColor(255, 255, 255) if i % 2 == 1 else RGBColor(241, 245, 249)
        for j, val in enumerate(row):
            cell = tbl22.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(14.5)
            if j == 0:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.color.rgb = DARK_NAVY
            elif j == 1:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.color.rgb = BLUE_ACCENT
            else:
                p.alignment = PP_ALIGN.LEFT
                p.font.color.rgb = DARK_CHARCOAL

    # =========================================================================
    # SLIDE 23: Conclusion & Readiness for Phase 2
    # =========================================================================
    s23 = prs.slides[22]
    t23 = get_shape(s23, 'TextBox 11')
    b23 = get_shape(s23, 'TextBox 12')
    format_title(t23, "Conclusion & Readiness for Phase 2 Defense", size=34)
    items23 = [
        ("1. Robust Phase 1 Technical Foundation:", "Objectives 1 and 2 are fully completed and mathematically verified; Objective 4 is implemented with an interactive dashboard and automated SAR narrative engine; Objective 3 architecture and baseline training passes are operational."),
        ("2. Leak-Free Chronological Integrity:", "Strict temporal partitioning (t <= 34 train, 35 <= t <= 42 val, 43 <= t <= 49 test) combined with training-only feature normalization guarantees zero look-ahead data leakage across all 49 sequential block intervals."),
        ("3. Proven Mathematical Novelty:", "Trainable Fourier frequencies (ω in R^64) successfully backpropagate gradients (||∂L/∂ω|| > 0), overcoming linguistic fixed-frequency limitations to adapt directly to heavy-tailed cryptocurrency transfer velocities."),
        ("4. Active Research Dissemination:", "A full conference paper titled \"Explainable Temporal Subgraph Learning for Multi-Pattern Cryptocurrency Laundering Detection\" detailing the implemented Phase 1 objectives has been submitted to MARC 2027 (Springer LNEE Proceedings, Scopus-indexed)."),
        ("5. Clear Roadmap for Phase 2 Execution:", "All experimental harnesses, baseline models, ablation protocols, and evaluation metrics are fully engineered and ready for 16-week execution leading to the final Master's dissertation thesis defense.")
    ]
    format_content(b23, items23, font_size=18.5, space_after=6)

    # Reorder slides so that the 4 newly cloned slides (s_matrix, s_pub, s_p2, s_abl)
    # are placed logically right before Slide 22 (Timeline), Slide 23 (Conclusion), etc.
    sldIdLst = prs.part._element.sldIdLst
    # The 4 new slides were appended at the end of sldIdLst
    new_slides_elems = list(sldIdLst)[-4:]
    for elem in new_slides_elems:
        sldIdLst.remove(elem)
    
    # Insert them at index 20 (after Slide 20: Objective 4)
    target_idx = 20
    for idx_offset, elem in enumerate(new_slides_elems):
        sldIdLst.insert(target_idx + idx_offset, elem)

    output_path = 'TemporalAML_Review_0_Phase_II.pptx'
    prs.save(output_path)
    print(f"Successfully generated college-format presentation: {output_path}")
    print(f"Total slides in output presentation: {len(prs.slides)}")

if __name__ == "__main__":
    build_presentation()
