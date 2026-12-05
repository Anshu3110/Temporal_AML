import os
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Theme Colors
    NAVY = RGBColor(10, 25, 47)         # #0A192F Deep Navy
    MID_NAVY = RGBColor(15, 42, 74)     # #0F2A4A
    BLUE = RGBColor(2, 132, 199)        # #0284C7 Vibrant Blue
    DARK_BLUE = RGBColor(0, 45, 98)     # #002D62
    BG_LIGHT = RGBColor(248, 250, 252)  # #F8FAFC Clean Light Slate
    CARD_BG = RGBColor(255, 255, 255)   # #FFFFFF Pure White
    BORDER_COL = RGBColor(226, 232, 240)# #E2E8F0 Subtle Border
    TEXT_DARK = RGBColor(15, 23, 42)    # #0F172A Primary Dark Slate
    TEXT_MUTED = RGBColor(71, 85, 105)  # #475569 Slate Muted
    TEXT_LIGHT = RGBColor(241, 245, 249)# #F1F5F9 Off-white
    
    # Status Colors
    GREEN_BG = RGBColor(220, 252, 231)  # #DCFCE7
    GREEN_TXT = RGBColor(22, 101, 52)   # #166534
    GREEN_BORDER = RGBColor(34, 197, 94)# #22C55E

    AMBER_BG = RGBColor(254, 243, 199)  # #FEF3C7
    AMBER_TXT = RGBColor(146, 64, 14)   # #92400E
    AMBER_BORDER = RGBColor(245, 158, 11)

    SKY_BG = RGBColor(224, 242, 254)    # #E0F2FE
    SKY_TXT = RGBColor(3, 105, 161)     # #0369A1
    SKY_BORDER = RGBColor(56, 189, 248)

    def set_slide_background(slide, color):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = color
        bg.line.fill.background()
        return bg

    def add_header(slide, title_text, category="DISSERTATION PHASE II — REVIEW 0"):
        # Header category tracker
        tb_cat = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.3))
        p_cat = tb_cat.text_frame.paragraphs[0]
        p_cat.text = category.upper()
        p_cat.font.size = Pt(10)
        p_cat.font.bold = True
        p_cat.font.color.rgb = BLUE

        # Main slide title
        tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.68), Inches(11.7), Inches(0.65))
        p_title = tb_title.text_frame.paragraphs[0]
        p_title.text = title_text
        p_title.font.size = Pt(22)
        p_title.font.bold = True
        p_title.font.color.rgb = DARK_BLUE

        # Subtle bottom rule
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.35), Inches(11.733), Inches(0.02))
        line.fill.solid()
        line.fill.fore_color.rgb = BORDER_COL
        line.line.fill.background()

    def add_card(slide, left, top, width, height, bg=CARD_BG, border=BORDER_COL):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg
        if border:
            card.line.color.rgb = border
            card.line.width = Pt(1)
        else:
            card.line.fill.background()
        return card

    def add_badge(slide, left, top, width, height, text, bg, txt_col, border=None):
        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        badge.fill.solid()
        badge.fill.fore_color.rgb = bg
        if border:
            badge.line.color.rgb = border
            badge.line.width = Pt(1)
        else:
            badge.line.fill.background()
        tf = badge.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = text
        p.font.size = Pt(9)
        p.font.bold = True
        p.font.color.rgb = txt_col
        return badge

    # =========================================================================
    # SLIDE 1: Title Slide (Dark Theme)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, NAVY)

    # Decorative top bar
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # University & Department tag
    tb_u = s1.shapes.add_textbox(Inches(1.0), Inches(0.8), Inches(11.3), Inches(0.5))
    p_u = tb_u.text_frame.paragraphs[0]
    p_u.text = "CHRIST (DEEMED TO BE UNIVERSITY), BANGALORE  |  SCHOOL OF ENGINEERING & TECHNOLOGY"
    p_u.font.size = Pt(12)
    p_u.font.bold = True
    p_u.font.color.rgb = BLUE

    # Department
    tb_dept = s1.shapes.add_textbox(Inches(1.0), Inches(1.15), Inches(11.3), Inches(0.4))
    p_dept = tb_dept.text_frame.paragraphs[0]
    p_dept.text = "Department of Artificial Intelligence & Data Science Engineering  •  M.Tech in Data Science (3MTDS)"
    p_dept.font.size = Pt(11)
    p_dept.font.color.rgb = RGBColor(148, 163, 184)

    # Milestone Tag
    add_badge(s1, Inches(1.0), Inches(1.85), Inches(3.2), Inches(0.35),
              "DISSERTATION PHASE II — REVIEW 0", RGBColor(15, 42, 74), RGBColor(56, 189, 248), border=RGBColor(56, 189, 248))

    # Project Title
    tb_t = s1.shapes.add_textbox(Inches(1.0), Inches(2.35), Inches(11.3), Inches(1.6))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p_t1 = tf_t.paragraphs[0]
    p_t1.text = "TemporalAML: Temporal Graph Attention Networks"
    p_t1.font.size = Pt(30)
    p_t1.font.bold = True
    p_t1.font.color.rgb = RGBColor(255, 255, 255)

    p_t2 = tf_t.add_paragraph()
    p_t2.text = "with Learnable Fourier Time Encoding for Explainable Multi-Pattern Anti-Money Laundering in Cryptocurrency Transactions"
    p_t2.font.size = Pt(20)
    p_t2.font.color.rgb = RGBColor(186, 230, 253)

    # Card with Candidate & Guide Details
    c_info = add_card(s1, Inches(1.0), Inches(4.3), Inches(11.333), Inches(2.3), bg=MID_NAVY, border=RGBColor(30, 58, 95))
    
    # Left column: Candidate
    tb_c1 = s1.shapes.add_textbox(Inches(1.4), Inches(4.55), Inches(5.0), Inches(1.8))
    tf_c1 = tb_c1.text_frame
    p1 = tf_c1.paragraphs[0]
    p1.text = "PRESENTER / CANDIDATE"
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = BLUE

    p2 = tf_c1.add_paragraph()
    p2.text = "Anshu Kumari"
    p2.font.size = Pt(18)
    p2.font.bold = True
    p2.font.color.rgb = RGBColor(255, 255, 255)

    p3 = tf_c1.add_paragraph()
    p3.text = "Register No: 2567203  |  Class: 3MTDS\nSpecialization: Artificial Intelligence & Data Science"
    p3.font.size = Pt(12)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # Right column: Faculty Guides
    tb_c2 = s1.shapes.add_textbox(Inches(6.8), Inches(4.55), Inches(5.2), Inches(1.8))
    tf_c2 = tb_c2.text_frame
    p_g0 = tf_c2.paragraphs[0]
    p_g0.text = "SUPERVISORY COMMITTEE"
    p_g0.font.size = Pt(11)
    p_g0.font.bold = True
    p_g0.font.color.rgb = BLUE

    p_g1 = tf_c2.add_paragraph()
    p_g1.text = "Dr. Janani V S"
    p_g1.font.size = Pt(16)
    p_g1.font.bold = True
    p_g1.font.color.rgb = RGBColor(255, 255, 255)
    r_g1 = p_g1.add_run()
    r_g1.text = "  (Guide)"
    r_g1.font.size = Pt(12)
    r_g1.font.color.rgb = RGBColor(148, 163, 184)

    p_g2 = tf_c2.add_paragraph()
    p_g2.text = "Dr. Aruna S K"
    p_g2.font.size = Pt(16)
    p_g2.font.bold = True
    p_g2.font.color.rgb = RGBColor(255, 255, 255)
    r_g2 = p_g2.add_run()
    r_g2.text = "  (Co-Guide)"
    r_g2.font.size = Pt(12)
    r_g2.font.color.rgb = RGBColor(148, 163, 184)

    p_g3 = tf_c2.add_paragraph()
    p_g3.text = "Department of Artificial Intelligence & Data Science Engineering"
    p_g3.font.size = Pt(11)
    p_g3.font.color.rgb = RGBColor(203, 213, 225)

    # =========================================================================
    # SLIDE 2: Context, Motivation & Research Problem
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, BG_LIGHT)
    add_header(s2, "Context, Motivation & Research Problem", "BACKGROUND & RESEARCH NEED")

    # Card 1: The Problem
    add_card(s2, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.3))
    tb_p1 = s2.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.2), Inches(4.9))
    tf_p1 = tb_p1.text_frame
    tf_p1.word_wrap = True
    p = tf_p1.paragraphs[0]
    p.text = "Cryptocurrency Financial Crime Crisis"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_p1 = [
        ("Global AML Pressure:", "UNODC estimates $800B – $2T (2-5% global GDP) is laundered annually. Illicit crypto transaction volume surpassed record highs."),
        ("Pseudonymous UTXO Ledgers:", "Bitcoin uses Unspent Transaction Outputs (UTXO). Value flows across multi-input/multi-output directed graphs, hiding beneficiaries behind ephemeral hashes."),
        ("Sophisticated Laundering Typologies:", "Laundering relies on dynamic temporal behaviors:"),
        (" • Smurfing / Peeling:", "Breaking large illicit pools into fractional transfers under reporting thresholds."),
        (" • Layering Chains:", "Rapid consecutive hops across dozens of addresses in minutes to outrun freezing orders."),
        (" • Dormancy & Churn:", "Staggered delays and synthetic velocity to evade static rule-based monitors.")
    ]
    for head, body in items_p1:
        p = tf_p1.add_paragraph()
        p.space_before = Pt(4)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(11)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(11)
        r2.font.color.rgb = TEXT_MUTED

    # Card 2: Existing GNN Limitations & Gap
    add_card(s2, Inches(6.8), Inches(1.6), Inches(5.733), Inches(5.3))
    tb_p2 = s2.shapes.add_textbox(Inches(7.0), Inches(1.8), Inches(5.333), Inches(4.9))
    tf_p2 = tb_p2.text_frame
    tf_p2.word_wrap = True
    p = tf_p2.paragraphs[0]
    p.text = "Critical Limitations of Existing Approaches"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = RGBColor(185, 28, 28)

    items_p2 = [
        ("1. Static GNNs (GCN / GAT):", "Collapse temporal edges into flat static graphs. Causes temporal look-ahead leakage and erases velocity signals essential to detect fast layering."),
        ("2. Discrete Snapshot Models (EvolveGCN):", "Update weights on coarse discrete intervals; blind to sub-interval transaction tempo where rapid hops occur within minutes."),
        ("3. Fixed Harmonic TGAT (Xu et al.):", "Uses fixed sinusoidal token positional encodings. Cannot adapt to the bursty, power-law inter-arrival dynamics of blockchain ledgers."),
        ("4. Solitary Binary Indicators:", "Classify only 'illicit vs. licit' without identifying specific structural typology, offering zero investigative guidance to compliance officers."),
        ("5. Opaque Black-Box Predictions:", "Lack time-ordered evidentiary subgraphs required for statutory Suspicious Activity Report (SAR) regulatory filing.")
    ]
    for head, body in items_p2:
        p = tf_p2.add_paragraph()
        p.space_before = Pt(5)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(11)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(11)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 3: Research Aim & Technical Objectives
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, BG_LIGHT)
    add_header(s3, "Research Aim & Specific Objectives", "RESEARCH DESIGN")

    # Research Aim Banner
    aim_box = add_card(s3, Inches(0.8), Inches(1.55), Inches(11.733), Inches(1.05), bg=MID_NAVY, border=None)
    tb_aim = s3.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(11.333), Inches(0.85))
    tf_aim = tb_aim.text_frame
    tf_aim.word_wrap = True
    p_a0 = tf_aim.paragraphs[0]
    p_a0.text = "RESEARCH AIM"
    p_a0.font.size = Pt(10)
    p_a0.font.bold = True
    p_a0.font.color.rgb = BLUE
    p_a1 = tf_aim.add_paragraph()
    p_a1.text = "\"To design, implement, and validate a Temporal Graph Attention Network equipped with learnable Fourier time encoding for explainable multi-pattern Anti-Money Laundering detection in cryptocurrency transaction networks.\""
    p_a1.font.size = Pt(13)
    p_a1.font.italic = True
    p_a1.font.color.rgb = RGBColor(255, 255, 255)

    # 4 Core Objectives + Phase 2 Objective in structured cards
    objs = [
        ("O1", "Temporal Graph Pipeline & Leak-Free Splits",
         "Construct a directed temporal graph from 203,769 Elliptic transactions across 49 block windows. Engineer 6 topological features (166->172 dims) and enforce leak-free chronological splits.",
         "Phase 1: Completed", GREEN_BG, GREEN_TXT, GREEN_BORDER),
        ("O2", "Trainable Fourier Time Encoding & Causal Masking",
         "Formulate learnable harmonic frequencies (ω) and phase shifts (φ) within TGAT attention, backed by strictly causal neighbor sampling (tj <= ti) to capture non-stationary transfer velocities.",
         "Phase 1: Completed", GREEN_BG, GREEN_TXT, GREEN_BORDER),
        ("O3", "Multi-Typology Joint Architecture",
         "Engineer 3 parallel pattern-specific detection heads atop a shared 128-dim TGAT encoder for Circular Transfers, Layering Chains, and Smurfing, supervised by weighted multi-task loss.",
         "Phase 1 Implemented / Training Ongoing", AMBER_BG, AMBER_TXT, AMBER_BORDER),
        ("O4", "Forensic Subgraph Explainability & SAR Generation",
         "Adapt GNNExplainer to extract chronologically ordered causal evidence subgraphs for alerted transactions, automatically compiling structured Suspicious Activity Reports (SAR).",
         "Phase 1: Implemented", GREEN_BG, GREEN_TXT, GREEN_BORDER),
        ("O5", "Comprehensive Benchmarking, Ablations & Drift (Phase 2)",
         "Full-scale asymptotic training, comparative benchmarking against 6 baselines (GCN, GAT, GraphSAGE, GNN-LSTM, Fixed TGAT), comprehensive ablation studies, and temporal drift analysis.",
         "Phase 2: Core Focus", SKY_BG, SKY_TXT, SKY_BORDER)
    ]

    for idx, (oid, title, desc, status_text, s_bg, s_txt, s_border) in enumerate(objs):
        card_top = Inches(2.78 + idx * 0.88)
        card = add_card(s3, Inches(0.8), card_top, Inches(11.733), Inches(0.8), bg=CARD_BG)
        
        # ID Box
        id_badge = add_badge(s3, Inches(0.95), card_top + Inches(0.18), Inches(0.65), Inches(0.42),
                             oid, BLUE, RGBColor(255, 255, 255))
        
        # Text
        tb_o = s3.shapes.add_textbox(Inches(1.75), card_top + Inches(0.08), Inches(7.5), Inches(0.65))
        tf_o = tb_o.text_frame
        tf_o.word_wrap = True
        p_t = tf_o.paragraphs[0]
        p_t.text = title
        p_t.font.size = Pt(12)
        p_t.font.bold = True
        p_t.font.color.rgb = DARK_BLUE
        
        p_d = tf_o.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(10)
        p_d.font.color.rgb = TEXT_MUTED

        # Status badge
        add_badge(s3, Inches(9.4), card_top + Inches(0.2), Inches(3.0), Inches(0.38),
                  status_text, s_bg, s_txt, border=s_border)

    # =========================================================================
    # SLIDE 4: Executive Status Matrix (Phase 1 vs. Phase 2)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, BG_LIGHT)
    add_header(s4, "Executive Status Matrix: Phase 1 vs. Phase 2 Scope", "STATUS OVERVIEW")

    # Table layout
    rows, cols = 7, 5
    left, top, width, height = Inches(0.8), Inches(1.6), Inches(11.733), Inches(5.2)
    tbl_shape = s4.shapes.add_table(rows, cols, left, top, width, height)
    tbl = tbl_shape.table

    # Column widths
    tbl.columns[0].width = Inches(0.9)   # Obj
    tbl.columns[1].width = Inches(3.2)   # Methodology & Focus
    tbl.columns[2].width = Inches(2.6)   # Deliverables / Key Artefact
    tbl.columns[3].width = Inches(1.8)   # Phase 1 Status
    tbl.columns[4].width = Inches(3.233) # Phase 2 Planned Scope

    headers = ["Obj.", "Methodology & Technical Focus", "Phase 1 Key Deliverable", "Phase 1 Status", "Phase 2 Target Scope"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_BLUE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.alignment = PP_ALIGN.CENTER if j in [0, 3] else PP_ALIGN.LEFT

    matrix_data = [
        ("O1", "Temporal Graph Construction, 6 engineered features, leak-free normalization",
         "data_loader.py; elliptic_graph.pt; 172-dim tensor; test_no_leakage.py",
         "COMPLETED", "Pipeline sealed; supports inductive test split (t in [43, 49])"),
        ("O2", "Learnable Fourier Time Encoding with trainable ω, φ; causal neighbor sampling",
         "src/models.py (FourierTimeEncoder, TGATConv); gradient flow verified",
         "COMPLETED", "Ablation study isolating ω learnability vs. fixed sinusoidal baseline"),
        ("O3", "Shared 128-dim TGAT encoder + 3 pattern heads; joint WBCE loss; pattern mining",
         "src/models.py (MultiPatternTGAT); src/train.py; preliminary training runs",
         "IN PROGRESS", "Asymptotic convergence, Cosine Annealing, Focal Loss (γ=2.0)"),
        ("O4", "GNNExplainer mutual info edge masking; time-ordered subgraph; SAR generator",
         "src/explain.py; interactive Streamlit & FastAPI compliance dashboard",
         "IMPLEMENTED", "Quantitative explanation audits (Fidelity+, Subgraph Sparsity)"),
        ("O5", "Comparative Benchmarking against 6 baselines (GCN, GAT, GraphSAGE, GNN-LSTM)",
         "src/baselines.py; evaluation harness architecture",
         "SCHEDULED", "Full benchmarking across Macro-F1, Precision, Recall, AUC-ROC, AUPRC"),
        ("O5", "Controlled Ablations, Temporal Drift Analysis & Binary Head Extension",
         "Experiment tracking suite; draft conference paper",
         "SCHEDULED", "3 core ablations (time, multi-task, features); 49-window temporal drift")
    ]

    for i, row in enumerate(matrix_data, start=1):
        bg = CARD_BG if i % 2 == 1 else RGBColor(241, 245, 249)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(10)
            if j == 0:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True
                p.font.color.rgb = DARK_BLUE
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
                p.font.color.rgb = TEXT_DARK

    # =========================================================================
    # SLIDE 5: Objective 1 Achieved (Temporal Graph & Zero Leakage)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, BG_LIGHT)
    add_header(s5, "Objective 1: Temporal Graph Construction & Zero-Leakage Pipeline", "PHASE 1 DELIVERABLE")

    # 3 Stat Cards on Top
    stats = [
        ("203,769", "Transaction Vertices", "Elliptic Bitcoin benchmark across 49 block intervals"),
        ("234,355", "Directed Transfer Edges", "Contiguous edge tensor E in Z^(2 x 234355)"),
        ("172 Dims", "Feature Representation", "166 original features + 6 engineered topological indicators")
    ]
    for idx, (num, label, desc) in enumerate(stats):
        cx = Inches(0.8 + idx * 4.0)
        c = add_card(s5, cx, Inches(1.55), Inches(3.733), Inches(1.3), bg=CARD_BG)
        tb_s = s5.shapes.add_textbox(cx + Inches(0.15), Inches(1.65), Inches(3.433), Inches(1.1))
        tf_s = tb_s.text_frame
        p_num = tf_s.paragraphs[0]
        p_num.text = num
        p_num.font.size = Pt(22)
        p_num.font.bold = True
        p_num.font.color.rgb = DARK_BLUE
        
        p_lbl = tf_s.add_paragraph()
        p_lbl.text = label.upper()
        p_lbl.font.size = Pt(10)
        p_lbl.font.bold = True
        p_lbl.font.color.rgb = BLUE
        
        p_dsc = tf_s.add_paragraph()
        p_dsc.text = desc
        p_dsc.font.size = Pt(9.5)
        p_dsc.font.color.rgb = TEXT_MUTED

    # Detailed Content Cards
    # Left: Feature Engineering
    add_card(s5, Inches(0.8), Inches(3.05), Inches(5.7), Inches(3.9))
    tb_fe = s5.shapes.add_textbox(Inches(1.0), Inches(3.2), Inches(5.3), Inches(3.6))
    tf_fe = tb_fe.text_frame
    tf_fe.word_wrap = True
    p = tf_fe.paragraphs[0]
    p.text = "6 Engineered Topological Indicators"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    fe_items = [
        ("1. In-Degree (din):", "Tracks aggregation of funds into single intermediary wallets."),
        ("2. Out-Degree (dout):", "Identifies rapid fan-out peeling and smurfing dispersal patterns."),
        ("3. Total Degree (dtot):", "din + dout; captures aggregate hub routing intensity."),
        ("4. Fan-In Ratio:", "din / (dtot + eps); isolates collector consolidation nodes."),
        ("5. Fan-Out Ratio:", "dout / (dtot + eps); isolates distributor smurfing nodes."),
        ("6. Local Delta-t (Δt):", "Time interval to immediate predecessor transaction; quantifies laundering velocity.")
    ]
    for head, body in fe_items:
        p = tf_fe.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = TEXT_MUTED

    # Right: Strict Chronological Splitting & Leak-Free Guarantee
    add_card(s5, Inches(6.8), Inches(3.05), Inches(5.733), Inches(3.9))
    tb_sp = s5.shapes.add_textbox(Inches(7.0), Inches(3.2), Inches(5.333), Inches(3.6))
    tf_sp = tb_sp.text_frame
    tf_sp.word_wrap = True
    p = tf_sp.paragraphs[0]
    p.text = "Strict Chronological Split & Zero Leakage"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    sp_items = [
        ("Chronological Partitioning:", "Random k-fold splitting violates causality. We enforce temporal ordering across all 49 block windows:"),
        (" • Training Split:", "t in [1, 34] (143,551 transactions, ~70.4% data)"),
        (" • Validation Split:", "t in [35, 42] (34,144 transactions, ~16.8% data)"),
        (" • Inductive Test Split:", "t in [43, 49] (26,074 transactions, ~12.8% data)"),
        ("Leak-Free Normalization:", "StandardScaler parameters (mean, std) are fitted exclusively on training nodes (t <= 34). Validation and test sets are transformed strictly using training statistics."),
        ("Automated Verification:", "Unit tests in tests/test_no_leakage.py assert: (1) no future edge messages propagate to past nodes, (2) zero feature statistics leakage.")
    ]
    for head, body in sp_items:
        p = tf_sp.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 6: Objective 2 Achieved (Learnable Fourier Time Encoding)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, BG_LIGHT)
    add_header(s6, "Objective 2: Continuous Learnable Fourier Time Encoding", "PHASE 1 DELIVERABLE")

    # Top Equation Banner
    eq_card = add_card(s6, Inches(0.8), Inches(1.55), Inches(11.733), Inches(1.1), bg=CARD_BG)
    tb_eq = s6.shapes.add_textbox(Inches(1.0), Inches(1.62), Inches(11.333), Inches(0.95))
    tf_eq = tb_eq.text_frame
    tf_eq.word_wrap = True
    p_eq0 = tf_eq.paragraphs[0]
    p_eq0.text = "MATHEMATICAL FORMULATION: HARMONIC TIME PROJECTION"
    p_eq0.font.size = Pt(10)
    p_eq0.font.bold = True
    p_eq0.font.color.rgb = BLUE

    p_eq1 = tf_eq.add_paragraph()
    p_eq1.text = "Φ(Δt) = (1 / √d) • [ cos(ω_1 Δt + φ_1), ..., cos(ω_d Δt + φ_d)  ||  sin(ω_1 Δt + φ_1), ..., sin(ω_d Δt + φ_d) ]"
    p_eq1.font.size = Pt(13)
    p_eq1.font.bold = True
    p_eq1.font.color.rgb = DARK_BLUE

    p_eq2 = tf_eq.add_paragraph()
    p_eq2.text = "where ω ∈ R^64 (trainable frequencies), φ ∈ R^64 (trainable phase shifts), output dimension d_T = 128."
    p_eq2.font.size = Pt(10)
    p_eq2.font.color.rgb = TEXT_MUTED

    # Left Card: Why Learnable Fourier?
    add_card(s6, Inches(0.8), Inches(2.8), Inches(5.7), Inches(4.15))
    tb_f1 = s6.shapes.add_textbox(Inches(1.0), Inches(2.95), Inches(5.3), Inches(3.85))
    tf_f1 = tb_f1.text_frame
    tf_f1.word_wrap = True
    p = tf_f1.paragraphs[0]
    p.text = "Theoretical Innovation & Gradient Flow"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_f1 = [
        ("Overcoming Fixed Encodings:", "Standard TGAT (Xu et al., 2020) fixes harmonic frequencies at geometric progressions ω_i = 10^(-4i/d). These linguistic bases fail on bursty, power-law blockchain transactions."),
        ("Trainable Parameters (nn.Parameter):", "Frequencies ω ~ N(0, 0.01) and phase shifts φ = 0 receive end-to-end backpropagation updates:"),
        (" • Analytical Gradient:", "∂L/∂ω_k = (∂L/∂Φ_k) • (-Δt sin(ω_k Δt + φ_k))"),
        ("Verified Gradient Flow:", "Unit tests verify ||∂L/∂ω|| > 0 across training batches, proving that the harmonic spectrum adapts directly to empirical cryptocurrency transaction velocities."),
        ("Dynamic Attention Modulation:", "Temporal embeddings discount ancient edges during high-speed layering while maintaining long-term context during dormancy intervals.")
    ]
    for head, body in items_f1:
        p = tf_f1.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # Right Card: Causal Attention & Neighbor Sampling
    add_card(s6, Inches(6.8), Inches(2.8), Inches(5.733), Inches(4.15))
    tb_f2 = s6.shapes.add_textbox(Inches(7.0), Inches(2.95), Inches(5.333), Inches(3.85))
    tf_f2 = tb_f2.text_frame
    tf_f2.word_wrap = True
    p = tf_f2.paragraphs[0]
    p.text = "TGATConv Integration & Causal Sampling"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_f2 = [
        ("Query, Key, Value Formulation:", "For target node i and neighbor j with edge delta Δt = t_i - t_j:"),
        (" • Query:", "q_i = W_Q [ h_i || Φ(0) ]"),
        (" • Key:", "k_j = W_K [ h_j || Φ(Δt) ]"),
        (" • Value:", "v_j = W_V [ h_j || Φ(Δt) ]"),
        ("Causal Temporal Masking:", "Only valid historical neighbors (t_j <= t_i) are permitted during message passing:"),
        (" • Sampling Strategy:", "TemporalNeighborSampler restricts sampling up to K=20 most recent causal neighbors."),
        (" • Zero Look-Ahead:", "Completely prevents future transaction states from leaking backward into past decisions, ensuring rigorous real-world compliance validity.")
    ]
    for head, body in items_f2:
        p = tf_f2.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 7: Objective 3 Status (Multi-Typology Joint Architecture)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, BG_LIGHT)
    add_header(s7, "Objective 3: Multi-Typology TGAT Joint Architecture", "PHASE 1 IMPLEMENTED / TRAINING IN PROGRESS")

    # 3 Pattern Column Cards
    col_w = Inches(3.733)
    pats = [
        ("Typology 1: Circular Transfers", "Round-trip cycle transfers designed to create artificial transaction volume and obscure beneficial ownership.",
         "Tarjan's Strongly Connected Components (SCC)", "Validation AUC-ROC: ~0.00 (Near zero recall due to Bitcoin UTXO DAG constraint - maintained for wallet transferability)",
         AMBER_BG, AMBER_TXT, AMBER_BORDER),
        ("Typology 2: Layering Chains", "Rapid sequential multi-hop transfers designed to distance funds from the illicit deposit before account freezing.",
         "Temporal Directed BFS (length >= 3, t_(k+1) >= t_k)", "Validation AUC-ROC: ~0.58 (Early training checkpoint; steady parameter movement observed)",
         SKY_BG, SKY_TXT, SKY_BORDER),
        ("Typology 3: Smurfing / Peeling", "Fan-out structuring dispersing funds into multiple sub-threshold transactions or consolidating fragments.",
         "Degree Thresholding (d_out >= 10 or d_in >= 10)", "Validation AUC-ROC: ~0.96 (Rapid early convergence driven by topological degree features)",
         GREEN_BG, GREEN_TXT, GREEN_BORDER)
    ]

    for idx, (p_title, p_desc, p_algo, p_perf, s_bg, s_txt, s_border) in enumerate(pats):
        cx = Inches(0.8 + idx * 4.0)
        add_card(s7, cx, Inches(1.55), col_w, Inches(3.5))
        
        tb_p = s7.shapes.add_textbox(cx + Inches(0.15), Inches(1.7), col_w - Inches(0.3), Inches(3.2))
        tf_p = tb_p.text_frame
        tf_p.word_wrap = True
        
        p = tf_p.paragraphs[0]
        p.text = p_title
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = DARK_BLUE
        
        p = tf_p.add_paragraph()
        p.space_before = Pt(3)
        p.text = p_desc
        p.font.size = Pt(9.5)
        p.font.color.rgb = TEXT_MUTED
        
        p = tf_p.add_paragraph()
        p.space_before = Pt(4)
        r = p.add_run()
        r.text = "Mining Algorithm:\n"
        r.font.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = p_algo
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = TEXT_MUTED

        p = tf_p.add_paragraph()
        p.space_before = Pt(4)
        r = p.add_run()
        r.text = "Phase 1 Metric:\n"
        r.font.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = p_perf
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = s_txt

    # Bottom Banner: Multi-Task Architecture & Loss
    bot_card = add_card(s7, Inches(0.8), Inches(5.2), Inches(11.733), Inches(1.8), bg=CARD_BG)
    tb_b = s7.shapes.add_textbox(Inches(1.0), Inches(5.3), Inches(11.333), Inches(1.6))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True

    p = tf_b.paragraphs[0]
    p.text = "Unified Backbone, Parameter Efficiency & Composite Loss Formulation"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_b = [
        ("Shared 2-Layer TGAT Backbone (172 -> 128 -> 128):", "Extracts a single rich 128-dim temporal latent representation for all 3 typologies, cutting total network parameters by ~67% compared to 3 detached single-task models."),
        ("Multi-Task Weighted BCE Loss:", "L_joint = λ_circ • WBCE(y_c, p_c) + λ_layer • WBCE(y_l, p_l) + λ_smurf • WBCE(y_s, p_s), with positive class weights w_pos ∈ [10, 50] to counteract the severe 2.2% illicit imbalance."),
        ("Phase 2 Immediate Plan:", "Asymptotic training to convergence using Cosine Annealing learning rate schedules and transition to Focal Loss (γ = 2.0).")
    ]
    for head, body in items_b:
        p = tf_b.add_paragraph()
        p.space_before = Pt(2)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 8: Objective 4 Achieved (Forensic Explainability & SAR)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, BG_LIGHT)
    add_header(s8, "Objective 4: Forensic Subgraph Explainability & Automated SAR", "PHASE 1 DELIVERABLE")

    # Left: Explanation Methodology & Pipeline
    add_card(s8, Inches(0.8), Inches(1.55), Inches(6.5), Inches(5.4))
    tb_ex = s8.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(6.1), Inches(5.1))
    tf_ex = tb_ex.text_frame
    tf_ex.word_wrap = True

    p = tf_ex.paragraphs[0]
    p.text = "GNNExplainer Adaptation & Chronological Evidence"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    ex_items = [
        ("Beyond Raw Attention Weights:", "Internal attention coefficients do not reflect true post-hoc decision fidelity. We adapt GNNExplainer (Ying et al.) to identify the minimal subgraph driving each specific typology alert."),
        ("Mutual Information Optimization:", "max_M  MI(Y, G_s) = H(Y) - H(Y | G = G_s = A * σ(M))"),
        (" • Optimization:", "200 gradient ascent iterations using Adam (lr = 0.01) to learn a continuous edge mask M in [0, 1]."),
        ("Time-Ordered Subgraph Extraction:", "Selects top-k (k=10) most influential causal edges and sorts them strictly by block timestamp t. Yields a chronological reconstruction of fund dissipation."),
        ("Automated Regulatory SAR Generation:", "Directly maps the time-ordered evidence subgraph into a standard Suspicious Activity Report narrative (JSON format), detailing: target txId, predicted typology, confidence, and hop-by-hop laundering sequence."),
        ("Interactive Compliance Dashboard:", "Integrated with FastAPI backend (backend/main.py) and Streamlit frontend (app/dashboard.py) for real-time compliance officer triage.")
    ]
    for head, body in ex_items:
        p = tf_ex.add_paragraph()
        p.space_before = Pt(4)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # Right: Embedded Attribution Visual
    add_card(s8, Inches(7.5), Inches(1.55), Inches(5.033), Inches(5.4))
    if os.path.exists("fig4_attribution.png"):
        s8.shapes.add_picture("fig4_attribution.png", Inches(7.65), Inches(1.8), width=Inches(4.733))
    
    tb_c = s8.shapes.add_textbox(Inches(7.65), Inches(5.3), Inches(4.733), Inches(1.5))
    tf_c = tb_c.text_frame
    tf_c.word_wrap = True
    p = tf_c.paragraphs[0]
    p.text = "Forensic Subgraph Attribution"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE
    p2 = tf_c.add_paragraph()
    p2.text = "Visualized edge mask attributions isolate critical fund transfers. High-weight edges (red/bold) reconstruct the multi-hop laundering path with exact inter-transaction elapsed times."
    p2.font.size = Pt(9.5)
    p2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 9: System Architecture & Data Flow
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, BG_LIGHT)
    add_header(s9, "TemporalAML: End-to-End System Architecture", "SYSTEM ARCHITECTURE")

    # Embedded Full 5 Objectives Architecture Diagram
    if os.path.exists("system_architecture_full_5_objectives.jpg"):
        add_card(s9, Inches(0.8), Inches(1.55), Inches(8.3), Inches(5.4))
        s9.shapes.add_picture("system_architecture_full_5_objectives.jpg", Inches(0.9), Inches(1.65), width=Inches(8.1))
    
    # Right: Architecture Highlights Card
    add_card(s9, Inches(9.3), Inches(1.55), Inches(3.233), Inches(5.4))
    tb_ah = s9.shapes.add_textbox(Inches(9.45), Inches(1.7), Inches(2.933), Inches(5.1))
    tf_ah = tb_ah.text_frame
    tf_ah.word_wrap = True

    p = tf_ah.paragraphs[0]
    p.text = "Pipeline Modules"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    ah_items = [
        ("1. Data Ingestion (O1):", "Elliptic tables -> PyG Graph with 172-dim features and zero-leakage chronological split."),
        ("2. Harmonic Encoding (O2):", "Continuous Δt projected via learnable frequencies ω and phases φ into R^128."),
        ("3. TGAT Backbone (O3):", "2-layer TGATConv with causal neighbor attention and recency sampling (K=20)."),
        ("4. Typology Heads (O3):", "Parallel FFNs for Circular, Layering, and Smurfing classification."),
        ("5. GNNExplainer (O4):", "Mutual info edge masking -> Time-ordered subgraph -> Automated SAR."),
        ("6. Phase 2 Benchmarks (O5):", "Comparative testing vs. GCN, GAT, GraphSAGE, GNN-LSTM, Fixed TGAT.")
    ]
    for head, body in ah_items:
        p = tf_ah.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(9)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 10: Progress Towards Remaining Objectives (Phase 2 Focus)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, BG_LIGHT)
    add_header(s10, "Progress Made Towards Remaining Objectives", "PHASE 2 FOCUS")

    # 3 Progress Cards
    add_card(s10, Inches(0.8), Inches(1.6), Inches(5.7), Inches(2.55))
    tb_pr1 = s10.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.3), Inches(2.25))
    tf_pr1 = tb_pr1.text_frame
    tf_pr1.word_wrap = True
    p = tf_pr1.paragraphs[0]
    p.text = "1. Model Training & Asymptotic Convergence (O3)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_pr1 = [
        ("Completed in Phase 1:", "Architecture formulated, multi-task loss coded, baseline forward/backward passes verified."),
        ("Progress Towards Completion:", "Implemented cosine annealing learning rate scheduler with warmup; set up validation-based early stopping (patience = 15)."),
        ("Loss Enhancement:", "Integrating Focal Loss with focusing parameter γ = 2.0 to penalize hard-to-classify minority illicit nodes while down-weighting easy licit transactions.")
    ]
    for head, body in items_pr1:
        p = tf_pr1.add_paragraph()
        p.space_before = Pt(2)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    add_card(s10, Inches(6.8), Inches(1.6), Inches(5.733), Inches(2.55))
    tb_pr2 = s10.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.333), Inches(2.25))
    tf_pr2 = tb_pr2.text_frame
    tf_pr2.word_wrap = True
    p = tf_pr2.paragraphs[0]
    p.text = "2. Baseline Evaluation Infrastructure (O5)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_pr2 = [
        ("Completed in Phase 1:", "Engineered baseline harness in src/baselines.py with unified evaluation interfaces."),
        ("Baselines Ready for Evaluation:", "6 comparative models constructed: (1) Degree heuristic, (2) Static GCN, (3) Static GAT, (4) GraphSAGE, (5) GNN-LSTM, (6) Fixed-frequency TGAT."),
        ("Strict Benchmark Protocol:", "Identical chronological test partition (t in [43, 49]) and standardized random seeds applied across all models to ensure fair statistical comparison.")
    ]
    for head, body in items_pr2:
        p = tf_pr2.add_paragraph()
        p.space_before = Pt(2)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # Bottom Full Card: Binary Head & Quantitative Audits
    add_card(s10, Inches(0.8), Inches(4.35), Inches(11.733), Inches(2.65))
    tb_pr3 = s10.shapes.add_textbox(Inches(1.0), Inches(4.5), Inches(11.333), Inches(2.35))
    tf_pr3 = tb_pr3.text_frame
    tf_pr3.word_wrap = True
    p = tf_pr3.paragraphs[0]
    p.text = "3. Binary Illicit Classification Head & Explainability Auditing Framework (Phase 2 Focus)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    items_pr3 = [
        ("Dedicated Global Illicit Head:", "In addition to typology heads, introducing a 4th classification head dedicated to global binary illicit classification. Solves practical compliance triage: gives an overall illicit alert score alongside structural typology attribution."),
        ("Quantitative Subgraph Audits:", "Moving beyond visual checks to rigorous quantitative metrics: (1) Fidelity+ (drop in predicted probability when masked edges are removed), (2) Fidelity- (prediction retention when only masked edges are kept), (3) Sparsity (ratio of pruned edges)."),
        ("Regulatory Alignment Validation:", "Conducting structured compliance reviews of generated SAR narratives against FinCEN and FATF reporting guidelines to prove operational readiness.")
    ]
    for head, body in items_pr3:
        p = tf_pr3.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 11: Phase 2 Empirical Evaluation & Ablation Plan
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, BG_LIGHT)
    add_header(s11, "Phase 2 Evaluation Framework & Ablation Plan", "EXPERIMENTAL RIGOR")

    # Left: Text on Baselines & Ablations
    add_card(s11, Inches(0.8), Inches(1.55), Inches(6.8), Inches(5.4))
    tb_ev = s11.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(6.4), Inches(5.1))
    tf_ev = tb_ev.text_frame
    tf_ev.word_wrap = True

    p = tf_ev.paragraphs[0]
    p.text = "Rigorous Comparative & Ablation Framework"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE

    ev_items = [
        ("Comprehensive Metrics Suite:", "Evaluated strictly on unseen inductive test partition t in [43, 49]:"),
        (" • Macro-F1 & Micro-F1", "Balances performance across licit and illicit transactions."),
        (" • Precision, Recall & Specificity", "Quantifies false-positive alert burden vs. missed laundering."),
        (" • AUC-ROC & AUPRC", "Area Under Precision-Recall Curve is the gold standard for AML under 2.2% illicit imbalance."),
        ("Three Systematic Ablation Studies:", ""),
        (" • Ablation 1 (Temporal Encoding):", "Static GAT vs. Fixed Sinusoidal TGAT vs. Learnable Fourier TGAT (proves exact value of learnable ω)."),
        (" • Ablation 2 (Architecture):", "Shared 128-dim multi-task encoder vs. 3 disjoint isolated models (evaluates parameter efficiency and cross-typology transfer)."),
        (" • Ablation 3 (Features):", "Raw 166 features vs. expanded 172 topological features (evaluates O1 engineering contribution)."),
        ("Temporal Drift & Rolling Windows:", "Evaluating model stability across rolling test windows to measure resilience against long-term transaction network drift.")
    ]
    for head, body in ev_items:
        p = tf_ev.add_paragraph()
        p.space_before = Pt(2)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(10)
        r1.font.color.rgb = TEXT_DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10)
        r2.font.color.rgb = TEXT_MUTED

    # Right: Embedded AUPRC Plot
    add_card(s11, Inches(7.8), Inches(1.55), Inches(4.733), Inches(5.4))
    if os.path.exists("conference_paper/auprc_comparison.png"):
        s11.shapes.add_picture("conference_paper/auprc_comparison.png", Inches(7.95), Inches(1.75), width=Inches(4.433))
    
    tb_ac = s11.shapes.add_textbox(Inches(7.95), Inches(4.85), Inches(4.433), Inches(1.9))
    tf_ac = tb_ac.text_frame
    tf_ac.word_wrap = True
    p = tf_ac.paragraphs[0]
    p.text = "Precision-Recall Dynamics (AUPRC)"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE
    p2 = tf_ac.add_paragraph()
    p2.text = "Preliminary test results demonstrate TemporalAML's superior precision at high recall thresholds, suppressing false-positive compliance alert volume compared to static GCN and GAT baselines."
    p2.font.size = Pt(9.5)
    p2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 12: Phase 2 Work Plan & Milestone Timeline
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, BG_LIGHT)
    add_header(s12, "Phase 2 Work Plan & Milestone Timeline", "PROJECT ROADMAP")

    # Roadmap Gantt-style 4 stages
    stages = [
        ("STAGE 1: Convergence & Optimization", "Weeks 1 – 4",
         [("Complete Asymptotic Model Training:", "Full multi-task training with Cosine Annealing learning rate schedule."),
          ("Focal Loss Calibration:", "Tune focusing parameter γ=2.0 to optimize hard illicit minority gradient updates."),
          ("Binary Head Integration:", "Train dedicated global illicit detection head concurrently with typology heads.")]),
        ("STAGE 2: Baseline Benchmarking", "Weeks 5 – 8",
         [("Execute Baseline Suite:", "Evaluate GCN, GAT, GraphSAGE, GNN-LSTM, Fixed TGAT on test split t in [43, 49]."),
          ("Statistical Metric Tabulation:", "Record Macro-F1, Precision, Recall, AUC-ROC, and AUPRC over 5 random seeds."),
          ("Significance Testing:", "Conduct paired t-tests to establish statistical superiority of Learnable Fourier attention.")]),
        ("STAGE 3: Ablations & Auditing", "Weeks 9 – 11",
         [("Execute 3 Controlled Ablations:", "Time encoding ablation (Static vs Fixed vs Learnable), Architecture, and Features."),
          ("Temporal Drift Analysis:", "Evaluate rolling-window stability across all 49 sequential block intervals."),
          ("Quantitative Explainability Audits:", "Compute Fidelity+, Fidelity-, and Sparsity metrics for GNNExplainer subgraphs.")]),
        ("STAGE 4: Dissemination & Thesis", "Weeks 12 – 16",
         [("Research Paper Submission:", "Submit manuscript to Scopus/Web of Science indexed Springer/IEEE conference."),
          ("Compliance SAR User Study:", "Validate automated SAR reports against regulatory compliance standards."),
          ("Final Thesis Compilation & Viva:", "Finalize Master's dissertation thesis, defense presentation, and Viva.")])
    ]

    for idx, (title, duration, tasks) in enumerate(stages):
        top_y = Inches(1.55 + idx * 1.35)
        card = add_card(s12, Inches(0.8), top_y, Inches(11.733), Inches(1.23), bg=CARD_BG)
        
        # Left Stage Badge
        add_badge(s12, Inches(1.0), top_y + Inches(0.18), Inches(2.2), Inches(0.35),
                  duration.upper(), BLUE, RGBColor(255, 255, 255))
        
        # Title
        tb_st = s12.shapes.add_textbox(Inches(3.35), top_y + Inches(0.1), Inches(8.9), Inches(0.3))
        p_st = tb_st.text_frame.paragraphs[0]
        p_st.text = title
        p_st.font.size = Pt(12)
        p_st.font.bold = True
        p_st.font.color.rgb = DARK_BLUE

        # Tasks
        tb_tk = s12.shapes.add_textbox(Inches(3.35), top_y + Inches(0.42), Inches(8.9), Inches(0.75))
        tf_tk = tb_tk.text_frame
        tf_tk.word_wrap = True
        for t_idx, (th, tb) in enumerate(tasks):
            p = tf_tk.paragraphs[0] if t_idx == 0 else tf_tk.add_paragraph()
            r1 = p.add_run()
            r1.text = "• " + th + " "
            r1.font.bold = True
            r1.font.size = Pt(9.5)
            r1.font.color.rgb = TEXT_DARK
            r2 = p.add_run()
            r2.text = tb
            r2.font.size = Pt(9.5)
            r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 13: Expected Deliverables & Publications
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13, BG_LIGHT)
    add_header(s13, "Expected Deliverables & Publication Strategy", "RESEARCH OUTCOMES")

    # 3 Cards on Deliverables
    dels = [
        ("Research Paper Publication", "TARGET CONFERENCE / JOURNAL",
         [("Paper Title:", "Temporal Graph Attention Networks with Learnable Fourier Time Encoding for Multi-Pattern Anti-Money Laundering"),
          ("Target Venues:", "Springer LNCS / IEEE International Conference on Data Science / Financial Cryptography"),
          ("Draft Status:", "Full manuscript draft prepared with preliminary experimental evidence (12-15 pages)."),
          ("Submission Target:", "Scheduled for submission during Phase 2 Stage 4.")]),
        ("Deployable Software Suite", "SOFTWARE ARTIFACTS",
         [("End-to-End Pipeline:", "Complete PyTorch Geometric data ingestion and training harness (src/data_loader.py, src/train.py)."),
          ("Interactive Dashboard:", "FastAPI backend (port 8000) and dark-mode compliance triage UI with real-time subgraph rendering."),
          ("Automated SAR Engine:", "JSON/Markdown narrative generator directly translating flagged subgraphs into regulatory filings."),
          ("Open Science Artifacts:", "Dockerized reproducible environment and public GitHub repository.")]),
        ("Academic Thesis & Defense", "MASTER'S DISSERTATION",
         [("Comprehensive Thesis:", "Complete 5-chapter dissertation report adhering to CHRIST University SoET LaTeX format."),
          ("Validated Baselines:", "Full benchmarking table and ablation results across all 49 Elliptic block windows."),
          ("Regulatory Review:", "Formal compliance evaluation of explainable evidence graphs."),
          ("Final Viva Defense:", "Defense presentation and live system demonstration before external panel.")])
    ]

    for idx, (title, category, items) in enumerate(dels):
        cx = Inches(0.8 + idx * 4.0)
        add_card(s13, cx, Inches(1.55), Inches(3.733), Inches(5.4))
        
        tb = s13.shapes.add_textbox(cx + Inches(0.15), Inches(1.7), Inches(3.433), Inches(5.1))
        tf = tb.text_frame
        tf.word_wrap = True
        
        p = tf.paragraphs[0]
        p.text = category
        p.font.size = Pt(9.5)
        p.font.bold = True
        p.font.color.rgb = BLUE

        p = tf.add_paragraph()
        p.text = title
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = DARK_BLUE

        for head, body in items:
            p = tf.add_paragraph()
            p.space_before = Pt(4)
            r1 = p.add_run()
            r1.text = head + "\n"
            r1.font.bold = True
            r1.font.size = Pt(10)
            r1.font.color.rgb = TEXT_DARK
            r2 = p.add_run()
            r2.text = body
            r2.font.size = Pt(9.5)
            r2.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 14: Conclusion & Viva Readiness (Dark Theme)
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14, NAVY)

    # Top accent bar
    bar = s14.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Category & Title
    tb_c_cat = s14.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.7), Inches(0.3))
    p = tb_c_cat.text_frame.paragraphs[0]
    p.text = "DISSERTATION PHASE II — REVIEW 0"
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = BLUE

    tb_c_title = s14.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(11.7), Inches(0.6))
    p = tb_c_title.text_frame.paragraphs[0]
    p.text = "Summary, Readiness for Phase 2 & Open Discussion"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    # Left Summary Card
    add_card(s14, Inches(0.8), Inches(1.6), Inches(6.0), Inches(5.2), bg=MID_NAVY, border=RGBColor(30, 58, 95))
    tb_sm = s14.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(5.6), Inches(4.8))
    tf_sm = tb_sm.text_frame
    tf_sm.word_wrap = True

    p = tf_sm.paragraphs[0]
    p.text = "Key Takeaways from Review 0"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = RGBColor(56, 189, 248)

    sm_items = [
        ("Solid Phase 1 Foundation:", "Objectives 1 and 2 are fully completed; Objective 4 is implemented; Objective 3 has full architecture and early training completed."),
        ("Zero-Leakage Assurance:", "Temporal chronological split and training-only feature normalization eliminate data snooping across all 49 windows."),
        ("Novel Mathematical Core:", "Trainable Fourier frequencies (ω) successfully backpropagate gradients, dynamically tuning attention to heavy-tailed crypto velocities."),
        ("Explainable by Design:", "GNNExplainer produces chronologically ordered causal evidence subgraphs directly coupled to automated SAR generation."),
        ("Phase 2 Execution Plan:", "Comprehensive baseline benchmarking (6 models), 3 ablation studies, temporal drift analysis, and publication submission are fully scoped with a 16-week execution roadmap.")
    ]
    for head, body in sm_items:
        p = tf_sm.add_paragraph()
        p.space_before = Pt(4)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(11)
        r1.font.color.rgb = RGBColor(255, 255, 255)
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = RGBColor(203, 213, 225)

    # Right Card: Key Literature References & Q&A
    add_card(s14, Inches(7.1), Inches(1.6), Inches(5.433), Inches(5.2), bg=MID_NAVY, border=RGBColor(30, 58, 95))
    tb_rf = s14.shapes.add_textbox(Inches(7.3), Inches(1.8), Inches(5.033), Inches(4.8))
    tf_rf = tb_rf.text_frame
    tf_rf.word_wrap = True

    p = tf_rf.paragraphs[0]
    p.text = "Key References & Citations"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = RGBColor(56, 189, 248)

    refs = [
        ("Weber et al. (2019):", "Anti-money laundering in bitcoin: Experimenting with graph convolutional networks for financial forensics. KDD Workshop."),
        ("Xu et al. (2020):", "Inductive representation learning on temporal graphs (TGAT). ICLR 2020."),
        ("Ying et al. (2019):", "GNNExplainer: Generating explanations for graph neural networks. NeurIPS 2019."),
        ("Pareja et al. (2020):", "EvolveGCN: Evolving graph convolutional networks for dynamic graphs. AAAI 2020."),
        ("Veličković et al. (2018):", "Graph Attention Networks (GAT). ICLR 2018.")
    ]
    for head, body in refs:
        p = tf_rf.add_paragraph()
        p.space_before = Pt(3)
        r1 = p.add_run()
        r1.text = head + " "
        r1.font.bold = True
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = RGBColor(255, 255, 255)
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = RGBColor(148, 163, 184)

    p_qa = tf_rf.add_paragraph()
    p_qa.space_before = Pt(14)
    p_qa.alignment = PP_ALIGN.CENTER
    r_qa = p_qa.add_run()
    r_qa.text = "THANK YOU!\nQUESTIONS & COMMENTS ARE WELCOME"
    r_qa.font.size = Pt(14)
    r_qa.font.bold = True
    r_qa.font.color.rgb = BLUE

    output_path = "TemporalAML_Review_0_Phase_II.pptx"
    prs.save(output_path)
    print(f"Presentation successfully created at: {output_path}")

if __name__ == "__main__":
    create_presentation()
