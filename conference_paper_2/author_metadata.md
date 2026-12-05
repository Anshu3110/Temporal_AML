# Author Metadata & Conference Registration Details (Springer Format)

## Paper Information
- **Title:** Explainable Temporal Subgraph Learning for Multi-Pattern Cryptocurrency Laundering Detection
- **Running Head Title:** Explainable Temporal Subgraph Learning for AML
- **Keywords:** Cryptocurrency Forensics, Anti-Money Laundering (AML), Temporal Graph Neural Networks, Continuous-Time Encodings, Explainable AI (XAI)
- **Document Template:** Springer Proceedings (`svproc.cls`, Springer LNEE / LNCS / CCIS)

---

## Author Profiles

### Author 1 (Primary / Corresponding Author)
- **Name:** Anshu Kumari
- **Affiliation:** Department of AI & Data Science Engineering, School of Engineering and Technology, CHRIST University, Bangalore -- 560074, Karnataka, India
- **Email:** anshu.kumari@mtech.christuniversity.in

### Author 2 (Co-Author / Supervisor)
- **Name:** Dr. Janani V S
- **Affiliation:** Department of AI & Data Science Engineering, School of Engineering and Technology, CHRIST University, Bangalore -- 560074, Karnataka, India
- **Email:** Janani.vs@christuniversity.in

### Author 3 (Co-Author / Research Guide)
- **Name:** Dr. Aruna S K
- **Affiliation:** Department of AI & Data Science Engineering, School of Engineering and Technology, CHRIST University, Bangalore -- 560074, Karnataka, India
- **Email:** sksaruna@yahoo.co.in

---

## Abstract Summary
Graph Neural Networks (GNNs) are widely used for detecting illicit cryptocurrency transactions. This paper empirically investigates continuous-time graph attention (TGAT), multi-pattern typology supervision (peeling chains, smurfing structuring, and circular loops), and post-hoc subgraph explainability (GNNExplainer) on the Elliptic Bitcoin dataset (203,769 transactions, 234,355 directed edges) under strict chronological separation ($t \in [41, 49]$). It demonstrates that all payment edges connect co-occurring transactions within identical discrete intervals ($\Delta t = 0$), explaining why static inductive GraphSAGE (AUPRC 0.2800) decisively outperforms temporal attention (AUPRC 0.0376). Additionally, it analyzes why Bitcoin DAG ledger mechanics preclude raw transaction-level cyclic transfer mining, addresses feature circularity in smurfing heads, and presents an explainable SAR narrative generation pipeline for regulatory compliance.
