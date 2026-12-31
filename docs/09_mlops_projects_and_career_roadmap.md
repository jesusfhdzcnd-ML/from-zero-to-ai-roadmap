[← Module 08: Bridge to Deep Learning & Modern AI](08_bridge_to_deep_learning_and_modern_ai.md) | [README](../README.md) | [Next: Case Study — Cellpose Single-Cell Modeling →](10_case_study_cellpose_cell_modeling.md) | [Español](es/09_mlops_projects_and_career_roadmap.md)

# Module 09: Production ML, Portfolio Capstones & Career Roadmap

A great Jupyter notebook proves you can learn. A **clean, reproducible, well-evaluated, deployed project** proves someone should trust you with real data and real users.

---

## 1. From Notebook to Production (Practical MLOps Basics)

You do not need Kubernetes to think like a production ML engineer. Start with these **7 foundational habits**:

1. **Reproducibility:** Set fixed random seeds, pin package versions (`requirements.txt` / `uv.lock`), and store data preprocessing inside a serialized `Pipeline` artifact.
2. **Modular Code:** Move core functions out of notebooks into `src/` Python modules with unit tests (use `pytest` to test schema checks, edge cases, and non-empty predictions).
3. **Experiment Tracking:** Log dataset version, hyperparameters, CV scores, and artifacts for every run (even a clean CSV/JSON log first, then **MLflow** or **Weights & Biases**).
4. **CI Verification:** Add a tiny GitHub Actions workflow (like [`.github/workflows/verify.yml`](../.github/workflows/verify.yml)) so every push automatically runs checks.
5. **Model Serving:** Wrap your saved model (`joblib` or `torch.save`) inside a lightweight **FastAPI** endpoint with **Pydantic** input validation — return both predictions and calibrated probabilities.
6. **Containerization (Docker basics):** Package your app + exact dependencies so it runs identically on any machine.
7. **Post-Deployment Monitoring:** Track **three** things in production:
   - *System health:* latency, errors, timeouts.
   - *Data drift:* input feature distributions shifting vs. training data (e.g., PSI / KS test).
   - *Concept drift / performance:* real delayed ground-truth metrics degrading over time!

---

## 2. Six End-to-End Capstone Project Blueprints

**Quality over quantity.** Two or three deeply finished, original projects crush ten cloned Titanic/Iris notebooks every single time.

### Capstone 1 — Exploratory Data Analysis & Causal Business Audit
- **Focus:** Modules 01, 03, 04.
- **Idea:** Analyze a messy public dataset (e.g., civic 311 requests, bike-share trips, hospital wait times, e-commerce transactions).
- **Must include:** SQL or DuckDB extraction, 6-point data quality audit, missingness analysis, subgroup segmentation (check for Simpson's paradox!), bootstrap confidence intervals, and 5 actionable recommendations.
- **Standout factor:** Explicitly state what *cannot* be concluded causally from observational data.

### Capstone 2 — Leak-Free Tabular ML System (Churn / Credit Risk / Pricing)
- **Focus:** Modules 05, 06.
- **Idea:** Predict customer churn, loan default, or demand on a real imbalanced dataset (e.g., Telco Churn, Home Credit subset, or Kaggle tabular competition).
- **Must include:** Dummy & Logistic baselines, `ColumnTransformer` + `Pipeline`, `HistGradientBoosting` / LightGBM comparison, **PR-AUC**, probability calibration plot, cost-matrix threshold optimization, and manual error analysis on worst 20 errors.
- **Standout factor:** Serve the trained pipeline behind a clean FastAPI `/predict` endpoint with a small Streamlit UI showing **expected business savings vs. threshold**.

### Capstone 3 — Time-Series Forecasting with Walk-Forward Backtesting
- **Focus:** Modules 03, 05, 06.
- **Idea:** Forecast daily store sales, energy demand, or transit ridership.
- **Must include:** Strict **temporal splits** (`TimeSeriesSplit`), seasonal naive baseline (*"same day last week"*), lag & rolling features shifted by ≥1 step (zero future leakage!), comparison of GBDT vs. statistical baseline, and MAPE/MAE/WAPE across horizons.
- **Standout factor:** Explicitly quantify error across different horizons (1-day vs. 7-day vs. 30-day ahead) and holidays.

### Capstone 4 — Unsupervised Segmentation & Anomaly Detection Engine
- **Focus:** Modules 03, 07.
- **Idea:** Segment customers (RFM + behavioral features) or detect anomalous sensor readings / transactions.
- **Must include:** Proper scaling, PCA scree plot, K-Means vs. DBSCAN/GMM comparison with silhouette & stability across seeds, Isolation Forest anomaly ranking, and human-readable cluster profiles.
- **Standout factor:** Create a tiny labeled audit set of anomalies to estimate Precision@K quantitatively.

### Capstone 5 — Classical NLP vs. Transformer Embeddings Benchmark
- **Focus:** Modules 05, 06, 08.
- **Idea:** Classify product reviews, GitHub issues, or support tickets (multiclass or multilabel).
- **Must include:** Fast **TF-IDF + Logistic Regression** baseline first, compared head-to-head against **pretrained sentence embeddings + classifier** on accuracy, macro-F1, latency, and cost.
- **Standout factor:** Show concrete error slices where TF-IDF fails (synonyms/negation) and where it ties the Transformer at 100× lower latency!

### Capstone 6 — Evaluated RAG / AI Assistant with Quantitative Harness
- **Focus:** Modules 02, 04, 06, 08.
- **Idea:** Build a question-answering assistant over a focused domain corpus (technical docs, academic papers, or personal notes).
- **Must include:** Chunking & cosine-similarity retrieval, a golden eval set of 50+ Q&A pairs, separate **retrieval metrics (`Recall@k`)** and **answer faithfulness/correctness metrics**, and a **paired comparison** of at least two iterations (e.g., naive chunking vs. hybrid BM25 + dense retrieval).
- **Standout factor:** Publish the eval table showing **exact failures before and after** each change — zero hand-wavy demos!

> **Optional Scientific / Bioimaging Capstone Track:** Interested in applying these exact skills to microscopy data? Check out the applied walkthrough **[Case Study: Modeling Single Cells from Cellpose Outputs](10_case_study_cellpose_cell_modeling.md)** and its offline runnable lab [`src/lab07_cellpose_single_cell_modeling.py`](../src/lab07_cellpose_single_cell_modeling.py).

---

## 3. Making Your GitHub Portfolio Stand Out

Every portfolio repo should answer four questions within **30 seconds of opening `README.md`**:

1. **What real problem does this solve?** (One crisp sentence + business/user impact.)
2. **What is the headline result vs. baseline?** (e.g., *"PR-AUC improved from 0.41 → 0.68 vs. Logistic baseline; estimated savings of $142k/year on held-out test set."*)
3. **What visuals prove it works?** (1–2 crisp PNG plots directly in the README.)
4. **How do I reproduce it?** (3-line setup + one command.)

---

## 4. Choosing Your Specialization & Interview Prep

Once you complete Phases 1–4, pick **one primary track** to go deep:

| Role | Core Superpower | Interview Focus |
| :--- | :--- | :--- |
| **Data Analyst / Analytics Engineer** | SQL, dbt, EDA, BI storytelling, A/B testing | Window functions, metric definitions, business cases, experimentation |
| **Data Scientist (Applied / Product)** | Stats, causality, A/B tests, classical ML | Probability, hypothesis testing, causal inference, product metrics |
| **ML Engineer** | Tabular/NLP/Vision pipelines, MLOps, serving | Python coding, ML fundamentals, leakage/metrics, **ML system design** |
| **AI / LLM Engineer** | Retrieval, evals, agents, fine-tuning, latency/cost | Python/APIs, embeddings/RAG, rigorous eval design, reliability & guardrails |
| **ML Research / Deep Learning** | Math rigor, PyTorch, paper reproduction | Linear algebra, calculus, probability, implementing architectures from scratch |

### Core Interview Readiness Checklist

- **SQL:** Window functions, self-joins, anti-joins, cohorts, retention tables.
- **Python:** Clean data manipulation, dictionaries/sets, Pandas/NumPy debugging, time/space complexity basics.
- **Stats & ML Theory:** Bias–variance, regularization, p-values, peeking, Simpson's paradox, Precision/Recall/PR-AUC, calibration, boosting vs. bagging, data leakage.
- **System Design:** Frame the business objective → define online & offline metrics → data/features → baseline → serving latency → monitoring & drift.

---

## Final Word

Entering AI the *right* way takes longer than watching a 20-minute hype video — and that is exactly why it works. When frameworks change next year, the people who memorized buttons will start over. The people who truly understand **data, geometry, uncertainty, generalization, and rigorous evaluation** will adapt effortlessly and build things that actually matter.

Go build something real, measure it honestly, and share it with the world.

---

## Mastery Checklist

- [ ] I know the 7 core habits that turn notebook experiments into reproducible production systems.
- [ ] I picked 2–3 Capstone blueprints above (ideally combining Data Analysis, Classical ML, and Modern AI).
- [ ] Every portfolio repository I share states problem, baseline comparison, visuals, and reproduction steps clearly.
- [ ] I know which specialization track fits my interests and strengths best.

---

[← Module 08: Bridge to Deep Learning & Modern AI](08_bridge_to_deep_learning_and_modern_ai.md) | [README](../README.md) | [Next: Case Study — Cellpose Single-Cell Modeling →](10_case_study_cellpose_cell_modeling.md) | [Español](es/09_mlops_projects_and_career_roadmap.md)
