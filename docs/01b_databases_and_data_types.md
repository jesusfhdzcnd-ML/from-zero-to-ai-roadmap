[← Module 01: Python, SQL & Dev](01_python_and_developer_foundations.md) | [README](../README.md) | [Next: Module 02 — Math for Data & ML →](02_math_for_data_and_ml.md) | [Español](es/01b_databases_and_data_types.md)

# Module 01B: Databases, Storage Architectures & Rigorous Taxonomy of Data Types

> **Why this module exists:** Most beginner guides hand you `pd.read_csv("titanic.csv")` and pretend data magically lives in clean rectangular spreadsheets. In real AI and ML systems, **data lives in databases with strict consistency semantics, arrives in diverse mathematical types, and breaks silently whenever you confuse storage types, measurement scales, or modalities**. This module gives you the rigorous engineering foundation for both.

---

# Part I — Databases & Storage Engineering for Analytics and ML

## 1. OLTP vs. OLAP & Storage Layouts

The single most important architectural split in data systems is **transactional (OLTP)** vs. **analytical (OLAP)**:

| Dimension | OLTP (Transactional) | OLAP (Analytical / Warehouse) |
| :--- | :--- | :--- |
| **Primary workload** | Millions of tiny reads/writes per second (checkout, logins, transfers) | Complex aggregations scanning millions–billions of rows |
| **Physical layout** | **Row-oriented** (all columns of one row stored contiguously) | **Columnar** (all values of one column stored contiguously) |
| **Why layout matters** | Fetching/updating 1 user touches 1 disk page | `SELECT AVG(price)` reads *only* the `price` column + compresses heavily (RLE, dictionary, delta) |
| **Consistency focus** | Strict **ACID** transactions & row-level locking | Append/batch immutable partitions, vectorized execution |
| **Canonical engines** | PostgreSQL, MySQL, SQL Server | DuckDB, BigQuery, Snowflake, ClickHouse, Redshift |

```mermaid
flowchart LR
    A["OLTP App DB<br/>(PostgreSQL)<br/>Row-oriented, ACID"] -->|"CDC / ETL"| B["Lakehouse / Warehouse<br/>(Parquet + Iceberg / DuckDB / BigQuery)<br/>Columnar, Partitioned"]
    B -->|"Point-in-Time SQL<br/>(ASOF Joins)"| C["Training Feature Table<br/>(Zero Future Leakage)"]
    C --> D["Offline ML Training<br/>(scikit-learn / PyTorch)"]
    A -->|"Streaming updates"| E["Online Feature Store<br/>(Redis Key-Value, <5ms)"]
    D --> F["Model Serving API"]
    E --> F
```

**Never run heavy ML training queries directly against your company's live OLTP production database.** A single unindexed full-table `GROUP BY` can lock transactional tables and take down the app.

---

## 2. Relational Theory, ACID & Schema Design

### 2.1 Integrity Constraints & ACID Guarantees

A relational database enforces **data contracts at write time** — far safer than hoping downstream Python scripts catch corrupt rows:

- **Primary Key (`PK`):** Uniquely identifies every row (`NOT NULL` + `UNIQUE`).
- **Foreign Key (`FK`):** Enforces referential integrity (no orphan `orders.user_id` pointing to a deleted user).
- **Domain Constraints:** `NOT NULL`, `UNIQUE`, `CHECK (amount_cents >= 0)`.

**ACID** defines what a transaction guarantees:
1. **Atomicity:** All statements succeed together or *all* roll back (no half-completed bank transfers).
2. **Consistency:** Every committed state satisfies all schema invariants and constraints.
3. **Isolation:** Concurrent transactions behave according to an explicit isolation level (e.g., `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`) without silently corrupting each other.
4. **Durability:** Once committed, data survives power loss via write-ahead logging (WAL).

### 2.2 Normalization (3NF) vs. Dimensional Modeling (Star Schema)

- **Normalization (OLTP — eliminate redundancy & update anomalies):**
  - **1NF:** Atomic cell values (no comma-separated lists inside one column) and a unique primary key.
  - **2NF:** 1NF + every non-key attribute depends on the *entire* composite primary key (no partial dependencies).
  - **3NF:** 2NF + no transitive dependencies (e.g., `orders` references `product_id`; `product_price_list` lives in `products`, not duplicated across every order).
- **Dimensional Modeling / Star Schema (OLAP — optimize analytical reads):**
  - Central **Fact table** (`fact_orders`: immutable events, foreign keys, additive numeric measures like `amount_cents`, `qty`).
  - Surrounding **Dimension tables** (`dim_users`, `dim_products`, `dim_date`: descriptive attributes for slicing & grouping).
  - Keep track of changing dimensions with **Slowly Changing Dimensions Type 2 (SCD2)**: store `valid_from`, `valid_to`, and `is_current` so historical ML queries reconstruct what a user's plan tier *actually was* in March 2025!

### 2.3 Three-Valued Logic (`TRUE`, `FALSE`, `UNKNOWN`) — Silent SQL Bugs

SQL does **not** use Boolean two-valued logic! `NULL` means *"missing or unknown"*, so any comparison with `NULL` returns **`UNKNOWN`**:

| Expression | Evaluates To | Trap / Safe Fix |
| :--- | :--- | :--- |
| `NULL = NULL` | `UNKNOWN` (falsy in `WHERE`) | Always use `IS NULL` / `IS NOT NULL` |
| `5 NOT IN (1, 2, NULL)` | `UNKNOWN` → **returns 0 rows!** | Always prefer **`NOT EXISTS (...)`** over `NOT IN (subquery)` |
| `COUNT(*)` vs `COUNT(col)` | All rows vs. non-`NULL` rows | Never assume `COUNT(col)` equals row count |
| `AVG(col)` | Ignores `NULL`s silently | Check whether `NULL` actually means `0` (`COALESCE(col, 0)`) or missing! |

### 2.4 The Fan-Out Join Trap (Multiply-Before-Sum Bug)

Suppose `user_id = 1` has **3 orders** (`$100` each = **`$300` true revenue**) and **4 support tickets**. If you run:

```sql
-- WRONG: 1:N JOIN 1:M creates a 3 x 4 = 12-row Cartesian product per user!
SELECT SUM(o.amount_usd)
FROM users u
LEFT JOIN orders o ON u.user_id = o.user_id
LEFT JOIN support_tickets t ON u.user_id = t.user_id;
-- Reports $1,200 instead of $300! (4x inflation!)
```

**Ironclad rule:** Always **aggregate each child table to the target grain (`user_id`) inside its own CTE first**, then join 1:1 onto `users`. *(You will prove this in [`src/lab08_databases_data_types_and_pit_joins.py`](../src/lab08_databases_data_types_and_pit_joins.py).)*

### 2.5 Indexing, Partitioning & Reading Query Plans

- **B-Tree Index (default):** Sorted balanced tree; $O(\log n)$ lookups for `=`, `<`, `>`, `BETWEEN`, `ORDER BY`.
  - **Leftmost-prefix rule:** A composite index on `(user_id, created_at)` accelerates queries filtering on `user_id` or `(user_id, created_at)`, **not** `created_at` alone!
- **Hash Index:** Equality only (`=`), slightly smaller on high-cardinality keys.
- **GIN / GiST Indexes (PostgreSQL):** Inverted/spatial indexes for JSONB documents, full-text search, arrays, and PostGIS geometry.
- **Partitioning (OLAP):** Physically splits tables by `event_date` (or `region`) so queries with `WHERE event_date >= '2026-06-01'` **prune** irrelevant files completely.
- **Always inspect `EXPLAIN ANALYZE`:** Watch for unexpected `Seq Scan` on billion-row tables, massive row-estimate mismatches, or spilling `Sort`/`Hash` to disk.

---

## 3. Database Paradigms Beyond SQL (NoSQL & Specialized Engines)

No single database wins every workload. Choose by **access pattern and data structure**:

| Paradigm | Representative Engines | Native Data Model | Sweet Spot in Data / ML | Key Tradeoff |
| :--- | :--- | :--- | :--- | :--- |
| **Relational (OLTP)** | PostgreSQL, MySQL | Normalized tables + ACID | Core app state, labels, metadata | Vertical write scaling limits |
| **Columnar OLAP** | DuckDB, BigQuery, Snowflake, ClickHouse | Columnar compressed tables | Feature engineering, BI, cohort SQL | Slow single-row updates |
| **Document** | MongoDB, Firestore | Nested JSON/BSON documents | CMS catalogs, semi-structured event payloads | Harder cross-document joins & integrity |
| **Key-Value** | Redis, DynamoDB | Hash map (`key -> blob`) | **Online ML feature serving (`<5 ms`)**, caching | No ad-hoc analytical queries |
| **Wide-Column** | Cassandra, Bigtable | Partition key + sorted clustering columns | Massive write throughput (IoT, telemetry) | Schema must match fixed query patterns |
| **Time-Series** | TimescaleDB, InfluxDB | Hypertables indexed by time + tags | Sensor streams, server metrics, ticks | Optimized for append/window scans |
| **Graph** | Neo4j, Amazon Neptune | Nodes + typed directed edges | Fraud rings, knowledge graphs, PPI/cell graphs | Multi-hop traversals only; poor for flat tables |
| **Vector Database** | pgvector, Qdrant, Milvus, FAISS | Dense vectors $\mathbb{R}^d$ + ANN index (HNSW/IVF) | Semantic search, **RAG**, similarity retrieval | Approximate recall vs. latency/RAM tradeoff |

---

## 4. Analytical File Formats & Point-in-Time (`ASOF`) ML Joins

### 4.1 File Formats You Must Know

| Format | Schema / Typed? | Layout | Compression & Pruning | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **CSV** | **No** (everything is text!) | Row | Poor; fragile quoting, slow parsing | Tiny quick exports only |
| **JSON / JSONL** | Weak | Row | Poor; verbose repeated keys | APIs, nested LLM eval logs |
| **Apache Parquet** | **Yes** (strict Arrow schema) | **Columnar** | Excellent (Snappy/Zstd + min/max stats) | **Default format for tabular ML & Data Analysis!** |
| **Delta Lake / Iceberg** | **Yes** + ACID | Columnar + transaction log | Excellent + **time-travel snapshots** | Reproducible training datasets at scale |
| **HDF5 / Zarr** | **Yes** (N-D typed arrays) | Chunked N-D | Excellent; parallel cloud reads (Zarr) | Microscopy stacks (Cellpose/OME-Zarr), tensors, climate |

### 4.2 Point-in-Time (`ASOF`) Joins — Eliminating Temporal Leakage at the SQL Layer

When building a supervised ML table where each row asks *"At timestamp $t_{\text{as\_of}}$, will user $u$ churn in the next 30 days?"*, **every feature must use ONLY facts known strictly before $t_{\text{as\_of}}$**:

```sql
-- Strict Point-in-Time feature query: zero future leakage!
SELECT
    c.user_id,
    c.as_of_day,
    c.churned,
    COALESCE(SUM(t.amount_usd), 0.0) AS prior_spend_30d,
    COUNT(t.tx_id)                   AS prior_tx_count_30d
FROM checkpoints c
LEFT JOIN transactions t
    ON  t.user_id = c.user_id
    AND t.tx_day  <  c.as_of_day          -- STRICTLY in the past!
    AND t.tx_day  >= c.as_of_day - 30     -- Fixed lookback window
GROUP BY c.user_id, c.as_of_day, c.churned;
```

In DuckDB or Pandas (`pd.merge_asof(..., direction="backward", allow_exact_matches=False)`), `ASOF JOIN` performs this lookup in $O(n \log m)$ for slowly changing values (e.g., fetching the customer's exact plan tier or stock bid price right before each event).

---

# Part II — Rigorous Taxonomy of Data Types in ML & AI

Beginners often conflate **"int vs. float"** with **"how a variable behaves mathematically"**. Every dataset you ever touch should be analyzed through **three orthogonal lenses**:

1. **Statistical measurement scale & mathematical domain** (what math is *valid*?).
2. **Data modality** (what structure & model family fits?).
3. **Computational storage dtype** (how bytes sit in RAM/disk without silent corruption?).

---

## 5. Lens 1 — Statistical Measurement Scales & Special Mathematical Domains

| Type / Domain | Mathematical Space | Valid Operations | Dangerous Mistakes | Proper ML Encoding / Transform |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal** | Finite unordered set $\mathcal{C}$ (country, blood type, drug) | `=`, `≠`, mode, $\chi^2$ | Treating arbitrary IDs as ordered integers (`red=1 < blue=2`) | One-Hot (low card.), Frequency / **Out-of-Fold Target Encoding** (high card.), Embeddings |
| **Ordinal** | Ordered set $c_1 \prec c_2 \prec \dots \prec c_K$ (tumor stage I–IV, rating 1–5) | `=`, `<`, median, Spearman $\rho$ | Assuming equal spacing (`stage II − I == stage IV − III`) | Ordinal encoding (trees/monotonic), One-Hot (linear models) |
| **Interval** | Affine line (meaningful differences, arbitrary zero: °C, dates) | `+`, `-`, mean, std | Ratios (`20°C` is **not** twice as hot as `10°C`) | Standardize `(x - μ) / σ`, differences |
| **Ratio** | $\mathbb{R}_{\ge 0}$ with true zero (Kelvin, price, duration, cell area $\mu\text{m}^2$) | `+`, `-`, `×`, `÷`, geometric mean | Ignoring heavy right skew | `np.log1p(x)` / Yeo-Johnson + scaling |
| **Count (Discrete)** | $\mathbb{Z}_{\ge 0} = \{0,1,2,\dots\}$ (orders, RNA-seq reads, clicks) | Sums, rates (per exposure!), Poisson/NB variance | Applying homoscedastic OLS when variance grows with mean | Poisson/Negative Binomial GLM, `log1p`, exposure offsets |
| **Compositional (Simplex)** | $\Delta^{D-1} = \{x \in \mathbb{R}_{>0}^D : \sum_j x_j = 1\}$ (percentages, microbiome, cell fractions) | Ratios $x_i / x_j$, **log-ratios (CLR/ILR)** | Raw Pearson correlation (closure induces **spurious negative correlation!**) | **Centered Log-Ratio (CLR)** after handling zeros (pseudocount) |
| **Cyclical / Circular** | Circle $S^1 = [0, 2\pi)$ (hour `0–23`, day-of-year, angle $\theta$) | Modular distance, trigonometric moments | Treating `hour=23` and `hour=0` as maximally far apart! | $(\sin(2\pi x / T), \; \cos(2\pi x / T))$ |
| **Censored / Survival** | $(T_i, \delta_i)$, $\delta_i \in \{0, 1\}$ (time-to-churn, time-to-failure) | Kaplan-Meier, Log-rank test, Cox PH | Dropping censored rows ($\delta_i = 0$) → severe bias! | Survival models (Cox, Weibull AFT, Random Survival Forest) |

### Highlight: Centered Log-Ratio (CLR) for Compositional Data

When columns are constrained to sum to `100%` (e.g., cell-type proportions in a tissue biopsy, portfolio weights, website traffic share by channel), **if one component rises, the others *must* fall** — even if the underlying counts were completely independent!

**Aitchison's CLR transform** maps points from the constrained simplex $\Delta^{D-1}$ into unconstrained Euclidean space:

$$\operatorname{clr}(x)_j = \ln\!\left(\frac{x_j}{g(x)}\right), \qquad g(x) = \left(\prod_{k=1}^D x_k\right)^{1/D}$$

*(Note: verify zero-handling carefully — add a principled small pseudocount or use multiplicative replacement before taking logs. Also note a subtle rigor point: **CLR preserves exact Aitchison distances** for PCA/clustering/linear models, but because $\sum_j \operatorname{clr}(x)_j = 0$, Pearson correlation between two CLR coordinates is **still** algebraically coupled — for $D=3$ symmetric independent components, $\rho(\operatorname{clr}_1, \operatorname{clr}_2) = -0.5$! Use **log-ratio variance / proportionality** rather than Pearson $r$ to test co-occurrence on compositional data.)*

---

## 6. Lens 2 — Data Modalities (Structure → Representation → Model)

| Modality | Native Representation | Key Structural Pitfalls | Default Model Family |
| :--- | :--- | :--- | :--- |
| **Tabular (Structured)** | Design matrix $X \in \mathbb{R}^{n \times d}$ (heterogeneous columns) | Leakage, missingness mechanisms (MNAR), mixed scales, calibration | **GBDTs** (LightGBM, XGBoost, HistGBDT), Linear baselines |
| **Semi-Structured** | Nested trees / key-value JSON, XML, event logs | Schema drift, sparse rare keys, deeply nested lists | Flatten with SQL/JSON path / DuckDB → Tabular ML |
| **Time Series & Panel** | Ordered sequences $\{(t, x_t)\}$ per entity | Non-stationarity, autocorrelation, seasonality, **future leakage** | Seasonal naive → GBDT w/ lags & `TimeSeriesSplit`, State-space / TFT |
| **Text / NLP** | Variable-length token sequences | Ambiguity, domain jargon, data contamination in eval sets | **TF-IDF + Logistic** baseline → Pretrained Transformers / Embeddings |
| **Images & N-D Scientific Arrays** | Tensors `(C, H, W)` or `(Z, C, Y, X)` | Batch/exposure drift, anisotropic 3D voxels, slide leakage | CNNs/ViTs, Cellpose + `regionprops` + GBDT (see [Case Study](10_case_study_cellpose_cell_modeling.md)) |
| **Audio & 1D Signals** | Waveforms $x[t]$ sampled at rate $f_s$ | Aliasing (Nyquist $f_{\max} < f_s / 2$), background noise, mic shift | Log-Mel spectrograms + CNN / Conformer / Whisper embeddings |
| **Graphs & Networks** | $G = (V, E, X_V, X_E)$ (adjacency + node/edge features) | Non-i.i.d. node leakage (use edge/community splits!), oversmoothing | Graph features + GBDT → GNNs (GCN, GAT, GraphSAGE) |
| **Geospatial** | Coordinates `(lat, lon)` + geometries + **CRS** | Wrong projection (degrees ≠ meters!), **spatial autocorrelation leakage** | Haversine/projected distances, **Spatial Block CV**, GBDT / Kriging |

---

## 7. Lens 3 — Computational & Storage Dtypes (Precision & Silent Overflow Traps)

Even when your statistical model is flawless, choosing the wrong storage dtype corrupts numbers silently:

1. **Money & Financial Ledgers:** **Never store currency as binary `FLOAT`/`DOUBLE`!** (`0.1 + 0.2 == 0.30000000000000004` in IEEE-754). Use **`DECIMAL(18, 4)`** or **integer minor units (`amount_cents BIGINT`)**.
2. **Floating-Point Precision (ML/DL):**
   - `float64` (~15–17 decimal digits): numerical linear algebra, scientific computing, finite-difference checks.
   - `float32` (~7 digits, half RAM): standard PyTorch training default.
   - `bfloat16` (wide dynamic range, low mantissa) vs. `fp16` (narrow range, needs loss scaling): modern GPU/LLM training & inference.
3. **Integer Overflow & Unsigned Wraparound:**
   - `uint8` only holds `0..255`; `uint16` holds `0..65,535`. Subtracting `uint8(10) - uint8(20)` wraps silently to **`246`**! Always cast image masks or counts to `int32`/`float32` before arithmetic or when cell counts can exceed 65,535 (e.g., whole-slide Cellpose masks!).
4. **Timestamps & Time Zones:**
   - Always store **UTC (`TIMESTAMPTZ` / ISO-8601 `...Z`)**! Naive local timestamps create impossible duplicates or 1-hour gaps during Daylight Saving Time (DST) transitions.
5. **Identifiers Are Strings, Not Numbers:**
   - `user_id`, `zip_code`, `phone`, `SKU`, `barcode`: store as **`TEXT`/`STRING`**. Converting `"00742"` to integer destroys leading zeros, and 19-digit IDs silently lose low digits in `float64`!
6. **Missing-Value Sentinels:**
   - In Pandas/NumPy, `np.nan` forces `int64` columns up to `float64` (prefer Pandas nullable `Int64` or explicit `NaN`-aware schemas). Never use `-999` or `0` as undocumented missing placeholders!

---

## 8. Runnable Lab 08 (SQLite, Data Leakage & Special Data Types)

Run the companion lab — uses Python's built-in `sqlite3` (zero extra installs!):

```bash
# macOS / Linux
MPLBACKEND=Agg python src/lab08_databases_data_types_and_pit_joins.py

# Windows (PowerShell)
$env:MPLBACKEND="Agg"; python src/lab08_databases_data_types_and_pit_joins.py
```

What [`src/lab08_databases_data_types_and_pit_joins.py`](../src/lab08_databases_data_types_and_pit_joins.py) verifies with hard assertions:
1. **SQL Fan-Out Join Trap & Three-Valued `NULL` Logic:** Proves a naive `users -> orders -> tickets` join multiplies true revenue drastically, while CTE pre-aggregation recovers exact revenue (`error < 1e-6`), and proves `NOT IN` with a `NULL` returns `0` rows vs. `NOT EXISTS` returning the true unmatched set.
2. **Point-in-Time (`ASOF`) SQL Join vs. Temporal Leakage:** Builds two churn feature tables in SQL over 600 users and thousands of timestamped transactions — proves the leaky full-history SQL query inflates CV ROC-AUC artificially (`leaky_auc > pit_auc + 0.08`) vs. strict `tx_day < as_of_day`.
3. **Cyclical Time Encoding:** Proves Ridge regression on raw `hour` (`0..23`) fails badly across midnight while `sin/cos` cyclical encoding recovers `R² > 0.85`.
4. **Compositional Simplex Trap:** Takes 3 **statistically independent** positive count variables (`|r| < 0.12`), divides each row by its sum, and proves closure induces a strong **spurious negative correlation (`r < -0.35`)**!

![Databases, Point-in-Time Joins & Data Type Traps](../outputs/lab08_databases_pit_joins.png)

---

## 9. Hands-On Exercises

1. **Star Schema Design:** Design a normalized 3NF schema *and* a Star Schema (`fact_` + `dim_` tables, including SCD2 validity columns for `dim_subscription`) for a streaming music app (users, songs, artists, plays, subscriptions).
2. **`EXPLAIN QUERY PLAN` Drill:** In `sqlite3` or DuckDB, create a 200,000-row `events(user_id, event_ts, amount)` table. Run a query filtering on `user_id` and `event_ts` *before* and *after* adding `CREATE INDEX idx_user_ts ON events(user_id, event_ts)`. Also test filtering on `event_ts` *alone* to verify the leftmost-prefix rule!
3. **Parquet vs. CSV Benchmark:** Save a 200,000-row Pandas DataFrame (with mixed numeric, string, datetime, and nullable columns) to both CSV and Parquet. Compare disk size, read time, and whether dtypes survive round-tripping identically.
4. **CLR Implementation:** On the closed compositional matrix from `lab08`, implement Aitchison's CLR transform `np.log(P / gmean(P, axis=1, keepdims=True))` and inspect how the geometry and correlation structure change compared to raw proportions.
5. **Audit Your Own Dataset:** Pick any public dataset and classify **every single column** by all three lenses (Measurement Scale, Modality, Storage Dtype), flagging at least 2 dtype/encoding risks.

---

## Mastery Checklist

- [ ] I can distinguish OLTP vs. OLAP, row vs. columnar storage, ACID guarantees, 3NF normalization, and Star Schemas (including SCD2).
- [ ] I understand SQL three-valued logic (`UNKNOWN`), why `NOT EXISTS` beats `NOT IN`, and how to prevent fan-out join duplication with CTEs.
- [ ] I can write a leak-free Point-in-Time (`ASOF`) SQL join (`tx_day < as_of_day`).
- [ ] I know when to use Relational, OLAP, Document, Key-Value, Wide-Column, Time-Series, Graph, and Vector databases — and why Parquet/Zarr crush CSV.
- [ ] I can classify variables across all **3 orthogonal lenses**: measurement scale/domain (including compositional CLR, cyclical, survival), modality, and storage dtype precision (`DECIMAL`, `uint16` overflow, UTC, string IDs).

---

[← Module 01: Python, SQL & Dev](01_python_and_developer_foundations.md) | [README](../README.md) | [Next: Module 02 — Math for Data & ML →](02_math_for_data_and_ml.md) | [Español](es/01b_databases_and_data_types.md)
