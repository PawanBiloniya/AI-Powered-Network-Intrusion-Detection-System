# AI-Powered Network Intrusion Detection System Using Machine Learning

An MCA Final Year Project that detects and classifies malicious network
traffic using classical Machine Learning, Deep Learning, and hybrid
architectures, served through a full-stack Flask web dashboard.

> Status: **Phases 1-6 complete** — full ML/DL pipeline, Flask backend,
> Bootstrap dashboard, and PDF/Excel/CSV reporting are all in place and
> tested. See [Project Phases](#project-phases) below.

---

## 1. Overview

Traditional signature-based Intrusion Detection Systems (IDS) struggle
against new and evolving attacks. This project builds an adaptive,
ML/DL-driven IDS that learns attack behavior from historical network
traffic and classifies live/uploaded traffic into:

- Normal
- DoS
- DDoS
- Brute Force
- Port Scan
- Botnet
- Web Attack
- Unauthorized Access

Six candidate model architectures are trained and benchmarked against
each other, and the best performer is automatically selected for
production inference:

1. Random Forest
2. XGBoost
3. CNN + Random Forest
4. LSTM + Random Forest
5. CNN + XGBoost
6. Transformer + XGBoost

## 2. Tech Stack

| Layer            | Technology |
|-------------------|-----------|
| Language          | Python 3.12+ |
| Backend           | Flask, Flask-SQLAlchemy, Flask-Login |
| Frontend          | HTML5, CSS3, Bootstrap 5, JavaScript, Chart.js |
| Database          | SQLite |
| Machine Learning  | Scikit-learn, XGBoost |
| Deep Learning     | TensorFlow / Keras (CNN, LSTM, Transformer) |
| Data Processing   | Pandas, NumPy |
| Visualization     | Matplotlib, Plotly, Seaborn |
| Reports           | ReportLab / fpdf2 (PDF), OpenPyXL / XlsxWriter (Excel), CSV |
| Version Control   | Git |

## 3. Datasets

The supported real datasets are:

- **CICIoT2022**
- **CICIoT2023**
- **CICIoT2024**
- **CICIoT2025**

Each dataset is processed in its own isolated directory under
`dataset/raw/` and `dataset/processed/`, with year-specific
preprocessing and artifact handling.

> **Note on scope:** this system performs offline/batch and
> file-based traffic classification, not raw packet-capture sniffing.
> "Real-time" dashboard views are driven by replaying/streaming
> processed traffic records. This is called out explicitly here so it
> is accurately represented in the project viva.

## 4. Project Structure

```
AI_IDS/
├── app.py                     # Flask app entrypoint (Phase 4)
├── config.py                  # Central configuration
├── database.py                # SQLAlchemy models + DB init
├── preprocess.py              # Cleaning/merging/encoding/scaling (Phase 2)
├── feature_engineering.py     # Feature construction/selection (Phase 2)
├── data_generator.py          # Synthetic dataset generator (Phase 2)
├── train_model.py             # Training orchestrator for all 6 models (Phase 3)
├── predict.py                 # Inference pipeline (Phase 3/4)
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── models/                    # Model class definitions (Phase 3)
├── saved_models/              # Serialized trained models + metadata
├── dataset/
│   ├── raw/                   # Uploaded / source dataset files
│   └── processed/             # Cleaned, merged, train/test splits
├── templates/                 # Jinja2 HTML pages (Phase 5)
├── static/
│   ├── css/  ├── js/  ├── img/
├── reports/                   # Generated PDF/Excel/CSV reports
├── logs/                      # Application + training logs
├── utils/                     # Shared helpers (validators, report builders)
├── docs/                      # Diagrams, schema.sql, documentation
└── tests/                     # Unit / integration tests (Phase 7)
```

## 5. Database Schema

SQLite database (`ai_ids.db`), managed via SQLAlchemy models in
`database.py`. Full reference SQL is in [`docs/schema.sql`](docs/schema.sql).

| Table            | Purpose |
|------------------|---------|
| `users`          | Authentication + role (admin/analyst) |
| `uploaded_files` | Metadata for every uploaded dataset file |
| `training_logs`  | One row per model training run |
| `model_metrics`  | Evaluation metrics linked to a training run |
| `predictions`    | Every classification made via the dashboard |
| `reports`        | Generated PDF/Excel/CSV report artifacts |

## 6. Installation & Setup

```bash
# 1. Clone / unzip the project, then move into it
cd AI_IDS

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# edit .env and set a real SECRET_KEY / admin credentials

# 5. Initialize the database (creates ai_ids.db + default admin user)
python database.py
```

Expected output:

```
[OK] Database created at: /path/to/AI_IDS/ai_ids.db
[OK] Default admin user  : admin
[OK] Default admin pass  : Admin@12345
[!] Change the default admin password immediately after first login.
```

The Flask application itself (`app.py`) is delivered in **Phase 4** of
this build; running it will be documented here once available.

## 7. Configuration

All configuration lives in `config.py`:

- `Config` — shared defaults (paths, dataset list, attack taxonomy, model registry)
- `DevelopmentConfig` / `TestingConfig` / `ProductionConfig` — per-environment overrides
- Selected via the `FLASK_ENV` environment variable

Key constants an evaluator may want to inspect:

- `Config.ATTACK_CLASSES` — the 8-class unified label taxonomy
- `Config.MODEL_REGISTRY` — the 6 candidate architectures and their module paths
- `Config.SUPPORTED_DATASETS` — CICIoT2022 / CICIoT2023 / CICIoT2024 / CICIoT2025

## 8. Project Phases

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Folder structure, config, database layer | ✅ Complete |
| 2 | Data generation, preprocessing, feature engineering | ✅ Complete |
| 3 | 6 ML/DL models, training, comparison, best-model selection | ✅ Complete |
| 4 | Flask backend, auth, APIs | ✅ Complete |
| 5 | Bootstrap frontend, dashboard UI | ✅ Complete |
| 6 | Charts, PDF/Excel/CSV reports, prediction history | ✅ Complete |
| 7 | Testing, documentation (ER/DFD/UML), deployment | ⏳ Pending |

## 9. Default Credentials (Development Only)

| Username | Password | Role |
|----------|----------|------|
| `admin`  | `Admin@12345` | admin |

**Change these before any real deployment** — set `ADMIN_USERNAME` /
`ADMIN_PASSWORD` in `.env` before the first run of `database.py`.

## 10. Authors

Pawan Kumar Biloniya & Punit PV — 2nd Semester, MCA
