# Toxic Comment Classifier — Project Overview

> **Ground-Truth Technical Reference** generated from direct inspection of all repository source files, configurations, pipeline definitions, workflows, tests, and serialized artifacts.

---

## 1. Executive Summary

**Toxic Comment Classifier** is an end-to-end, multi-label Natural Language Processing (NLP) system that predicts toxicity probabilities and calibrated moderation decisions for free-text comments across **six target categories**: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`.

### Core Problem & Target Use Case
Online platforms and moderation workflows need fast, automated scoring of user-generated text to flag harmful language across distinct severity and intent dimensions. Instead of a single binary "toxic vs. clean" classifier, this system provides:
- **Per-category probability scores** (`0.0` to `1.0`) and **F1-calibrated binary flags** across all six toxicity labels.
- **A thread-safe dual-model inference engine** (`PredictionPipeline`) allowing callers to choose between:
  1. **Logistic Regression (`lr`)**: A fast, sparse-feature baseline using a `FeatureUnion` of 50,000 word n-gram + 60,000 character n-gram TF-IDF features (`110,000` dimensions total) and `OneVsRestClassifier(LogisticRegression)`.
  2. **BiLSTM (`bilstm`)**: A Bidirectional LSTM deep learning model initialized with pre-trained 300-dimensional FastText embeddings (`wiki-news-300d-1M.vec`), lazily loaded on first inference with `threading.Lock()` protection.

### End-to-End Lifecycle
1. **Data Ingestion (`stage_01`)**: Extracts training, test, and test-label collections from MongoDB via `pymongo`, merges test comments with test labels on `id`, and exports `train.csv` (`159,571` rows) and `test.csv` (`159,644` rows).
2. **Preprocessing & Feature Engineering (`stage_02`)**: Normalizes text (`clean_text`), performs a stratified `80/20` train/validation split (`random_state=42`), fits a Word+Char `TfidfVectorizer` (`FeatureUnion`), filters Kaggle `-1` padding rows from the test set (`66,538` valid labeled rows remaining), and persists sparse matrices and the fitted vectorizer.
3. **Baseline Training & Evaluation (`stage_03`–`stage_04`)**: Trains `OneVsRestClassifier(LogisticRegression)` (`max_iter=200`) on the sparse TF-IDF training matrix, tunes per-label F1-maximizing thresholds on the validation split, evaluates on the blind test set, writes `metrics.json`, and logs parameters/metrics to MLflow on DagsHub (fault-tolerant if offline/unauthenticated).
4. **Deep Learning Training & Evaluation (`stage_05`–`stage_06`)**: Fits a Keras `Tokenizer` (top `20,000` words) on the same `80/20` stratified split (`random_state=42`), downloads/loads FastText 300D embeddings, trains a Keras `Sequential` BiLSTM network, tunes per-label F1-maximizing probability thresholds on the validation split, exports both `keras_tokenizer.joblib` and dependency-free `tokenizer_config.json`, evaluates on `test.csv`, writes `metrics.json`, and logs to MLflow on DagsHub.
5. **Serving & Deployment**:
   - **Dockerized Gunicorn + Flask API & Web Dashboard (`flask_app.py` + `templates/index.html`)**: Containerized via a slim non-root `Dockerfile` and deployed to **AWS EC2** via GitHub Actions CD (`.github/workflows/cd.yaml`) with post-deploy `/health` verification.
   - **Gradio Web App (`app.py`)**: Targets **Hugging Face Spaces** with `@spaces.GPU` (ZeroGPU) inference and non-blocking background MongoDB prediction logging.

---

## 2. Tech Stack & Dependencies — What We Used and Why

> **Note on Dependency Manifests:** The repository maintains three synchronized dependency manifests: `requirements.in` / `requirements.txt` (full training, MLflow/DVC, and Hugging Face Spaces environment) and `requirements-deploy.txt` (minimal Flask + Gunicorn + `tensorflow-cpu` inference dependencies for Docker/EC2).

| Category | Tool / Library | Where Used | Why It Is Used (Role & Rationale) |
| :--- | :--- | :--- | :--- |
| **Language** | Python `3.12` | `.github/workflows/ci.yaml`, `.github/workflows/cd.yaml`, `Dockerfile`, `Toxic-Comment-Classifier/README.md` | Stated in CI/CD, Dockerfile (`python:3.12-slim`), and HF Space metadata; provides runtime consistency across training, CI, and production. |
| **Classical ML** | `scikit-learn` | `data_preprocessing.py`, `model_training.py`, `model_evaluation.py`, `text_utils.py`, `prediction_pipeline.py` | Provides `TfidfVectorizer`, `FeatureUnion`, `train_test_split`, `OneVsRestClassifier`, `LogisticRegression`, and evaluation metrics (`roc_auc_score`, `f1_score`, `log_loss`, etc.). *Inferred rationale:* fast sparse-matrix training and a strong linear baseline. |
| **Deep Learning** | `tensorflow` / `tensorflow-cpu` (Keras) | `bilstm_training.py`, `bilstm_evaluation.py`, `prediction_pipeline.py` | Builds, trains, saves (`.keras`), and executes the Bidirectional LSTM model; `tensorflow-cpu` is used in `requirements-deploy.txt` to avoid pulling GPU/CUDA binaries into CPU-only Docker/EC2 containers. |
| **Pre-trained Embeddings** | FastText `wiki-news-300d-1M.vec` | `bilstm_training.py` | Downloaded at training time from `dl.fbaipublicfiles.com` to populate a frozen 300D `Embedding` matrix for the BiLSTM vocabulary, avoiding training word vectors from scratch. |
| **Data Manipulation** | `pandas`, `numpy`, `scipy` (via sklearn/joblib) | `data_ingestion.py`, `data_preprocessing.py`, `text_utils.py`, `model_training.py`, `bilstm_training.py`, `bilstm_evaluation.py`, `prediction_pipeline.py` | Tabular CSV I/O, DataFrame merges, array manipulation, and sequence padding. |
| **Serialization** | `joblib`, `json` | `utils/common.py`, `data_preprocessing.py`, `model_training.py`, `bilstm_training.py`, `convert_tokenizer.py`, `prediction_pipeline.py` | `joblib` persists fitted sklearn models, sparse matrices, Keras tokenizers, and threshold dicts. `json` is used by `bilstm_training.py`, `convert_tokenizer.py`, and `SimpleTokenizer` to load vocabulary and Keras `filters`/`split` config without importing TensorFlow at startup. |
| **Database** | MongoDB via `pymongo` | `data_ingestion.py`, `app.py` | Decouples raw dataset storage (`train`, `test`, `test_labels` collections) from training compute, and persists Gradio inference logs (`predictions` collection) asynchronously via a background thread pool in `app.py`. |
| **Web Serving (EC2 / Docker)** | `Flask`, `gunicorn`, `templates/index.html` (Vanilla JS/CSS) | `flask_app.py`, `templates/index.html`, `Dockerfile`, `.github/workflows/cd.yaml` | Serves a single-page glassmorphic UI and hardened JSON REST endpoints (`/`, `/health`, `/models`, `/predict`) under Gunicorn (`1` worker, `4` threads) to avoid duplicating TensorFlow memory across worker processes. |
| **Web Serving (HF Spaces)** | `gradio`, `spaces` | `app.py`, `Toxic-Comment-Classifier/README.md`, `requirements.txt`, `requirements.in` | Provides a Gradio UI (`gr.Blocks`) and `@spaces.GPU` decorator for Hugging Face ZeroGPU execution. |
| **Pipeline & Versioning** | `dvc` (Data Version Control) | `dvc.yaml`, `dvc.lock`, `.dvc/config`, `.github/workflows/cd.yaml` | Tracks the 6-stage training DAG, caches datasets/models, and pulls inference artifacts (`bilstm_model.keras`, `keras_tokenizer.joblib`, `tokenizer_config.json`, `optimal_thresholds.joblib`, `model.joblib`, `vectorizer.joblib`) onto EC2 during CD. |
| **Experiment Tracking** | `mlflow`, `dagshub` | `utils/mlflow_utils.py`, `model_evaluation.py`, `bilstm_evaluation.py` | Logs preprocessing/training parameters and per-label/mean test metrics to DagsHub (`vyash0048/Toxic-Comment-Classifier`), wrapped in fault-tolerant error handling. |
| **Config & Validation** | `pyYAML`, `python-box` (`ConfigBox`), `ensure` (`@ensure_annotations`), `python-dotenv` | `utils/common.py`, `config/configuration.py`, `data_ingestion.py`, `app.py` | Parses `config/config.yaml` and `params.yaml` into dot-accessible `ConfigBox` objects, enforces runtime type annotations on utility helpers, and loads `.env` variables. |
| **Containerization, CI/CD & Testing** | `Docker` (`python:3.12-slim`), `GitHub Actions`, `uv`, `flake8`, `pytest` | `Dockerfile`, `.github/workflows/ci.yaml`, `.github/workflows/cd.yaml`, `tests/*` | Slim non-root Docker build fits within EC2's 6.7 GB root volume; CI runs `flake8`, mandatory `pytest -v`, and `docker build`; CD pulls DVC artifacts and deploys the Docker container on AWS EC2 with a `/health` smoke check. |

---

## 3. Capabilities & Scope — What It Does vs. What It Does NOT Do

### What It Does (Implemented & Verified)
1. **Calibrated Multi-Label Toxicity Classification (6 Labels):**
   - Outputs rounded probabilities (`round(float(prob), 4)`) via `PredictionPipeline.predict()` and full calibrated moderation payloads (`probabilities`, `thresholds`, `flagged`, `is_toxic`) via `PredictionPipeline.predict_detailed()` (`src/ToxicCommentClassifier/pipeline/prediction_pipeline.py`).
2. **Thread-Safe Dual-Model Inference with Memory Guards:**
   - Loads TF-IDF + Logistic Regression eagerly at `PredictionPipeline.__init__()`, along with LR `optimal_thresholds.joblib` (defaulting to `0.5` if missing).
   - Checks BiLSTM artifact availability at startup, loads BiLSTM `optimal_thresholds.joblib`, and **lazily loads** `SimpleTokenizer` (or `keras_tokenizer.joblib`) + `bilstm_model.keras` on the first `"bilstm"` prediction request under a `threading.Lock()` (double-checked locking) to prevent concurrent initialization races and premature TensorFlow/CUDA startup.
   - Automatically skips BiLSTM loading if `RENDER=true` is set in the environment (`prediction_pipeline.py:92-93`) to prevent OOM crashes on 512MB RAM hosts.
   - Replicates Keras `Tokenizer` `filters`, `split`, `lower`, `num_words`, and `<OOV>` behavior identically in `SimpleTokenizer` (verified against `tensorflow.keras.preprocessing.text.Tokenizer` in `tests/test_tokenizer.py`).
3. **Hardened Flask REST API + Dashboard (`flask_app.py`, `templates/index.html`):**
   - `GET /`: Interactive dashboard rendering probabilities, calibrated per-label thresholds, `Flagged`/`Safe` badges, and an overall verdict banner.
   - `GET /health`: Health endpoint returning `{"status": "healthy", "models": [...]}` (`200`).
   - `GET /models`: Model discovery returning available model keys (`["lr", "bilstm"]`).
   - `POST /predict`: Validates JSON via `request.get_json(silent=True)`, enforces `MAX_COMMENT_LENGTH` (default `5000`), validates model names, logs unhandled server errors internally without leaking raw exceptions, and returns `predictions`, `thresholds`, `flagged`, and `is_toxic`.
4. **Gradio UI with Non-Blocking MongoDB Logging (`app.py`):**
   - Executes inference on `@spaces.GPU` and submits `predictions_collection.insert_one(...)` (with `predictions`, `thresholds`, `flagged`, `is_toxic`, and UTC timestamp) to a `ThreadPoolExecutor(max_workers=2)` so MongoDB latency or downtime never blocks user responses.
5. **Reproducible 6-Stage Training & Evaluation Pipeline (`dvc.yaml` / `main.py`):**
   - Both Logistic Regression (`max_iter=200`) and BiLSTM share the exact `80/20` stratified split (`DataPreprocessing.test_size=0.20`, `random_state=42`), shared `clean_text()`/`LABELS`/`find_optimal_thresholds()` (`text_utils.py`), and fault-tolerant DagsHub/MLflow logging (`mlflow_utils.py`).
6. **Automated Unit & API Test Suite (`tests/`):**
   - Covers `clean_text` & `find_optimal_thresholds` (`tests/test_preprocessing.py`), `SimpleTokenizer` parity & `_pad_sequences` (`tests/test_tokenizer.py`), `ConfigurationManager` (`tests/test_config.py`), and Flask endpoints (`tests/test_flask_api.py`, `15` tests total).

### What It Does NOT Do (Explicit Boundaries & Non-Goals)
1. **No MongoDB Logging in `flask_app.py`:** Prediction persistence to MongoDB is scoped strictly to the Gradio app (`app.py`). The Dockerized Flask API on EC2 (`flask_app.py`) is stateless and does not connect to MongoDB.
2. **No Authentication, Rate Limiting, or CORS Middleware:** `/predict` and Gradio endpoints have no API key/JWT auth, rate limiting, or `Flask-Cors` middleware.
3. **No Multi-Language Support or Active Moderation Actions:** `clean_text()` and TF-IDF (`strip_accents="unicode"`, `stop_words="english"`) plus English FastText vectors (`wiki-news-300d-1M.vec`) target English text only. The system only scores text; it does not block or mutate external platforms.
4. **No Live Reachability to the Original MongoDB Atlas Cluster:** As observed during `dvc repro`, the Atlas host `_mongodb._tcp.cluster0.pso2rut.mongodb.net` referenced in `.env` currently fails DNS resolution, so `stage_01_data_ingestion` relies on cached CSVs (`train.csv`, `test.csv`) unless `.env` is updated to an active MongoDB cluster.
5. **No End-to-End Integration Tests Against Live Models/DB:** `tests/test_flask_api.py` uses a mocked `PredictionPipeline` so CI runs cleanly without pulling large DVC model binaries or connecting to MongoDB.

---

## 4. System Architecture & Data/Execution Flow

### Architectural Pattern
The project follows a **Config-Driven Modular ML Pipeline + Single-Worker Multi-Threaded Inference Service** architecture:
- **Offline Training Plane:** Directed Acyclic Graph (DAG) orchestrated by DVC (`dvc.yaml`) or sequentially via `main.py`, backed by centralized YAML configs (`config/config.yaml`, `params.yaml`), immutable `@dataclass(frozen=True)` config entities, shared helpers (`text_utils.py`, `mlflow_utils.py`), and `ConfigurationManager`.
- **Online Serving Plane:** Two standalone entry points (`flask_app.py` via Gunicorn in Docker on AWS EC2, and `app.py` via Gradio on Hugging Face Spaces) wrapping a thread-safe `PredictionPipeline` singleton.

### System Architecture Diagram

```mermaid
flowchart TB
    subgraph External["External Systems & Storage"]
        Mongo[("MongoDB\n(train, test, test_labels, predictions)")]
        FT["FastText Public Mirror\n(wiki-news-300d-1M.vec.zip)"]
        DagsHub["DagsHub\n(DVC Remote + MLflow Server)"]
    end

    subgraph Training["Offline ML Pipeline (dvc repro / main.py)"]
        S1["stage_01: DataIngestion\nMongoDB -> CSV"]
        S2["stage_02: DataPreprocessing\nClean + 80/20 Split + TF-IDF FeatureUnion"]
        S3["stage_03: ModelTraining\nOneVsRest(LogisticRegression, max_iter=200) + Thresholds"]
        S4["stage_04: ModelEvaluation\nCalibrated Metrics + Fault-Tolerant MLflow"]
        S5["stage_05: BiLSTMTraining\n80/20 Split + FastText + BiLSTM + Thresholds + JSON Tokenizer"]
        S6["stage_06: BiLSTMEvaluation\nCalibrated Metrics + Fault-Tolerant MLflow"]

        S1 --> S2
        S2 --> S3 --> S4
        S1 --> S5 --> S6
    end

    subgraph Artifacts["Local / DVC-Tracked Artifacts"]
        LR_Art["vectorizer.joblib\nmodel.joblib\noptimal_thresholds.joblib (LR)"]
        Bi_Art["bilstm_model.keras\nkeras_tokenizer.joblib\ntokenizer_config.json\noptimal_thresholds.joblib (BiLSTM)"]
        Metrics["metrics.json (LR & BiLSTM)"]
    end

    subgraph Serving["Online Inference Layer"]
        Pipe["PredictionPipeline\n(Eager LR + Lock-Guarded Lazy BiLSTM)"]
        Flask["flask_app.py (Gunicorn 1w x 4t)\n(GET /, /health, /models, POST /predict)\n[AWS EC2 / Docker]"]
        Gradio["app.py\n(Gradio Blocks + @spaces.GPU)\n[Hugging Face Spaces]"]
        UI["templates/index.html"]

        UI <--> Flask
        Flask --> Pipe
        Gradio --> Pipe
    end

    Mongo -->|PyMongo export| S1
    FT -->|urllib download| S5
    S2 & S3 --> LR_Art
    S5 --> Bi_Art
    S4 & S6 --> Metrics
    S4 & S6 -->|log_mlflow_experiment| DagsHub
    Artifacts <-->|dvc push / dvc pull| DagsHub
    LR_Art & Bi_Art --> Pipe
    Gradio -->|ThreadPoolExecutor insert_one| Mongo
```

### Core Execution / Data Flow Diagram (Inference Request Lifecycle)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Client as Browser (index.html) / Gradio UI
    participant Server as flask_app.py (Gunicorn) or app.py
    participant Pipe as PredictionPipeline
    participant Pre as clean_text()
    participant LR as TF-IDF + OneVsRest(LR)
    participant Bi as SimpleTokenizer + BiLSTM (.keras)
    participant DB as MongoDB (app.py background thread)

    Note over Server,Pipe: Startup: PredictionPipeline() loads LR + LR thresholds eagerly;<br/>records BiLSTM paths + BiLSTM thresholds (unless RENDER=true)

    User->>Client: Enters comment text & selects model ("lr" or "bilstm")
    Client->>Server: POST /predict {text, model} (or Gradio submit)
    Server->>Server: Validate JSON dict, non-empty text <= MAX_COMMENT_LENGTH, valid model
    Server->>Pipe: predict_detailed(text, model_type)
    Pipe->>Pre: clean_text(text) -> lowercase, strip newlines, URLs->" URL "

    alt model_type == "lr"
        Pipe->>LR: tfidf_vectorizer.transform([cleaned])
        LR->>Pipe: model.predict_proba(...) -> 6 probabilities
    else model_type == "bilstm"
        opt First BiLSTM call (double-checked locking via _bilstm_lock)
            Pipe->>Bi: Load SimpleTokenizer(tokenizer_config.json)<br/>or joblib.load(keras_tokenizer.joblib)
            Pipe->>Bi: tf.keras.models.load_model(bilstm_model.keras)
        end
        Pipe->>Bi: texts_to_sequences (filters/split/OOV) -> _pad_sequences(maxlen=150)
        Bi->>Pipe: bilstm_model.predict(padded) -> 6 probabilities
    end

    Pipe-->>Server: {probabilities, thresholds, flagged, is_toxic}

    opt If served via app.py (Gradio)
        Server--)DB: _db_executor.submit(_insert_prediction_record) [non-blocking]
    end

    Server-->>Client: JSON response / Formatted Markdown
    Client-->>User: Renders probabilities, thresholds, Flagged/Safe badges & verdict
```

### Step-by-Step Training Execution Walkthrough
1. **Configuration Loading:** Every stage instantiates `ConfigurationManager()` (`src/ToxicCommentClassifier/config/configuration.py`), reading `config/config.yaml` and `params.yaml` via `read_yaml()` and creating `artifacts/`.
2. **Stage 1 (`stage_01_data_ingestion.py` -> `DataIngestion.initiate_data_ingestion`):** Connects to `MONGODB_URI` / `DATABASE_NAME`, exports `TRAIN_COLLECTION`, `TEST_COLLECTION`, and (if set) `TEST_LABELS_COLLECTION` (left-joined onto test on `"id"`), drops `_id`, and writes `artifacts/data_ingestion/train.csv` (`159,571` rows) and `test.csv` (`159,644` rows).
3. **Stage 2 (`stage_02_data_preprocessing.py` -> `DataPreprocessing.initiate_data_preprocessing`):** Applies `clean_text()`, splits `train.csv` `80/20` stratified by `is_toxic` (`random_state=42`), fits `FeatureUnion([("word", TfidfVectorizer), ("char", TfidfVectorizer)])` (`(127656, 110000)` train / `(31915, 110000)` validation), filters `test.csv` rows containing Kaggle's `-1` padding (`66,538` valid rows), and saves `vectorizer.joblib` and sparse `.joblib` matrices.
4. **Stage 3 (`stage_03_model_training.py` -> `ModelTraining.initiate_model_training`):** Trains `OneVsRestClassifier(LogisticRegression(solver="saga", C=0.5, max_iter=200, n_jobs=1), n_jobs=-1)`, computes per-label validation ROC-AUC (`0.9846` mean) and F1-optimal thresholds via `find_optimal_thresholds()`, and saves `model.joblib` + `artifacts/model_training/optimal_thresholds.joblib`.
5. **Stage 4 (`stage_04_model_evaluation.py` -> `ModelEvaluation.initiate_model_evaluation`):** Evaluates `model.joblib` on `preprocessed_blind_test.joblib` using LR's `optimal_thresholds.joblib`, saves `artifacts/model_evaluation/metrics.json` (`mean_auc: 0.9685`), and calls `log_mlflow_experiment()`.
6. **Stage 5 (`stage_05_bilstm_training.py` -> `BiLSTMTraining.initiate_bilstm_training`):** Splits `train.csv` using the same `test_size=0.2, random_state=42` from `DataPreprocessing`, fits Keras `Tokenizer(num_words=20000, oov_token="<OOV>")`, pads to `150`, loads `wiki-news-300d-1M.vec` (`999,994` vectors) into a frozen `(20000, 300)` `Embedding` layer, builds `SpatialDropout1D(self.config.spatial_dropout)` + `Bidirectional(LSTM(128))` + `GlobalMaxPool1D` + `Dense(64)` + `Dropout(0.3)` + `Dense(6, sigmoid)`, trains with `ReduceLROnPlateau` + `EarlyStopping(patience=2)`, tunes thresholds via `find_optimal_thresholds()`, and saves `bilstm_model.keras`, `keras_tokenizer.joblib`, `tokenizer_config.json`, and `optimal_thresholds.joblib`.
7. **Stage 6 (`stage_06_bilstm_evaluation.py` -> `BiLSTMEvaluation.initiate_bilstm_evaluation`):** Evaluates `bilstm_model.keras` on valid labeled rows of `test.csv` (`66,538` rows) using BiLSTM's `optimal_thresholds.joblib`, saves `artifacts/bilstm_evaluation/metrics.json` (`mean_auc: 0.9663`), and calls `log_mlflow_experiment()`.

---

## 5. Complete Project Structure

### Directory Tree (Excluding `.git`, `venv`, `__pycache__`, `.pytest_cache`, `.dvc/cache`, `.dvc/tmp`)

```text
Toxic-Comment-Classifier/
├── .dvc/
│   ├── .gitignore                         # Ignores /config.local, /tmp, /cache
│   ├── config                             # DVC remote 'origin' pointing to DagsHub
│   └── config.local                       # Local DVC auth credentials (gitignored)
├── .github/
│   └── workflows/
│       ├── .gitkeep                       # Placeholder from template.py
│       ├── ci.yaml                        # GitHub Actions CI: flake8, pytest -v, docker build
│       └── cd.yaml                        # GitHub Actions CD: SSH to EC2, dvc pull, docker run, /health check
├── .vscode/
│   └── settings.json                      # Enables python.terminal.useEnvFile
├── Toxic-Comment-Classifier/              # Nested git clone of Hugging Face Space repo
│   ├── .gitattributes                     # HF Spaces Git LFS rules
│   └── README.md                          # HF Spaces YAML frontmatter (Gradio 6.22.0, Python 3.12)
├── artifacts/                             # Pipeline outputs & pre-trained weights (gitignored, DVC-tracked)
│   ├── bilstm_evaluation/
│   │   └── metrics.json                   # BiLSTM blind-test metrics (1,593 bytes)
│   ├── bilstm_training/
│   │   ├── bilstm_model.keras             # Trained Keras BiLSTM model (29,523,304 bytes)
│   │   ├── keras_tokenizer.joblib         # Pickled Keras Tokenizer (7,900,765 bytes)
│   │   ├── optimal_thresholds.joblib      # BiLSTM per-label F1 thresholds (137 bytes)
│   │   └── tokenizer_config.json          # TF-free JSON export with filters/split (3,497,320 bytes)
│   ├── data_ingestion/
│   │   ├── train.csv                      # 159,571 training rows (68,586,250 bytes)
│   │   └── test.csv                       # 159,644 merged test rows (64,224,049 bytes)
│   ├── data_preprocessing/
│   │   ├── preprocessed_blind_test.joblib # Sparse TF-IDF test matrix + labels (568,956,044 bytes)
│   │   ├── preprocessed_test.joblib       # Sparse TF-IDF val matrix + labels (298,887,012 bytes)
│   │   ├── preprocessed_train.joblib      # Sparse TF-IDF train matrix + labels (1,196,310,348 bytes)
│   │   └── vectorizer.joblib              # Fitted TF-IDF FeatureUnion (4,056,143 bytes)
│   ├── model_evaluation/
│   │   └── metrics.json                   # LR blind-test metrics (1,589 bytes)
│   └── model_training/
│       ├── model.joblib                   # Trained OneVsRest(LogisticRegression) (5,284,117 bytes)
│       └── optimal_thresholds.joblib      # LR per-label F1 thresholds (137 bytes)
├── assets/
│   ├── Toxic_Comment_Project.gif          # Demo GIF embedded in README.md
│   └── footer_image.jpg                   # Banner image embedded in README.md
├── config/
│   └── config.yaml                        # Artifact paths for all 6 pipeline stages
├── logs/
│   └── running_logs.log                   # Persistent pipeline & runtime log file
├── src/
│   └── ToxicCommentClassifier/
│       ├── __init__.py                    # Empty package marker
│       ├── exception.py                   # CustomException with script/line formatting
│       ├── logger.py                      # Dual file + stdout logger setup
│       ├── components/
│       │   ├── __init__.py                # Empty package marker
│       │   ├── data_ingestion.py          # DataIngestion (MongoDB -> CSV)
│       │   ├── data_preprocessing.py      # DataPreprocessing (split + TF-IDF FeatureUnion)
│       │   ├── model_training.py          # ModelTraining (OneVsRest LR + threshold tuning)
│       │   ├── model_evaluation.py        # ModelEvaluation (thresholded metrics + MLflow)
│       │   ├── bilstm_training.py         # BiLSTMTraining (FastText + Keras BiLSTM + thresholds)
│       │   └── bilstm_evaluation.py       # BiLSTMEvaluation (thresholded metrics + MLflow)
│       ├── config/
│       │   ├── __init__.py                # Empty package marker
│       │   └── configuration.py           # ConfigurationManager
│       ├── constants/
│       │   └── __init__.py                # CONFIG_FILE_PATH & PARAMS_FILE_PATH
│       ├── entity/
│       │   ├── __init__.py                # Re-exports all 6 config dataclasses
│       │   └── config_entity.py           # Frozen dataclasses for stage configs
│       ├── pipeline/
│       │   ├── __init__.py                # Empty package marker
│       │   ├── prediction_pipeline.py     # SimpleTokenizer & thread-safe PredictionPipeline
│       │   ├── stage_01_data_ingestion.py # Stage 1 runner
│       │   ├── stage_02_data_preprocessing.py # Stage 2 runner
│       │   ├── stage_03_model_training.py # Stage 3 runner
│       │   ├── stage_04_model_evaluation.py # Stage 4 runner
│       │   ├── stage_05_bilstm_training.py# Stage 5 runner
│       │   └── stage_06_bilstm_evaluation.py # Stage 6 runner
│       └── utils/
│           ├── __init__.py                # Empty package marker
│           ├── common.py                  # YAML/JSON/joblib I/O & directory helpers
│           ├── mlflow_utils.py            # Fault-tolerant DagsHub/MLflow logging helper
│           └── text_utils.py              # Shared LABELS, clean_text(), find_optimal_thresholds()
├── templates/
│   └── index.html                         # Flask frontend UI (HTML/CSS/Vanilla JS)
├── tests/
│   ├── test_config.py                     # ConfigurationManager unit tests
│   ├── test_flask_api.py                  # Flask /health, /models, /predict API tests
│   ├── test_preprocessing.py              # clean_text, LABELS, threshold tuning tests
│   └── test_tokenizer.py                  # SimpleTokenizer Keras parity & padding tests
├── .dockerignore                          # Excludes training data, .dvc, tests, research, .env
├── .dvcignore                             # Default DVC ignore file (comments only)
├── .env                                   # Local environment variables (gitignored)
├── .gitattributes                         # Git LFS tracking for *.keras, *.joblib, *.jpg
├── .gitignore                             # Python, env, artifacts/*, logs/, *.vec*, cv_pointers.md
├── Dockerfile                             # Slim non-root python:3.12-slim Gunicorn Flask container
├── LICENSE                                # MIT License (2026 vyash0048-bit)
├── PROJECT_OVERVIEW.md                    # This technical reference document
├── README.md                              # Project documentation & badges
├── app.py                                 # Gradio + ZeroGPU + async MongoDB app (HF Spaces)
├── convert_tokenizer.py                   # Exports keras_tokenizer.joblib -> tokenizer_config.json
├── cv_pointers.md                         # Personal resume bullet-point notes (gitignored)
├── dvc.lock                               # DVC lockfile with MD5 hashes & sizes of stage outputs
├── dvc.yaml                               # 6-stage DVC pipeline definition
├── flask_app.py                           # Hardened Flask REST API + dashboard server
├── main.py                                # Sequential runner executing stages 01 through 06
├── params.yaml                            # Hyperparameters for preprocessing, LR, and BiLSTM
├── requirements-deploy.txt                # Minimal Flask + Gunicorn + tensorflow-cpu requirements
├── requirements.in                        # Full authoring requirements
├── requirements.txt                       # Full training + HF Spaces requirements
├── setup.py                               # Setuptools package config for ToxicCommentClassifier
├── template.py                            # Initial project scaffolding script
├── wiki-news-300d-1M.vec                  # Extracted FastText 300D word vectors (gitignored)
└── wiki-news-300d-1M.vec.zip              # Downloaded FastText archive (gitignored)
```

### File-by-File Breakdown of Key Modules
- **Root Entry Points & Utilities:**
  - `flask_app.py`: Initializes Flask and a global `PredictionPipeline` singleton; exposes `GET /`, `GET /health`, `GET /models`, and hardened `POST /predict` (with `MAX_COMMENT_LENGTH` guard, `get_json(silent=True)`, and non-leaking `500` handling); runs under Gunicorn in Docker.
  - `app.py`: Initializes `PredictionPipeline`, connects to MongoDB, wraps `pipeline.predict_detailed` in `@spaces.GPU`, logs predictions non-blockingly via `ThreadPoolExecutor`, and serves `gr.Blocks`.
  - `main.py`: Sequentially runs Stages 01 through 06.
  - `convert_tokenizer.py`: Exports `word_index`, `num_words`, `oov_token`, `lower`, `char_level`, `filters`, and `split` from `keras_tokenizer.joblib` into `tokenizer_config.json`.
  - `setup.py`: Packages `src/ToxicCommentClassifier` as `ToxicCommentClassifier` (`0.0.0`).
- **Core Package (`src/ToxicCommentClassifier/`):**
  - `utils/text_utils.py`: Single source of truth for `LABELS`, `clean_text()`, and `find_optimal_thresholds()`.
  - `utils/mlflow_utils.py`: Best-effort `log_mlflow_experiment()` wrapping `dagshub.init` + `mlflow.start_run`.
  - `utils/common.py`: `@ensure_annotations`-guarded YAML, JSON, `joblib`, and directory utilities.
  - `constants/__init__.py`, `entity/config_entity.py`, `config/configuration.py`: Type-safe YAML-to-dataclass configuration wiring.
  - `components/*` & `pipeline/*`: Modular stages 01–06 and thread-safe online inference (`prediction_pipeline.py`).

---

## 6. Deep Dive into Core Modules & Logic

### 1. Shared Preprocessing & Threshold Search (`utils/text_utils.py`, `data_preprocessing.py`)
- `clean_text(text)` coerces `NaN` to `""`, lowercases, strips `\n`, replaces URLs (`https?://\S+|www\.\S+`) with `" URL "`, collapses whitespace, and falls back to `"unknown"`.
- `find_optimal_thresholds(y_true, y_prob)` scans `0.10` to `0.89` (step `0.01`) per label to maximize F1 score.
- `DataPreprocessing.make_vectorizer()` builds a `FeatureUnion` of Word TF-IDF (`ngram_range=(1, 2)`, `max_features=50000`, `min_df=2`, `stop_words="english"`) and Character TF-IDF (`ngram_range=(3, 5)`, `max_features=60000`, `min_df=2`).

### 2. Model 1 — Logistic Regression (`model_training.py`, `model_evaluation.py`)
- Fits `OneVsRestClassifier(LogisticRegression(solver="saga", C=0.5, max_iter=200, n_jobs=1), n_jobs=-1)` on `(127656, 110000)` sparse TF-IDF features.
- Computes per-label validation thresholds via `find_optimal_thresholds()` (`{'toxic': 0.25, 'severe_toxic': 0.12, 'obscene': 0.19, 'threat': 0.11, 'insult': 0.23, 'identity_hate': 0.16}`).
- Evaluates on `66,538` valid blind-test samples using those thresholds.

### 3. Model 2 — FastText + BiLSTM (`bilstm_training.py`, `bilstm_evaluation.py`)
- Uses the unified `80/20` stratified split (`test_size=0.20`, `random_state=42`).
- `_build_embedding_matrix()` loads `wiki-news-300d-1M.vec` (`999,994` vectors) into a frozen `(20000, 300)` `Embedding` matrix.
- `_build_model()` stacks `Input(150)` → `Embedding` → `SpatialDropout1D(self.config.spatial_dropout)` → `Bidirectional(LSTM(128, return_sequences=True, dropout=0.2))` → `GlobalMaxPool1D()` → `Dense(64, relu)` → `Dropout(0.3)` → `Dense(6, sigmoid)` compiled with `Adam(0.001)` and `binary_crossentropy`.
- Computes per-label thresholds (`{'toxic': 0.36, 'severe_toxic': 0.31, 'obscene': 0.49, 'threat': 0.1, 'insult': 0.46, 'identity_hate': 0.28}`).

### 4. Recorded Blind-Test Evaluation Metrics (`66,538` Samples, `artifacts/*/metrics.json`)

| Category | LR ROC-AUC | BiLSTM ROC-AUC | LR F1 | BiLSTM F1 | LR Recall | BiLSTM Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toxic` | 0.9431 | **0.9442** | **0.6275** | 0.6239 | 0.8189 | **0.8654** |
| `severe_toxic` | 0.9857 | **0.9889** | 0.3525 | **0.3881** | 0.6948 | **0.7629** |
| `obscene` | **0.9762** | 0.9746 | 0.6632 | **0.6656** | **0.7990** | 0.7946 |
| `threat` | **0.9919** | 0.9795 | **0.4851** | 0.2854 | 0.5024 | **0.6019** |
| `insult` | 0.9712 | **0.9716** | **0.6498** | 0.6360 | 0.7231 | **0.7555** |
| `identity_hate` | **0.9431** | 0.9393 | 0.5236 | **0.5537** | 0.5114 | **0.6250** |
| **Mean ROC-AUC** | **0.9685** | 0.9663 | — | — | — | — |

### 5. Inference Engine & Flask API (`prediction_pipeline.py`, `flask_app.py`)
- **`SimpleTokenizer` & `_pad_sequences`:** Replicate Keras `text_to_word_sequence` (`filters`, `split`, `lower`), `num_words` capping, `<OOV>` index substitution, and `pad_sequences` without requiring TensorFlow at startup.
- **Flask REST Endpoints (`flask_app.py`):**
  - `GET /`: Renders `templates/index.html`.
  - `GET /health`: Returns `200` `{"status": "healthy", "models": [...]}`.
  - `GET /models`: Returns `200` `{"models": [...]}`.
  - `POST /predict`:
    - Request JSON: `{"text": "<comment>", "model": "lr" | "bilstm"}` (`model` defaults to `"lr"`).
    - Validation: `400` on missing/invalid JSON, empty/non-string `text`, `len(text) > MAX_COMMENT_LENGTH`, or unavailable `model`; `500` generic `{"error": "Internal server error"}` on unexpected exceptions.
    - Success `200` Response: `{"text": "...", "model": "...", "predictions": {...}, "thresholds": {...}, "flagged": {...}, "is_toxic": bool}`.

---

## 7. Configuration, Environment & External Integrations

### Environment Variables

| Variable | Default Value | Required For | Purpose |
| :--- | :--- | :--- | :--- |
| `MONGODB_URI` | None | `data_ingestion.py`, `app.py` (optional in `app.py`) | MongoDB connection string for dataset ingestion and Gradio prediction logging. |
| `DATABASE_NAME` | None | `data_ingestion.py`, `app.py` (optional in `app.py`) | Target MongoDB database name. |
| `TRAIN_COLLECTION` | None | `data_ingestion.py` | MongoDB collection name containing training comments and labels. |
| `TEST_COLLECTION` | None | `data_ingestion.py` | MongoDB collection name containing test comments. |
| `TEST_LABELS_COLLECTION` | None (optional) | `data_ingestion.py` | Optional MongoDB collection merged onto `test_df` via `id`. |
| `PREDICTION_COLLECTION` | `"predictions"` | `app.py` | Target MongoDB collection for background Gradio prediction logs. |
| `DAGSHUB_USER_TOKEN` | None | `.github/workflows/cd.yaml`, DVC remote (`origin`), MLflow | Authenticates DVC pull/push against DagsHub (`${{ secrets.DAGSHUB_USER_TOKEN }}` in CD, local `.env` / `.dvc/config.local`). |
| `PORT` | `5000` | `flask_app.py`, `Dockerfile`, `cd.yaml` | HTTP port bound by Gunicorn / Flask. |
| `MAX_COMMENT_LENGTH` | `5000` | `flask_app.py` | Maximum character length accepted by `POST /predict`. |
| `RENDER` | None | `prediction_pipeline.py` | When `"true"`, skips BiLSTM loading to prevent OOM on 512MB RAM hosts. |

### External Integrations & GitHub Secrets
- **MongoDB:** Read via `pymongo.MongoClient` in `data_ingestion.py`; written non-blockingly via `ThreadPoolExecutor` in `app.py`.
- **DagsHub (DVC Remote + MLflow):** `.dvc/config` sets remote `origin` to `https://dagshub.com/vyash0048/Toxic-Comment-Classifier.dvc`; `log_mlflow_experiment()` logs params and metrics to `vyash0048/Toxic-Comment-Classifier`.
- **FastText Public File Hosting:** `bilstm_training.py` downloads `https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip`.
- **GitHub Actions Secrets (`.github/workflows/cd.yaml`):** Uses `secrets.EC2_HOST`, `secrets.EC2_USERNAME`, `secrets.EC2_SSH_KEY`, and `secrets.DAGSHUB_USER_TOKEN`.
- **Hugging Face Spaces:** Nested repo `Toxic-Comment-Classifier/` points to `https://huggingface.co/spaces/YashAI07/Toxic-Comment-Classifier`.

---

## 8. Setup, Usage & Testing

### Prerequisites & Installation
- Python `3.12` (with `uv` or `pip`)
- **Full training & HF Spaces environment:** `pip install -r requirements.txt`
- **Minimal Docker/EC2 inference environment:** `pip install -r requirements-deploy.txt`

### Running the Pipeline
```bash
# Reproduce stages via DVC (requires MongoDB credentials if stage_01 runs)
dvc repro
dvc push -r origin

# Or run all 6 stages sequentially
python main.py
```

### Running Inference Servers
```bash
# Flask dev server
python flask_app.py

# Production Docker + Gunicorn (1 worker, 4 threads)
docker build -t toxic-comment-classifier .
docker run -d --name toxic-app -p 5000:5000 toxic-comment-classifier

# Gradio UI (Hugging Face Spaces)
python app.py
```

### Linting & Automated Tests
```bash
# Critical syntax / undefined-name check (blocking in CI)
flake8 . --exclude=.git,__pycache__,venv,.venv,Toxic-Comment-Classifier --count --select=E9,F63,F7,F82 --show-source --statistics

# Style & complexity report (non-blocking in CI)
flake8 . --exclude=.git,__pycache__,venv,.venv,Toxic-Comment-Classifier --count --max-complexity=10 --max-line-length=127 --statistics

# Unit & API tests (15 tests)
pytest -v

# Validate DVC DAG
dvc dag
```

---

## 9. Known Limitations, Technical Debt & Potential Improvements

1. **Unreachable MongoDB Atlas Cluster in `.env`:** `stage_01_data_ingestion` failed DNS lookup on `_mongodb._tcp.cluster0.pso2rut.mongodb.net` during pipeline testing (data was restored from `.dvc/cache`). Updating `MONGODB_URI` to an active cluster (or adding a local CSV fallback mode) will prevent ingestion failures on fresh clones without DVC cache.
2. **Pre-Existing Style Warnings (`flake8`):** While critical `flake8` checks pass with `0` errors and `C901` complexity is `0`, `97` formatting/whitespace/import-style warnings remain in untouched legacy modules (`data_ingestion.py`, `common.py`, `template.py`, `main.py`, `configuration.py`, `config_entity.py`, `logger.py`).
3. **API Test Isolation vs. Full E2E Inference Test:** `tests/test_flask_api.py` mocks `PredictionPipeline` so CI passes without large DVC artifacts. Adding an optional integration test that runs against real artifacts when present would further harden releases.
4. **No Auth / Rate Limiting on Public Endpoints:** `POST /predict` enforces payload validation and `MAX_COMMENT_LENGTH`, but lacks API authentication and per-IP rate limiting (e.g., `Flask-Limiter` or Nginx reverse proxy limits on EC2).
5. **No Automated Hugging Face Space Sync in CD:** `.github/workflows/cd.yaml` deploys to AWS EC2 via Docker, while the nested `Toxic-Comment-Classifier/` HF Space clone is still updated manually.
