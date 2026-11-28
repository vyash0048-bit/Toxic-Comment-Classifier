<div align="center">

# 🛡️ Toxic Comment Classifier

### *AI-Powered Real-Time Content Moderation*

<p>
  <img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=22&pause=1000&color=6366F1&center=true&vCenter=true&random=false&width=600&lines=Multi-Label+Toxicity+Detection;Logistic+Regression+%2B+BiLSTM;FastText+300D+Embeddings;Real-Time+Comment+Analysis;~97%25+Mean+ROC-AUC+Score" alt="Typing SVG" />
</p>

<p>
  <a href="http://32.236.89.62:5000/">
    <img src="https://img.shields.io/badge/☁️%20Live%20App-AWS%20EC2-FF9900?style=for-the-badge&logo=amazonaws&labelColor=000" alt="AWS Live Demo" />
  </a>
  <a href="https://github.com/vyash0048-bit/Toxic-Comment-Classifier">
    <img src="https://img.shields.io/badge/Source%20Code-GitHub-181717?style=for-the-badge&logo=github&labelColor=000" alt="GitHub" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/DVC-Pipeline-13ADC7?style=flat-square&logo=dvc&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-Tracked-0194E2?style=flat-square&logo=mlflow&logoColor=white" />
</p>

<br/>

> Detect **toxic**, **severe_toxic**, **obscene**, **threat**, **insult**, and **identity_hate** language in real-time  
> using a dual-model architecture powered by 110K TF-IDF features and FastText 300D embeddings.

<br/>

<p align="center">
  <img src="assets/Toxic_Comment_Project.gif" alt="Toxic Comment Classifier Demo" width="800" />
</p>

<br/>

---

</div>

## ⚡ Highlights

<table>
<tr>
<td width="50%">

### 🎯 Dual-Model Architecture
Choose between a fast **Logistic Regression** baseline or a deep **Bidirectional LSTM** model — both trained on 6 toxicity categories with calibrated per-label thresholds.

</td>
<td width="50%">

### 📊 ~97% Mean ROC-AUC
Evaluated across 66,538 labeled blind test comments (`0.9685` LR / `0.9663` BiLSTM) with per-label F1-optimized decision thresholds.

</td>
</tr>
<tr>
<td width="50%">

### 🔬 Advanced NLP Features
Dual TF-IDF (word + character n-grams) with 110K features (50K word + 60K char) and pre-trained FastText 300D embeddings.

</td>
<td width="50%">

### 🚀 Production-Ready MLOps
Reproducible 6-stage DVC pipeline, fault-tolerant MLflow/DagsHub tracking, slim non-root Docker + Gunicorn serving on AWS EC2, and automated CI/CD.

</td>
</tr>
</table>

<br/>

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Data["📦 Data Layer"]
        A[(MongoDB)] -->|PyMongo Export| B[Data Ingestion]
        HF -->|Background Thread| A
    end

    subgraph Preprocessing["⚙️ Feature Engineering"]
        B --> C[Text Cleaning]
        C --> D["TF-IDF\n(50K Word + 60K Char)"]
        C --> E["Keras Tokenizer\n+ Padding"]
    end

    subgraph Models["🧠 Model Training"]
        D --> F["Logistic Regression\n(OneVsRest)"]
        E --> G["BiLSTM\n(FastText 300D)"]
    end

    subgraph Evaluation["📊 Evaluation"]
        F --> T1["LR Threshold\nTuning"] --> H[ROC-AUC / F1]
        G --> T2["BiLSTM Threshold\nTuning"] --> H
    end

    subgraph Deployment["🚀 Deployment"]
        H --> J[MLflow + DagsHub]
        H --> K["AWS EC2\n(Docker + Gunicorn + Flask)"]
        H --> HF["Hugging Face Spaces\n(Gradio + ZeroGPU)"]
    end

    style Data fill:#1e1b4b,stroke:#6366f1,color:#fff
    style Preprocessing fill:#172554,stroke:#3b82f6,color:#fff
    style Models fill:#14532d,stroke:#22c55e,color:#fff
    style Evaluation fill:#713f12,stroke:#eab308,color:#fff
    style Deployment fill:#7f1d1d,stroke:#ef4444,color:#fff
```

<br/>

## 🧠 Models

<details open>
<summary><b>📈 Model 1 — Logistic Regression (Baseline)</b></summary>

<br/>

| Component | Detail |
|:--|:--|
| **Feature Extraction** | `FeatureUnion` of Word TF-IDF + Character TF-IDF |
| **Word TF-IDF** | N-grams `(1, 2)` · 50,000 features · Sublinear TF |
| **Char TF-IDF** | N-grams `(3, 5)` · 60,000 features · Sublinear TF |
| **Classifier** | `OneVsRestClassifier(LogisticRegression)` |
| **Solver & Convergence** | SAGA · `C=0.5` · `max_iter=200` |
| **Total Features** | ~110,000 sparse dimensions |

</details>

<details open>
<summary><b>🧬 Model 2 — BiLSTM (Deep Learning)</b></summary>

<br/>

| Layer | Configuration |
|:--|:--|
| **Embedding** | FastText 300D (`wiki-news-300d-1M.vec`) · Vocab 20K · Non-trainable |
| **SpatialDropout1D** | Configured via `BiLSTMTraining.spatial_dropout` (`0.2`) |
| **Bidirectional LSTM** | 128 units · Return sequences · Dropout 0.2 |
| **GlobalMaxPool1D** | Temporal max pooling |
| **Dense** | 64 units · ReLU activation |
| **Dropout** | Rate: 0.3 |
| **Output** | 6 units · Sigmoid (multi-label) |
| **Optimizer** | Adam · LR: 0.001 |
| **Callbacks** | ReduceLROnPlateau · EarlyStopping on `val_auc` |

</details>

<br/>

## 📊 Performance Comparison

Metrics below reflect the current serialized evaluation outputs in `artifacts/model_evaluation/metrics.json` and `artifacts/bilstm_evaluation/metrics.json` (evaluated on 66,538 valid labeled test comments):

<div align="center">

| Category | LR ROC-AUC | BiLSTM ROC-AUC | LR F1 | BiLSTM F1 | LR Recall | BiLSTM Recall |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| 🔴 **Toxic** | 0.9431 | **0.9442** | **0.6275** | 0.6239 | 0.8189 | **0.8654** |
| 🟣 **Severe Toxic** | 0.9857 | **0.9889** | 0.3525 | **0.3881** | 0.6948 | **0.7629** |
| 🟠 **Obscene** | **0.9762** | 0.9746 | 0.6632 | **0.6656** | **0.7990** | 0.7946 |
| 🔵 **Threat** | **0.9919** | 0.9795 | **0.4851** | 0.2854 | 0.5024 | **0.6019** |
| 🟡 **Insult** | 0.9712 | **0.9716** | **0.6498** | 0.6360 | 0.7231 | **0.7555** |
| ⚫ **Identity Hate** | **0.9431** | 0.9393 | 0.5236 | **0.5537** | 0.5114 | **0.6250** |
| | | | | | | |
| 🏆 **Mean ROC-AUC** | **0.9685** | 0.9663 | — | — | — | — |

<br/>
<em>Note: Both pipelines share the exact `DataPreprocessing.test_size` (0.20) / `random_state` (42) split and per-label F1 threshold tuning (`max_iter=200` for LR), evaluated on 66,538 valid labeled blind test comments.</em>

</div>

<br/>

## 🔄 ML Pipeline

The project uses **DVC** (Data Version Control) for a fully reproducible, 6-stage pipeline:

```mermaid
flowchart TB
    S1["1️⃣ Data Ingestion\n<i>MongoDB → CSV</i>"]
    S2["2️⃣ Data Preprocessing\n<i>Clean + TF-IDF</i>"]
    S3["3️⃣ LR Training\n<i>OneVsRest SAGA + Thresholds</i>"]
    S4["4️⃣ LR Evaluation\n<i>ROC-AUC + F1 + MLflow</i>"]
    S5["5️⃣ BiLSTM Training\n<i>FastText + LSTM + Thresholds</i>"]
    S6["6️⃣ BiLSTM Evaluation\n<i>Threshold Tuning + MLflow</i>"]

    S1 --> S2
    S2 --> S3
    S3 --> S4
    S1 --> S5
    S5 --> S6

    style S1 fill:#312e81,stroke:#818cf8,color:#fff
    style S2 fill:#1e3a5f,stroke:#60a5fa,color:#fff
    style S3 fill:#14532d,stroke:#4ade80,color:#fff
    style S4 fill:#713f12,stroke:#fbbf24,color:#fff
    style S5 fill:#4c1d95,stroke:#a78bfa,color:#fff
    style S6 fill:#7f1d1d,stroke:#f87171,color:#fff
```

Run the full pipeline:
```bash
dvc repro
```

<br/>

## 🛠️ Tech Stack

<div align="center">

| Category | Technologies |
|:--|:--|
| **ML / DL** | Scikit-Learn · TensorFlow / Keras |
| **NLP** | TF-IDF (Word + Char N-grams) · FastText 300D Embeddings |
| **Data** | MongoDB · Pandas · NumPy · SciPy Sparse |
| **Web Serving** | Flask + Gunicorn (EC2/Docker) · Gradio + ZeroGPU (HF Spaces) |
| **MLOps** | DVC · MLflow · DagsHub |
| **Deployment & CI/CD** | AWS EC2 · Docker · GitHub Actions (flake8, pytest, Docker build, SSH CD) |
| **Monitoring** | Structured Logging · Non-Blocking Background MongoDB Logging (Gradio App) |

</div>

<br/>

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/vyash0048-bit/Toxic-Comment-Classifier.git
cd Toxic-Comment-Classifier
pip install -r requirements.txt
```

### 2. Set Environment Variables

```bash
# Create a .env file
MONGODB_URI=your_mongodb_connection_string
DATABASE_NAME=your_database
PREDICTION_COLLECTION=predictions
TRAIN_COLLECTION=train
TEST_COLLECTION=test
TEST_LABELS_COLLECTION=test_labels
MLFLOW_TRACKING_URI=https://dagshub.com/your_user/your_repo.mlflow
DAGSHUB_USER_TOKEN=your_token
```

### 3. Run the Pipeline

```bash
# Full DVC pipeline
dvc repro

# Or run directly
python main.py
```

### 4. Run Tests & Linting

```bash
flake8 . --exclude=.git,__pycache__,venv,.venv,Toxic-Comment-Classifier --count --select=E9,F63,F7,F82 --show-source --statistics
pytest -v
```

### 5. Launch the App

```bash
# Start the Flask web dashboard locally
python flask_app.py

# Or build & run with Docker + Gunicorn
docker build -t toxic-comment-classifier .
docker run -p 5000:5000 toxic-comment-classifier

# Or launch the Gradio interface
python app.py
```

### Flask API Endpoints
- `GET /` — Interactive web dashboard (`templates/index.html`)
- `GET /health` — Health check returning `{"status": "healthy", "models": [...]}`
- `GET /models` — Available model identifiers (`["lr", "bilstm"]`)
- `POST /predict` — Body: `{"text": "...", "model": "lr" | "bilstm"}`; returns `predictions` (probabilities), `thresholds`, `flagged` booleans, and `is_toxic`.

<br/>

## 📁 Project Structure

```
Toxic-Comment-Classifier/
├── 📄 app.py                    # Gradio web interface (HF Spaces + async MongoDB logging)
├── 📄 flask_app.py              # Flask REST API + dashboard (served via Gunicorn in Docker)
├── 📄 main.py                   # Full training pipeline runner
├── 📄 convert_tokenizer.py      # Exports Keras tokenizer to TF-free JSON config
├── 📄 Dockerfile                # Slim non-root Gunicorn container deployment
├── 📄 dvc.yaml                  # DVC pipeline definition
├── 📄 params.yaml               # Hyperparameters config
│
├── 📂 src/ToxicCommentClassifier/
│   ├── 📂 components/           # Core ML components
│   │   ├── data_ingestion.py        # MongoDB data extraction
│   │   ├── data_preprocessing.py    # Text cleaning + TF-IDF FeatureUnion
│   │   ├── model_training.py        # Logistic Regression + threshold tuning
│   │   ├── model_evaluation.py      # LR metrics + fault-tolerant MLflow
│   │   ├── bilstm_training.py       # BiLSTM + FastText + threshold tuning
│   │   └── bilstm_evaluation.py     # BiLSTM metrics + fault-tolerant MLflow
│   ├── 📂 pipeline/             # Pipeline orchestration
│   │   ├── prediction_pipeline.py   # Thread-safe lazy inference + SimpleTokenizer
│   │   └── stage_01..06_*.py        # Training stage runners
│   ├── 📂 config/               # Configuration management
│   ├── 📂 entity/               # Data classes & schemas
│   └── 📂 utils/                # YAML/JSON I/O, shared text_utils, MLflow helper
│
├── 📂 tests/                    # Automated pytest suite
├── 📂 artifacts/                # Model weights & processed data
├── 📂 assets/                   # Visual assets & demo media
├── 📂 config/                   # YAML configuration files
└── 📂 templates/                # Flask HTML dashboard
```

<br/>

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<br/>

<div align="center">

---

<p align="center">
  <img src="assets/footer_image.jpg" alt="Toxic Comment Classifier Footer Banner" width="800">
</p>

<p>
  <a href="https://github.com/vyash0048-bit">
    <img src="https://img.shields.io/badge/GitHub-vyash0048--bit-181717?style=flat-square&logo=github" />
  </a>
</p>

</div>
