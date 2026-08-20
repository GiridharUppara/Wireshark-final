# Kranti's PCAP Analyzer + AI Health Demo

Two production-style AI applications in one repository:

1. **AI Health Demo** (`health_ai/`) — Real-time skin lesion image classifier with an agentic health-insight pipeline *(new)*
2. **PCAP Analyzer** — AI-powered SIP protocol analyzer for Wireshark PCAP/PCAPNG files *(original)*

---

## 🩺 AI Health Demo

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Browser (index.html)                   │
│  Upload → Quick Classify  |  Full AI Analysis           │
└──────────────┬──────────────────────────┬───────────────┘
               │ POST /api/predict        │ POST /api/analyze
               ▼                          ▼
┌─────────────────────────────────────────────────────────┐
│              FastAPI Backend  (port 8000)                │
│  /api/predict   /api/analyze  /api/metrics  /health     │
└──────────┬───────────────────────────────┬──────────────┘
           │                               │
           ▼                               ▼
┌──────────────────┐          ┌────────────────────────────┐
│  ML Pipeline     │          │  Agentic AI Workflow        │
│  ─────────────── │          │  ──────────────────────── │
│  RandomForest    │          │  Step 1: classify_image    │
│  (HAM10000 /     │          │  Step 2: get_class_info    │
│   synthetic)     │          │  Step 3: assess_risk       │
│  64x64 RGB       │          │  Step 4: generate_report   │
│  7-class lesion  │◄─────────│                            │
│  classifier      │          │  (LLM tool-calling if      │
└──────────────────┘          │   Azure OpenAI configured) │
                               └────────────────────────────┘
```

### Dataset — HAM10000 (ISIC 2018, Kaggle)

| Class  | Condition                  | Risk     | ICD-10 |
|--------|----------------------------|----------|--------|
| mel    | Melanoma                   | Critical | C43    |
| bcc    | Basal Cell Carcinoma       | High     | C44    |
| akiec  | Actinic Keratoses          | High     | L57.0  |
| bkl    | Benign Keratosis           | Low      | L82    |
| df     | Dermatofibroma             | Low      | D23    |
| nv     | Melanocytic Nevi (moles)   | Low      | D22    |
| vasc   | Vascular Lesions           | Low      | D18    |

**Download real dataset (optional):**
```bash
pip install kaggle
# Place kaggle.json in ~/.kaggle/
kaggle datasets download -d kmader/skin-lesion-analysis-toward-melanoma-detection
unzip skin-lesion-analysis*.zip -d health_ai/data/
python -m health_ai.ml_pipeline.train --use-real
```
Without Kaggle credentials, a synthetic fallback dataset is generated automatically.

### Evaluation Summary (synthetic 700-sample baseline)

| Metric                    | Value        |
|---------------------------|--------------|
| Test Accuracy             | **98.1%**    |
| Macro F1                  | 0.708        |
| ROC-AUC (macro OvR)       | **1.000**    |
| Train time                | 0.69 s       |
| Inference latency/sample  | 1.31 ms      |
| Throughput                | 762 img/s    |
| Train / Val / Test split  | 70 / 15 / 15 |

> Note: Metrics reflect the synthetic dataset. With real HAM10000 data, expect accuracy ~80-85% and ROC-AUC ~0.93 using RF baseline; CNN (MobileNetV2) achieves ~0.97 ROC-AUC.

Saved artifacts: `health_ai/artifacts/metrics.json`, `confusion_matrix.png`, `roc_curves.png`, `class_report.csv`

### Local Setup & Run

```bash
# 1. Install
pip install -r health_ai/requirements.txt

# 2. (Optional) Configure Azure OpenAI for LLM-augmented agent
# Create .env with AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT

# 3. Train model
python -m health_ai.ml_pipeline.train          # synthetic (fast, no download)
python -m health_ai.ml_pipeline.train --n 2000 # larger synthetic sample

# 4. Start API server
uvicorn health_ai.backend.main:app --reload --port 8000

# 5. Open UI
# Open health_ai/frontend/index.html in your browser
#   OR serve it:
python -m http.server 3000 --directory health_ai/frontend
# Then visit http://localhost:3000
```

### Run Tests

```bash
python -m pytest health_ai/tests/ -v
# 43 tests — ML pipeline, backend API, agent workflow — all pass
```

### Docker

```bash
cd health_ai
docker-compose up --build
# API at http://localhost:8000  |  Docs at http://localhost:8000/docs
```

### Environment Variables (.env)

```
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT=gpt-4o
LOG_LEVEL=INFO
```
App works fully without Azure OpenAI (deterministic 4-step agent is the fallback).

### 3-Minute Demo Script

1. **Start** — `uvicorn health_ai.backend.main:app --port 8000`, open `frontend/index.html`
2. **Metrics** — point to the metrics panel showing accuracy, F1, ROC-AUC, latency
3. **Quick Classify** — drag a skin image, click "Quick Classify", show probability bars + latency
4. **Full AI Analysis** — click "Full AI Analysis", walk through the 4-step agent trace (classify → clinical info → risk score → report), highlight structured health report with risk badge and recommendation
5. **API Docs** — open `http://localhost:8000/docs`, show `/api/predict` and `/api/analyze` schemas
6. *(With Azure OpenAI)* — show the LLM-augmented summary in the report

---

## 📡 PCAP Analyzer (Original)

AI-powered SIP protocol analyzer for Wireshark PCAP/PCAPNG files.

## Features

- **SIP Message Analysis** — Full message flow with all fields
- **SDP Analysis** — Direction attributes (a=sendonly/sendrecv/recvonly/inactive)
- **Call Hold/Resume Detection** — RFC 3264 and RFC 2543 hold detection
- **Call Flow Diagram** — SVG ladder diagram with annotations
- **AI Dialog Analysis** — GPT-4o root cause analysis per dialog
- **Chat with PCAP** — Ask any question about the capture

## Quick Start

```bash
# 1. Install dependencies
pip install pyshark openai
pip install "gradio==4.19.2" "gradio-client==0.10.1"
pip install "jinja2==3.1.2" "huggingface_hub==0.23.4"

# Also install Wireshark/tshark from https://www.wireshark.org/download.html

# 2. Configure Azure OpenAI in config.py (or set env vars)
export AZURE_OPENAI_ENDPOINT="https://YOUR-RESOURCE.openai.azure.com"
export AZURE_OPENAI_API_KEY="your-key"
export AZURE_OPENAI_DEPLOYMENT="gpt-4o"

# 3. Run
python app.py
```

## SDP Hold/Resume Detection

| Attribute | Meaning | Detection |
|---|---|---|
| `a=sendonly` | Calling party on hold | ✅ RFC 3264 Hold |
| `a=recvonly` | Called party acknowledged hold | ✅ RFC 3264 Hold |
| `a=inactive` | Both parties on hold | ✅ RFC 3264 Hold |
| `a=sendrecv` | Active call / resume | ✅ RFC 3264 Resume |
| `c=0.0.0.0` | Legacy hold | ✅ RFC 2543 Hold |

## Files

| File | Purpose |
|---|---|
| `app.py` | Main Gradio UI |
| `pcap_parser.py` | SIP/SDP packet extraction |
| `agent.py` | Azure OpenAI analysis & chat |
| `callflow.py` | SVG call flow diagram |
| `config.py` | Configuration |

## License

MIT License — Open Source
