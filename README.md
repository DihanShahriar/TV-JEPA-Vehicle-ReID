# TV-JEPA: Self-Supervised Video-Based Vehicle Re-Identification

**Title:** Self-Supervised Video-Based Vehicle Re-Identification Using a Custom JEPA World Model  
**GitHub:** https://github.com/DihanShahriar/TV-JEPA-Vehicle-ReID  
**Google Colab:** https://colab.research.google.com/drive/1xl3MHepwk3vFIQiEzTubXsSnVx2pHDkK?authuser=1

---

## Overview

This project builds a lightweight, self-supervised video-based vehicle re-identification (Re-ID) system. Given an uploaded traffic video, the pipeline decodes frames internally, detects and tracks vehicles with **YOLO + ByteTrack**, extracts spatiotemporal vehicle embeddings using a custom **Temporal Vehicle JEPA (TV-JEPA)** model, and retrieves the top matching vehicles from a stored tracklet database.

### Core Model Concepts (**TV-JEPA**)
1. **Spatiotemporal Tubelets:** While videos are decoded into frames internally during tracking, TV-JEPA automatically processes continuous tracklet volumes as 3D `(t, h, w)` spatiotemporal tubelets instead of manually selecting a fixed number of keyframes.
2. **Latent Dynamics Prediction:** Uses a Context Encoder, EMA Target Encoder, and Latent Predictor to predict masked/future tubelet representations in latent space without identity labels.

### Evaluated Models (Self-Supervised)
- **Custom TV-JEPA** (Spatiotemporal Tubelets + Latent Dynamics Prediction)
- **ResNet-50 + Temporal Pooling**
- **R3D-18**

Self-supervised training and model tuning use only the `train` split (`S01`, `S03`, `S04`) without identity labels. Quantitative benchmarking is performed on **CityFlowV2 / AICity22 Track 1** (`validation`: `S02` + `S05`, 482 disjoint vehicle IDs, completely excluded from training and tuning) with strict query/gallery separation using **Rank-1**, **Rank-5**, **mAP**, and **inference time**. Identity labels are used strictly for evaluation, and `test` (`S06`, unlabeled) is reserved for qualitative testing only.

---

## Project Structure

```text
Vehicle-ReID/
├── configs/
│   └── default.yaml              # Central hyperparameters, paths, and split config
├── data/
│   ├── raw/                      # Local CityFlow pointer (gitignored)
│   ├── processed/                # Extracted lightweight tracklet clips & manifests
│   └── database/                 # Stored gallery embeddings & metadata index
├── src/
│   ├── data/
│   │   └── inspect_cityflow.py   # Dataset verification & leakage check script
│   ├── detection/                # YOLO vehicle detection + ByteTrack tracking
│   ├── models/                   # TV-JEPA, ResNet-50 + Temporal Pooling, R3D-18
│   ├── training/                 # Self-supervised JEPA & baseline training loops
│   ├── evaluation/               # Rank-1, Rank-5, mAP, and latency benchmarking
│   └── retrieval/                # Gallery index & cosine similarity search
├── app/
│   └── streamlit_app.py          # Streamlit video upload & vehicle search UI
├── notebooks/                    # Google Colab T4 training/eval notebook
├── checkpoints/                  # Saved model checkpoints (gitignored)
├── results/                      # Verified metrics, inspection logs, and plots
├── tests/                        # Unit & integration tests
├── ROADMAP.md                    # 6-phase development plan
└── requirements.txt              # Python dependencies
```

---

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Inspect the CityFlow dataset and verify split isolation**
   ```bash
   python -m src.data.inspect_cityflow --data-root "E:/CityFlow dataset/AICity22_Track1_MTMC_Tracking"
   ```

3. **Follow the roadmap** in [ROADMAP.md](ROADMAP.md) for tracklet extraction, self-supervised training on Colab T4, benchmarking, and launching the Streamlit application.
