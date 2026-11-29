# Development Roadmap — TV-JEPA Vehicle Re-ID

**Project:** Self-Supervised Video-Based Vehicle Re-Identification Using a Custom JEPA World Model  
**Repository:** https://github.com/DihanShahriar/TV-JEPA-Vehicle-ReID  
**Colab Notebook:** https://colab.research.google.com/drive/1xl3MHepwk3vFIQiEzTubXsSnVx2pHDkK?authuser=1

---

## 0. Verified Dataset Findings (CityFlowV2 / AICity22 Track 1)

Inspected at `E:\CityFlow dataset\AICity22_Track1_MTMC_Tracking`:

| Split | Scenarios | Cameras | Videos (`vdo.avi`) | Raw Size | GT Tracklets | Unique Vehicle IDs | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `train` | `S01` (5), `S03` (6), `S04` (25) | 36 | 36 | 3.05 GB | 808 | 184 | `gt/gt.txt` present; **labels NOT used for training** |
| `validation` | `S02` (4), `S05` (19) | 23 | 23 | 11.77 GB | 2,229 | 482 | `gt/gt.txt` present; **completely excluded from training & tuning; Re-ID eval only** |
| `test` | `S06` (6) | 6 | 6 | 0.61 GB | N/A | N/A | No GT labels; **qualitative testing only** |
| **Total** | **6 scenarios** | **46 physical / 65 videos** | **65** | **15.43 GB** | **3,037** | **666 (disjoint)** | 10 FPS (except `S03/c015` at 8 FPS) |

### Key Leakage & Storage Insights
1. **Zero identity overlap:** `train` (184 IDs) and `validation` (482 IDs) have **0 shared vehicle IDs**.
2. **Strict validation exclusion (`S02`, `S05`):** Camera IDs `c010` and `c016`–`c036` appear in both `train` (`S03`/`S04`) and `validation` (`S05`) at different recording windows. To eliminate spatial/background shortcut leakage and optimistic tuning bias, `validation` (`S02`, `S05`) is **completely excluded** from all self-supervised training, checkpoint selection, and hyperparameter/model tuning. Any SSL validation or tuning uses an internal split within `train` (`S01`, `S03`, `S04`) only.
3. **GT covers multi-camera vehicles only:** `gt/gt.txt` annotates vehicles passing through $\ge 2$ cameras. Running **YOLO + ByteTrack** on `train` videos naturally yields both annotated and single-camera vehicles as **unlabeled tracklets** for richer self-supervised learning.
4. **Google Drive / Colab T4 constraint (provisional processed sizing):** Raw `vdo.avi` files total **15.43 GB**, which strains free 15 GB Google Drive storage. Decoding videos internally and saving compact cropped vehicle tracklets (plus JSON manifests) is expected to reduce the working dataset footprint significantly, though the **final processed dataset size is provisional** and will be measured empirically after Phase 2 tracklet extraction.

---

## 1. Phase 1 — Dataset Inspection, Structure & Roadmap (Current)
- [x] Inspect `AICity22_Track1_MTMC_Tracking` videos, `gt/gt.txt`, `det/`, `mtsc/`, `roi.jpg`, `cam_framenum`, and ID overlap.
- [x] Scaffold lightweight repository layout (`configs/`, `src/`, `app/`, `notebooks/`, `checkpoints/`, `results/`, `tests/`).
- [x] Implement reproducible `src/data/inspect_cityflow.py` and verify output in `results/dataset_inspection.json`.
- [ ] Sync initial scaffold to GitHub (`TV-JEPA-Vehicle-ReID`).

## 2. Phase 2 — Vehicle Detection & Tracking Pipeline (YOLO + ByteTrack)
- [x] Implement `src/detection/detector_tracker.py`:
  - Decode input videos into frame sequences internally for detection and tracking without requiring manual frame/keyframe selection.
  - Lightweight YOLO (`yolov8n.pt`) restricted to vehicle COCO classes (`car`, `motorcycle`, `bus`, `truck`).
  - Optional `roi.jpg` masking for CityFlow cameras (and full-frame support for arbitrary user-uploaded videos).
  - ByteTrack association (`ultralytics` ByteTrack / `lapx`) producing continuous per-tracklet bounding-box trajectories.
- [x] Implement `src/data/extract_tracklets.py`:
  - **Training set (`S01`, `S03`, `S04`):** Extract unlabeled continuous vehicle tracklets using YOLO + ByteTrack (no `gt.txt` IDs touched). Split internally into `ssl_train` and `ssl_val` by camera/scenario to monitor SSL loss and tune hyperparameters without touching `validation`.
  - **Validation set (`S02`, `S05`):** Extract evaluation tracklets with `gt/gt.txt` identity + camera metadata (completely held out from training and tuning), and organize explicit disjoint query and gallery partitions for benchmarking.
  - **Test set (`S06`):** Keep raw/tracked clips strictly for qualitative testing only (no ground-truth labels).
  - Save compact tracklet crops + `manifest.json` ready to upload to Google Drive and log the actual measured processed size.

## 3. Phase 3 — Custom Model (**TV-JEPA**: Temporal Vehicle JEPA) & Baselines
All models output L2-normalized `256`-D vehicle tracklet embeddings and are trained strictly self-supervised on `train` tracklets (no identity labels, no `validation` data):

1. [x] **Custom TV-JEPA (`src/models/tv_jepa.py`)**
   - **Spatiotemporal Tubelet Tokenizer:** Videos are decoded into frames internally during tracking, and TV-JEPA processes the resulting continuous `(B, 3, T, H, W)` spatiotemporal tracklet volume automatically using a 3D convolution (`Conv3d`) into non-overlapping `(t, h, w)` (e.g., `(2, 16, 16)`) spatiotemporal tubelets with 3D positional embeddings—rather than manually selecting a fixed number of keyframes. Variable-length tracklets are handled cleanly via tubelet-grid windowing/padding with attention masking.
   - **Context Encoder ($f_\theta$):** Lightweight Transformer encoder processing **visible context tubelets** (past temporal steps + unmasked spatial tubelets).
   - **Target Encoder ($f_{\bar{\theta}}$):** Stop-gradient **Exponential Moving Average (EMA)** copy of $f_\theta$ encoding the full clip to produce latent targets without representation collapse.
   - **Latent Dynamics Predictor ($g_\phi$):** Lightweight Transformer predictor conditioned on context latents + learnable mask/query tokens with target spatiotemporal positions, predicting the target encoder's latent representations for **masked and future tubelets** (learning appearance + temporal motion/viewpoint dynamics).
   - **Self-Supervised JEPA Loss:** Smooth L1 / cosine distance in latent space over masked/future target tubelets + optional variance-covariance regularization (VICReg-style) to guarantee collapse prevention.
   - **Vehicle Embedding Generation:** At inference, pass all tracklet tubelets through the EMA target encoder (or context encoder without masking) and apply attention/mean pooling + projection + L2 normalization.
2. [x] **Baseline 1: ResNet-50 + Temporal Pooling (`src/models/resnet_temporal.py`)**
   - ResNet-50 frame encoder + temporal mean pooling + projection head, trained self-supervised via temporal-view contrastive / BYOL-style objective across distinct sub-clips of the same unlabeled tracklet.
3. [x] **Baseline 2: R3D-18 (`src/models/r3d18_ssl.py`)**
   - Torchvision 3D ResNet-18 (`r3d_18`) trained self-supervised on spatiotemporal tracklet sub-clips using the same SSL pair augmentation protocol for fair comparison.

## 4. Phase 4 — Training Pipeline & Colab T4 Optimization
- [x] Implement `src/training/trainer.py`, `src/training/dataset.py`, & `src/training/ssl_losses.py`:
  - Mixed precision (`torch.cuda.amp`), gradient clipping, cosine LR + warmup, EMA momentum schedule.
  - Periodic checkpointing to local/Google Drive (`checkpoints/<model_name>/best.pt`, `last.pt`).
  - Save real training loss curves to `results/training_history_<model>.json`.
- [x] Build `notebooks/tv_jepa_colab.ipynb` & `src/training/benchmark_gpu.py` linked with Google Drive for one-click T4 benchmarking, training & evaluation.

## 5. Phase 5 — Evaluation & Fair 3-Model Benchmark
- [x] Implement `src/evaluation/metrics.py` & `src/evaluation/benchmark.py`:
  - **Strict Query / Gallery Separation on `validation` (`S02` + `S05`, 482 IDs):** Partition evaluation tracklets into explicit, disjoint **Query** and **Gallery** sets (never mixing `train` or `test`, and ensuring no query tracklet appears in the gallery). For each query tracklet from camera $c$, rank only gallery tracklets from different cameras ($c' \neq c$) by cosine similarity so same-camera tracklets are excluded.
  - Report **Rank-1**, **Rank-5**, **mAP**, parameter count, and **inference time (ms / tracklet)** with GPU warmup & synchronization.
  - Save verified results to `results/benchmark_results.json` and comparison charts (never fabricated).
  - Run ablation study using `train` internal splits (`ssl_train`/`ssl_val`) or post-freeze benchmark diagnostics (e.g., future-dynamics prediction vs spatial-only masking, tubelet size, spatiotemporal windowing) without tuning on `validation` labels.
  - Keep `S06` strictly for **qualitative testing only** (no Rank-1 / Rank-5 / mAP claims on `S06` since it lacks ground-truth labels).

## 6. Phase 6 — Gallery Database & Streamlit Application
- Implement `src/retrieval/database.py`:
  - Build and persist a lightweight searchable gallery (`embeddings.npy` + `metadata.json` + representative thumbnails/clips) from stored traffic videos (supporting both the `validation` gallery for verified retrieval demos and `test/S06` for qualitative unseen-video testing).
- Implement `app/streamlit_app.py`:
  - Upload a traffic video (`.mp4` / `.avi`).
  - Run YOLO + ByteTrack to detect and track vehicles in the uploaded video.
  - Select a detected vehicle tracklet (with preview crop/frame count) and model (`TV-JEPA`, `ResNet-50 + Temporal Pooling`, or `R3D-18`).
  - Compute vehicle embedding, query the database, and display Top-K matching vehicle tracklets with cosine similarity scores, source camera/video metadata, and inference time.
- Add unit tests in `tests/` covering tubelet shapes, JEPA forward/EMA updates, leakage checks, evaluation metrics (synthetic sanity tests), and retrieval ranking.
