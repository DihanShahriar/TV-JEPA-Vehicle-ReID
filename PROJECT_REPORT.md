# Project Report: Self-Supervised Video-Based Vehicle Re-Identification Using TV-JEPA

**Author:** Dihan Shahriar  
**ID:** 2031839042  

**Project Title:** Self-Supervised Video-Based Vehicle Re-Identification Using a Custom JEPA World Model  
**Repository:** https://github.com/DihanShahriar/TV-JEPA-Vehicle-ReID  

---

## 1. What Is This Project? (In Simple Words)

Imagine a city has dozens of traffic cameras at different intersections. A car passes Camera A, and a few minutes later a car passes Camera B. **Vehicle Re-Identification (Re-ID)** asks: *Is this the same car?*

In this project:
1. A user uploads a traffic video.
2. The system automatically finds and follows every car in the video.
3. Our AI model converts each car's short video clip into a compact **256-number "fingerprint"** (embedding) that captures both **what the car looks like** and **how it moves/rotates over time**.
4. The system compares that fingerprint against a database of previously seen vehicles and shows the **top matching vehicles** with similarity scores.

**What makes this special ("Self-Supervised")?**  
Normally, training a Re-ID model requires humans to manually label thousands of cars across different cameras (*"Car #42 in Camera 1 is the same as Car #42 in Camera 5"*). Instead, our models **teach themselves** using unlabeled traffic videos—learning from raw vehicle motion and appearance without using any vehicle ID labels during training. Identity labels are used **only at the end** to test how accurate the models are.

---

## 2. How the System Works (Step-by-Step)

```text
Traffic Video (.avi / .mp4)
   │
   ▼  1. Decode frames internally + Detect & Track (YOLO + ByteTrack)
Continuous Vehicle Tracklets (cropped 128x128 sequences per vehicle)
   │
   ▼  2. AI Feature Extraction (TV-JEPA / ResNet-50+Pool / R3D-18)
256-D Vehicle Fingerprint (L2-normalized embedding)
   │
   ├──► Benchmark Evaluation (Rank-1, Rank-5, mAP on held-out Validation)
   └──► Database Search (Top-K matching vehicles + similarity scores in Streamlit)
```

1. **Detection & Tracking (`YOLO + ByteTrack`):**  
   Videos are decoded into frames internally. `YOLOv8n` detects vehicles (`car`, `motorcycle`, `bus`, `truck`) inside the road Region of Interest (`roi.jpg`), and `ByteTrack` links detections across frames into continuous per-vehicle clips (**tracklets**) saved as compact `.npz` bundles.
2. **Feature Extraction (3 Models Compared):**  
   Each model takes a vehicle tracklet `(3, T, 128, 128)` and outputs a `256`-D L2-normalized embedding.
3. **Evaluation & Retrieval:**  
   Embeddings are compared using **cosine similarity** to rank the closest matching vehicles from other cameras.

### How the Final Application Works (From Video Upload to Final Output)

1. **Upload a Traffic Video:** The user uploads a traffic video (`.mp4` or `.avi`) in the Streamlit web app.
2. **Automatic Vehicle Detection & Tracking:** `YOLOv8n` + `ByteTrack` scans the video, finds all vehicles, and groups each vehicle's movement into its own continuous tracklet clip.
3. **Select a Vehicle & Model:** The user picks one detected vehicle from the uploaded video and chooses one of the three models (`TV-JEPA`, `ResNet-50 + Temporal Pooling`, or `R3D-18`).
4. **Generate Vehicle Fingerprint:** The chosen model processes that vehicle's clip and generates its `256`-D embedding vector.
5. **Search the Stored Database:** The system compares the query vector against all previously stored vehicle embeddings in `data/database/` using cosine similarity.
6. **What the User Sees at the End:** The app displays the **Top-K (e.g., Top-5) matching vehicle clips** from previously stored videos—showing each match's **preview image / playable mini-clip**, **similarity score**, and **source camera/video and frame range** (e.g., `S02 / c007, frames 120–185`).

---

## 3. Dataset & Strict Data-Leakage Prevention

We use **CityFlowV2 (NVIDIA AI City Challenge 2022, Track 1)** (`65` traffic videos, `15.43 GB` raw).

| Split | Scenarios & Cameras | Raw Video Size | Extracted Tracklets | Processed Size | How It Is Used |
|---|---|---:|---:|---:|---|
| **`train`** | `S01`, `S03`, `S04` (`36` cams) | `3.05 GB` | `1,280` (`994` train / `286` ssl-val) | `1.16 GB` (`1,185.75 MB`) | **Self-supervised training only** (YOLO + ByteTrack; **0 ID labels used**) |
| **`validation`** | `S02`, `S05` (`23` cams) | `11.77 GB` | `1,936` (`467` query / `1,469` gallery) | `1.14 GB` (`1,165.33 MB`) | **Held-out Re-ID testing only** (completely excluded from training & tuning) |
| **`test`** | `S06` (`6` cams) | `0.61 GB` | Unlabeled | — | **Qualitative demo testing only** (no ground-truth labels exist) |

**Leakage Guards Built Into Code:**
- **Zero ID overlap:** `train` (`184` GT IDs) and `validation` (`482` GT IDs) share **`0` vehicles**.
- **Hard dataset guards:** Our training loader (`TrackletSSLDataset`) raises an error if any `validation` (`S02`, `S05`), `test` (`S06`), or `vehicle_id` label ever appears in training.
- **Query / Gallery separation:** In `validation`, every query (`467`) is strictly excluded from the gallery (`1,469`), and same-camera gallery matches are filtered out during ranking so models are tested strictly on **cross-camera** matching.

---

## 4. The Three Models Compared

All three models are trained self-supervised on the exact same `994` unlabeled `train` tracklets (`128x128` crops, `16`-frame continuous windows, `batch_size=16`, `grad_accum_steps=2`, FP16 mixed precision on Google Colab Tesla T4):

1. **Custom TV-JEPA (Temporal Vehicle JEPA)** — *Our Proposed Model*  
   - **Idea 1 (Spatiotemporal Tubelets):** Instead of manually picking keyframes, a 3D convolution automatically slices the vehicle clip into `(2, 16, 16)` 3D spatiotemporal blocks (**tubelets**).
   - **Idea 2 (Latent Dynamics Prediction):** A **Context Encoder** sees earlier/unmasked tubelets, and a **Latent Predictor** predicts the future/masked tubelets' representations produced by a slowly updated **EMA Target Encoder**—in abstract feature space rather than raw pixels.
   - **Why it is lightweight:** Only `7.16M` trainable parameters (`12.33M` total), using **`0.659 GB` VRAM** on T4.

2. **Baseline 1: ResNet-50 + Temporal Pooling**  
   - Processes each frame with a 2D `ResNet-50` (`24.69M` params), averages frame features over time, and trains with contrastive learning (`NT-Xent`) across two augmented sub-clips of the same tracklet.

3. **Baseline 2: R3D-18 (3D ResNet-18)**  
   - Processes the whole clip with 3D convolutions (`33.56M` params) and trains with the same `NT-Xent` contrastive objective.

---

## 5. Benchmarks & Current Results

### A. Measured Google Colab Tesla T4 Training Performance (`14.56 GB` VRAM, AMP FP16)

Measured on `200` real `train` tracklets and extrapolated to all `994` `ssl_train` tracklets:

| Model | Trainable Params | Peak T4 VRAM | Est. Time / Epoch (`994` tracklets) | Est. 30 Epochs | Training Status |
|---|---:|---:|---:|---:|---|
| **Custom TV-JEPA** | **`7.16M`** (`12.33M` total) | **`0.659 GB`** | **`44.24 s`** | **`22.12 min`** | **Completed 30 epochs** (`best_loss = 0.003015`) |
| **ResNet-50 + Temporal Pooling** | `24.69M` | `7.399 GB` | `65.72 s` | `32.86 min` | **Completed 30 epochs** |
| **R3D-18** | `33.56M` | `4.017 GB` | `66.39 s` | `33.19 min` | **Completed 30 epochs** |

**Key Efficiency Takeaway:** `TV-JEPA` uses **`11.2x` less GPU memory** than `ResNet-50 + Temporal Pooling` (`0.659 GB` vs `7.399 GB`) and **`6.1x` less** than `R3D-18`, while running **`~1.5x` faster** per epoch.

### B. Cross-Camera Re-ID Accuracy Benchmark (`validation`: `S02` + `S05`, `467` queries / `1,469` gallery, Tesla T4 GPU)

Measured on held-out `validation` tracklets with strict query/gallery separation and same-camera filtering (`exclude_same_camera = true`, `0` skipped queries):

| Model | Rank-1 (%) | Rank-5 (%) | Rank-10 (%) | mAP (%) | Inference Time (ms / tracklet) |
|---|---:|---:|---:|---:|---:|
| **Custom TV-JEPA** | `1.50%` | `3.43%` | `5.35%` | `1.51%` | **`25.17 ms`** |
| **ResNet-50 + Temporal Pooling** | **`5.35%`** | **`11.56%`** | **`16.70%`** | `3.09%` | `28.92 ms` |
| **R3D-18** | `2.14%` | `6.42%` | `12.63%` | **`3.34%`** | `28.03 ms` |

### C. Simple Analysis of the Results (For Discussion & Future Improvement)
1. **All models learned above random chance without any ID labels:** Random matching on `1,469` gallery tracklets (~`3` matches per vehicle) is ~`0.2%` Rank-1. All three self-supervised models beat random guessing by **7× to 26×** using zero identity labels during training.
2. **Why `ResNet-50 + Temporal Pooling` scored highest on Rank-1 (`5.35%`) and `R3D-18` highest on mAP (`3.34%`):**
   - `ResNet-50` started with **ImageNet-1K pretrained weights**, giving it strong visual appearance filters out of the box, and both `ResNet-50` and `R3D-18` used **instance-level contrastive loss (`NT-Xent`)**, which explicitly pushes different cars apart in embedding space.
3. **Why `TV-JEPA` was fastest & lightest (`25.17 ms/tracklet`, `0.659 GB` VRAM) and why its Rank-1 was `1.50%`:**
   - `TV-JEPA` trained **from scratch** on only `994` tracklets using local tubelet latent prediction, and its inference pooling/projection head (`pool_attn` + `embed_head`) was not directly supervised by the JEPA tubelet loss during training.
   - **Clear next improvement:** Adding direct mean-pooling over the trained `target_encoder` tubelets (bypassing the untrained projection head) or adding an auxiliary tracklet-level contrastive loss on top of `TV-JEPA` would directly align `TV-JEPA`'s global embedding space for cross-camera retrieval.

---

## 6. Project Status & Next Steps

- **Completed:** Dataset inspection & leakage checks, YOLO + ByteTrack extraction (`train` & `validation`), all 3 model architectures, 30-epoch self-supervised training on Colab T4, and Phase 5 cross-camera benchmarking.
- **Remaining:**
  1. Build **Phase 6**: Vehicle embedding database + **Streamlit** web app for uploading a traffic video and viewing Top-K matching vehicles with similarity scores.
