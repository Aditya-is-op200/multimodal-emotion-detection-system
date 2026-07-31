# Multimodal Mental State Classification (Text + Audio + Video Fusion)

A multimodal machine learning pipeline that classifies a subject into one of three
mental-state categories — **Depression**, **Anxiety**, or **Stress** — by combining
signals from three separate modalities:

- **Text** (interview/transcript data) → TF-IDF + Logistic Regression
- **Audio** (voice recordings) → Handcrafted acoustic features + Random Forest
- **Video** (facial Action Units + head pose) → Bi-directional LSTM (deep learning)

The three modality-specific models are trained independently, and their prediction
probabilities are combined using **weighted late fusion** to produce a single final
prediction per client.

This project was built and run entirely on **Google Colab**, with all data and
model artifacts stored on **Google Drive**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Team](#team)
3. [Problem Statement](#problem-statement)
4. [Dataset](#dataset)
5. [Google Drive Folder Structure](#google-drive-folder-structure)
6. [Pipeline Architecture](#pipeline-architecture)
7. [Environment & Setup (Colab)](#environment--setup-colab)
8. [Detailed Walkthrough](#detailed-walkthrough)
   - [Stage 1 — Text Pipeline](#stage-1--text-pipeline)
   - [Stage 2 — Audio Pipeline](#stage-2--audio-pipeline)
   - [Stage 3 — Video Pipeline](#stage-3--video-pipeline)
   - [Stage 4 — Fusion](#stage-4--fusion)
9. [Models & Hyperparameters](#models--hyperparameters)
10. [Evaluation](#evaluation)
11. [Saved Artifacts](#saved-artifacts)
12. [Requirements](#requirements)
13. [How to Run](#how-to-run)
14. [Known Limitations](#known-limitations)
15. [Future Work](#future-work)
16. [Acknowledgments](#acknowledgments)

---

## Project Overview

Mental health conditions like depression, anxiety, and stress often manifest
simultaneously through **what a person says** (language/text), **how they say it**
(vocal tone, pitch, energy), and **how they look while saying it** (facial
expressions, head movement). This project builds a proof-of-concept multimodal
classifier that leverages all three channels and fuses their predictions to
produce a more holistic mental-state estimate than any single modality alone.

The pipeline is organized into four major stages, run sequentially in a single
Colab notebook:

```
Text Data ───► Text Model (TF-IDF + Logistic Regression) ───┐
Audio Data ──► Audio Model (Acoustic Features + Random Forest) ─┼──► Weighted Fusion ──► Final Label
Video Data ──► Video Model (AU + Pose + Bi-LSTM) ─────────────┘
```

---

## Team

> _Fill in your group's details here._

| Name | Roll No. / ID | Contribution |
|------|----------------|---------------|
| Member 1 | — | Text pipeline (cleaning, labeling, TF-IDF, Logistic Regression) |
| Member 2 | — | Audio pipeline (feature extraction, Random Forest) |
| Member 3 | — | Video pipeline (AU/pose processing, Bi-LSTM) |
| Member 4 | — | Fusion logic, evaluation, visualization, documentation |

**Course / Subject:** _(fill in)_
**Instructor:** _(fill in)_
**Submission Date:** _(fill in)_

---

## Problem Statement

Given interview/session data for a set of clients (identified by `client_id`),
each available in three parallel modalities — raw text transcripts, audio
recordings, and facial/head-pose video features — predict which of three mental
states best characterizes the client:

- **Depression**
- **Anxiety**
- **Stress**

Rather than relying on a single modality, the project builds one classifier per
modality and combines their outputs to produce a final, fused prediction.

---

## Dataset

- Input file: `text_dataset.csv` containing at minimum a `client_id` column and a
  `raw_text` column (free-text transcript per client).
- Audio recordings: one `.wav` file per client, named `<client_id>_AUDIO.wav`.
- Video features: one folder per client (e.g. `300_P/`) containing OpenFace-style
  output files:
  - `<id>_CLNF_AUs.txt` — Facial Action Unit intensities/presence
  - `<id>_CLNF_pose.txt` — Head pose (translation `Tx,Ty,Tz` and rotation
    `Rx,Ry,Rz`)

> **Note:** The folder/file naming convention (`<id>_P`, `_CLNF_AUs.txt`,
> `_CLNF_pose.txt`) follows the structure popularized by the **DAIC-WOZ**-style
> clinical interview corpora. If your dataset comes from a different source,
> adjust the file-matching logic in the video-loading step accordingly.

Labels (`depression` / `anxiety` / `stress`) are **not provided directly** in the
raw dataset — they are auto-generated from the text using a keyword-matching
heuristic (see [Stage 1](#stage-1--text-pipeline)), and then propagated to the
audio and video modalities via the shared `client_id`.

---

## Google Drive Folder Structure

The notebook expects the following structure inside `MyDrive`:

```
MyDrive/
├── text_dataset.csv                # client_id, raw_text, ...
├── all_audio/
│   ├── 300_AUDIO.wav
│   ├── 301_AUDIO.wav
│   └── ...
├── VIDEO CLEAN/
│   ├── 300_P/
│   │   ├── 300_CLNF_AUs.txt
│   │   └── 300_CLNF_pose.txt
│   ├── 301_P/
│   │   ├── 301_CLNF_AUs.txt
│   │   └── 301_CLNF_pose.txt
│   └── ...
├── text_model.pkl                  # generated
├── tfidf_vectorizer.pkl            # generated
├── audio_model (in-memory / not persisted by default)
└── video_model.pth                 # generated
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         TEXT PIPELINE                            │
│  CSV load → Clean text → Auto-label (keyword scoring) → EDA      │
│  → Class balancing (resample) → TF-IDF vectorize                 │
│  → GridSearchCV(Logistic Regression) → Evaluate → Save .pkl      │
└─────────────────────────────────────────────────────────────────┘
                              │  (labels propagate via client_id)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        AUDIO PIPELINE                            │
│  Load .wav per client → Sliding-window segmentation (5s/2s hop)  │
│  → Silence filtering → MFCC + ΔMFCC + Chroma + Mel features      │
│  → Label Encoding → StandardScaler → GridSearchCV(RandomForest)  │
│  → Evaluate                                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        VIDEO PIPELINE                            │
│  Load AU + Pose txt per client → Clean/merge → Segment           │
│  (900-frame windows / 450-frame stride) → Normalize per segment  │
│  → Label Encoding → Torch Dataset/DataLoader                     │
│  → Bi-LSTM (128 hidden units, bidirectional) → Train 25 epochs   │
│  → Evaluate → Save .pth                                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       FUSION (Late Fusion)                       │
│  Get predict_proba() from Text & Audio models                    │
│  Get softmax() output from Video model                           │
│  Weighted sum:  0.3·Text + 0.5·Audio + 0.2·Video                 │
│  → argmax → Final Predicted Label → Evaluate → Confusion Matrix  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Environment & Setup (Colab)

The notebook is designed to run top-to-bottom in **Google Colab**.

```python
from google.colab import drive
drive.mount('/content/drive')
```

Key libraries used throughout the notebook:

| Purpose | Library |
|---|---|
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Text preprocessing | `re`, `sklearn.feature_extraction.text` |
| Classical ML | `scikit-learn` (LogisticRegression, RandomForestClassifier, TfidfVectorizer, GridSearchCV, LabelEncoder, StandardScaler) |
| Audio feature extraction | `librosa` |
| Deep learning (video) | `torch` (PyTorch) |
| Model persistence | `joblib` (text), `torch.save` (video) |

All of these come pre-installed on Colab except `librosa`, which may need:

```python
!pip install librosa
```

---

## Detailed Walkthrough

### Stage 1 — Text Pipeline

**1.1 Load Data**
Reads `text_dataset.csv` from Drive into a pandas DataFrame; inspects shape,
dtypes, and null counts via `df.head()` / `df.info()`.

**1.2 Cleaning (`clean_text`)**
For each `raw_text` entry:
- Lowercases the text
- Strips URLs (`http\S+`)
- Removes all non-alphabetic characters (`[^a-z\s]`)
- Tokenizes on whitespace
- Removes English stop words using `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`
- Rejoins tokens into a cleaned string, stored in `df['clean_text']`

**1.3 Auto-Labeling (`auto_label`)**
Since no ground-truth label exists in the raw data, a rule-based heuristic assigns
one of three labels per client using small keyword lists:

| Label | Keywords |
|---|---|
| `depression` | sad, hopeless, tired, worthless |
| `anxiety` | nervous, panic, anxious, fear |
| `stress` | pressure, overwhelmed, deadline |

For each cleaned text, the count of matches against each keyword list is
computed; the label with the highest count wins. If all three counts are `0`
(no keyword found), the text defaults to `'stress'`.

**1.4 Exploratory Data Analysis (EDA)**
- Count plot of class distribution (before balancing)
- Pie chart of class percentage
- Histogram of text length (word count) distribution
- Bar chart of the top 20 most frequent words across the corpus

**1.5 Class Balancing**
Since keyword-based labeling typically produces an imbalanced class split, each
class is **upsampled with replacement** (`sklearn.utils.resample`) to match the
size of the largest class, then shuffled together into `df_balanced`. A new
count plot confirms the post-balancing distribution.

**1.6 Client Alignment**
`df_balanced` is sorted by `client_id` so that downstream audio/video steps can
reliably look up each client's assigned label.

**1.7 Train/Test Split**
80/20 stratified split on the balanced text data (`train_test_split`,
`stratify=y`).

**1.8 Feature Extraction — TF-IDF**
```python
TfidfVectorizer(max_features=8000, ngram_range=(1,2), min_df=2, max_df=0.9)
```
Captures unigrams and bigrams, capped at 8,000 features, filtering very rare
and very common terms.

**1.9 Model Training**
`LogisticRegression` tuned via `GridSearchCV` (5-fold CV, `f1_macro` scoring)
over:
```python
param_grid = {'C': [0.5, 1, 2, 5], 'solver': ['lbfgs']}
```

**1.10 Evaluation**
Training & testing accuracy, full `classification_report`, and a labeled
confusion matrix heatmap (`anxiety`, `depression`, `stress`).

**1.11 Persistence**
Both the trained model and the fitted `TfidfVectorizer` are saved to Drive with
`joblib.dump()` as `text_model.pkl` and `tfidf_vectorizer.pkl`.

---

### Stage 2 — Audio Pipeline

**2.1 Client Alignment**
Re-sorts the (now-labeled) DataFrame by `client_id` to keep audio processing in
sync with the text-derived labels.

**2.2 Feature Extraction (`extract_features_segments`)**
For each client's `.wav` file:
- Loads audio at 22,050 Hz using `librosa.load`
- Slides a **5-second window** across the signal with a **2-second step**
  (i.e. overlapping windows)
- Skips near-silent segments (mean absolute amplitude < 0.01)
- For each remaining segment, computes:
  - 40-coefficient **MFCCs** (mean over time)
  - **Delta-MFCCs** (first derivative, mean over time)
  - MFCC **standard deviation** over time
  - **Chroma STFT** (mean over time)
  - **Mel spectrogram** (mean over time)
- Concatenates all of the above into a single feature vector per segment

**2.3 Dataset Assembly**
Iterates over every `client_id`, loads `<id>_AUDIO.wav`, extracts all
segment-level feature vectors, and repeats the client's text-derived label for
every segment produced. Missing/failing files are logged and skipped.

**2.4 EDA**
- Class distribution count plot (segment-level)
- Flattened feature-value histogram
- Feature correlation heatmap

**2.5 Label Encoding**
`LabelEncoder` maps string labels (`anxiety`/`depression`/`stress`) to integer
classes.

**2.6 Train/Test Split & Scaling**
80/20 stratified split, followed by `StandardScaler` fit on the training set
and applied to both splits.

**2.7 Model Training**
`RandomForestClassifier` tuned via `GridSearchCV` (5-fold CV, `f1_macro`) over:
```python
param_grid = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
```
Class weights are additionally computed with
`sklearn.utils.class_weight.compute_class_weight('balanced', ...)` and printed
for reference.

**2.8 Evaluation**
Training/testing accuracy, `classification_report`, and confusion matrix
heatmap.

---

### Stage 3 — Video Pipeline

**3.1 Client Alignment**
Sorts by `client_id` and ensures IDs are integers for matching against folder
names.

**3.2 Loading & Cleaning (`load_and_clean_client`)**
For each client folder inside `VIDEO CLEAN/`:
- Locates the `*_CLNF_AUs.txt` and `*_CLNF_pose.txt` files
- From the AU file, keeps only columns ending in `_r` (AU **regression/intensity**
  values, as opposed to `_c` presence/classification columns)
- From the pose file, keeps translation (`Tx, Ty, Tz`) and rotation
  (`Rx, Ry, Rz`) columns
- Concatenates AU + pose into one per-frame feature table
- Replaces invalid tokens (`-1.#IND`, `1.#IND`, `'NaN'`, `'nan'`) with `NaN`,
  coerces everything numeric, and fills remaining `NaN`s with `0`

**3.3 Dataset Assembly**
Builds a dictionary `all_data[folder] = feature_matrix` for every valid client
folder.

**3.4 EDA**
- Histogram of per-client frame-length distribution
- Flattened feature-value histogram (sampled 30,000 rows for speed)
- Full feature correlation heatmap

**3.5 Scaling**
A single `StandardScaler` is fit across **all** clients' frames combined, then
applied per-client to produce `normalized_data`.

**3.6 Segmentation**
Each client's frame sequence is split into overlapping windows:
- **Window size:** 900 frames
- **Step size:** 450 frames (50% overlap)

Each window is additionally re-normalized (segment-level mean/std), matched to
its client's text-derived label, and appended to `X_video` / `y_video`.

**3.7 Label Encoding, Split & Tensors**
- `LabelEncoder` for string → integer labels
- 80/20 stratified split
- Conversion to `torch.float32` (features) / `torch.long` (labels) tensors
- Wrapped in a custom `VideoDataset` (`torch.utils.data.Dataset`) and served via
  `DataLoader` (`batch_size=16`, training set shuffled)

**3.8 Model — `VideoBiLSTM`**
```python
class VideoBiLSTM(nn.Module):
    def __init__(self, input_size=20, hidden_size=128):
        self.lstm = nn.LSTM(input_size, hidden_size,
                             batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, 3)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = torch.mean(out, dim=1)   # mean-pool over the time dimension
        return self.fc(out)
```
- Bidirectional single-layer LSTM, 128 hidden units per direction
- Output is mean-pooled across the time axis, then passed through a linear
  layer to 3 output classes

**3.9 Training**
- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`, learning rate `0.0005`
- Epochs: `25`
- Runs on GPU if available (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`)
- Per-epoch average training loss is printed

**3.10 Evaluation**
Full `classification_report` (with class names from the label encoder) and a
labeled confusion matrix heatmap.

**3.11 Persistence**
Model weights saved to Drive via `torch.save(model.state_dict(), ...)` as
`video_model.pth`.

---

### Stage 4 — Fusion

**4.1 Gather Probabilities**
- `text_model.predict_proba(X_test_vec)` → text-modality class probabilities
- `audio_model.predict_proba(X_test_audio)` → audio-modality class probabilities
- Video model run in `eval()` mode over the test loader, with `torch.softmax`
  applied to raw logits → video-modality class probabilities

**4.2 Length Alignment**
Since each modality's test set may have a different number of rows, all three
probability arrays (and the corresponding true labels) are truncated to the
shortest length (`min_len`) before fusion.

**4.3 Weighted Fusion**
```python
w_audio = 0.5
w_text  = 0.3
w_video = 0.2

final_probs = (w_text * text_probs) + (w_audio * audio_probs) + (w_video * video_probs)
final_pred  = np.argmax(final_probs, axis=1)
```
Audio is weighted most heavily, followed by text, then video — reflecting an
assumed reliability ordering of the three modalities for this task.

**4.4 Inspection**
A `fusion_df` summarizes, per sample: each modality's individual prediction,
the final fused prediction, and the actual label — useful for spot-checking
where modalities agree/disagree.

**4.5 Evaluation**
Overall fusion accuracy, a full `classification_report`, and a labeled
confusion matrix heatmap comparing the fused prediction against ground truth.

---

## Models & Hyperparameters

| Modality | Algorithm | Tuning Method | Search Space | Selection Metric |
|---|---|---|---|---|
| Text | Logistic Regression | `GridSearchCV`, 5-fold | `C ∈ {0.5, 1, 2, 5}`, `solver='lbfgs'` | `f1_macro` |
| Audio | Random Forest | `GridSearchCV`, 5-fold | `n_estimators ∈ {100, 200}`, `max_depth ∈ {None, 10, 20}` | `f1_macro` |
| Video | Bi-LSTM (PyTorch) | Manual (fixed config) | 128 hidden units, bidirectional, Adam @ lr=0.0005, 25 epochs, batch size 16 | Cross-entropy loss |
| Fusion | Weighted probability averaging | Manual weights | `text=0.3, audio=0.5, video=0.2` | — |

**Feature dimensionality:**

| Modality | Feature Vector Composition |
|---|---|
| Text | TF-IDF, up to 8,000 features, uni+bigrams |
| Audio | 40 MFCC + 40 ΔMFCC + 40 MFCC-std + 12 Chroma + 128 Mel ≈ 260 dims |
| Video | (# AU `_r` columns) + 6 pose columns, per frame, over 900-frame windows |

---

## Evaluation

Each modality — and the final fusion output — is evaluated with:
- **Accuracy** (train and test, where applicable)
- **Precision / Recall / F1-score** per class (`classification_report`)
- **Confusion Matrix** (heatmap, labeled `anxiety` / `depression` / `stress`)

> Insert your team's actual result tables/screenshots here once the notebook has
> been run to completion, e.g.:
>
> | Modality | Train Acc. | Test Acc. | Macro F1 |
> |---|---|---|---|
> | Text | — | — | — |
> | Audio | — | — | — |
> | Video | — | — | — |
> | **Fusion** | — | — | — |

---

## Saved Artifacts

| File | Description | Saved By |
|---|---|---|
| `text_model.pkl` | Trained Logistic Regression text classifier | `joblib.dump` |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer (needed to transform new text) | `joblib.dump` |
| `video_model.pth` | Trained Bi-LSTM state dict | `torch.save` |

> The audio `RandomForestClassifier` and its `StandardScaler` are **not**
> persisted to disk in the current notebook — they exist only in the Colab
> runtime's memory for that session. Add `joblib.dump()` calls for
> `audio_model` and `scaler` if you need to reuse them later without retraining.

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
librosa
torch
joblib
```

Install any missing packages in Colab with:
```python
!pip install librosa
```
(`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, and `torch` are
pre-installed in the default Colab runtime.)

---

## How to Run

1. Open the notebook in **Google Colab**.
2. Run the first cell to mount Google Drive and grant access.
3. Ensure your Drive contains the folder structure described in
   [Google Drive Folder Structure](#google-drive-folder-structure), with paths
   matching:
   - `/content/drive/MyDrive/text_dataset.csv`
   - `/content/drive/MyDrive/all_audio/`
   - `/content/drive/MyDrive/VIDEO CLEAN/`
4. Run all cells top-to-bottom (**Runtime → Run all**). The notebook is designed
   as a single linear pipeline: Text → Audio → Video → Fusion.
5. For the video training stage, switch the Colab runtime to a **GPU** instance
   (**Runtime → Change runtime type → GPU**) for significantly faster training.
6. Trained artifacts (`text_model.pkl`, `tfidf_vectorizer.pkl`,
   `video_model.pth`) will be written back to your Drive automatically.

---

## Known Limitations

- **Weak/heuristic labels:** Ground-truth labels are not available; all three
  modalities are trained against labels derived from a small keyword list
  applied to text. Model performance should be interpreted as "how well each
  modality predicts the keyword-based label," not as a clinically validated
  diagnosis.
- **Segment-to-client granularity mismatch:** Audio and video are modeled at
  the *segment* level (multiple rows per client) while text is modeled at the
  *client* level (one row per client). Fusion currently aligns predictions
  positionally rather than by `client_id`.
- **Audio model is not persisted:** the trained Random Forest and its scaler
  live only in the current Colab session.
- This is a **prototype / academic project**, not a clinical or diagnostic
  tool, and should not be used to make real mental-health assessments.

---

## Future Work

- Persist the audio model and scaler for reuse without retraining.
- Aggregate audio/video segment-level predictions to the client level (e.g.
  mean-pooling) before fusing with text, so all three modalities align on the
  same client set.
- Explore learned fusion (e.g. a small meta-classifier over the three
  probability vectors) instead of fixed manual weights.
- Expand the keyword-based labeling scheme, or replace it with validated
  clinical labels if available.
- Experiment with transformer-based text embeddings and CNN/transformer
  encoders for audio and video in place of TF-IDF and handcrafted acoustic
  features.

---

## Acknowledgments

- Built using open-source libraries: `scikit-learn`, `librosa`, `PyTorch`,
  `pandas`, `seaborn`, and `matplotlib`.
- Video feature extraction assumes OpenFace-style AU/pose output
  (`CLNF_AUs.txt`, `CLNF_pose.txt`), consistent with corpora such as DAIC-WOZ.

---

_This README documents the pipeline as implemented in the accompanying Colab
notebook. Update the placeholders (team names, results tables, dataset source)
before final submission._
