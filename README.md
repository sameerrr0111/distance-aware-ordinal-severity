# Distance-Aware Ordinal Learning for Imbalanced Software Issue Severity Classification

Code and data splits for the paper *Distance-Aware Ordinal Learning for Imbalanced Software Issue Severity Classification*.

The study fine-tunes XLM-RoBERTa-base to predict the six Eclipse severity levels (Trivial, Minor, Normal, Major, Critical, Blocker). It compares four training objectives under one shared protocol:

| ID | Objective |
|----|-----------|
| E1 | Cross-entropy |
| E2 | Class-weighted cross-entropy |
| E3 | CORN ordinal regression |
| E4 | Class-weighted CORN + λ · expected normalized ordinal distance (λ = 1.0) |

The analyses also cover a direct ablation of the distance term (S0: weighted CORN, λ = 0), a λ sensitivity check (S1: λ = 0.5, S2: λ = 2.0), three training seeds, and a chronological train/validation/test split.

## Repository contents

| File | Contents |
|------|----------|
| `Risk_Aware_XLM_R.ipynb` | Main pipeline (Blocks 0A–32): data download and cleaning, 60,000-report stratified sampling and 42k/9k/9k split, model and objectives, E1–E4 training, locked-test evaluation, bootstrap and permutation statistics, λ sensitivity, multi-seed ablation, leakage audit, provenance and robustness checks |
| `Risk_Aware_XLM_R(part_2).ipynb` | Later analyses (Blocks 33–37B, G1, GT): head–tail truncation run, loss and gradient diagnostics, validation–test near-duplicate audit, decoder and calibration checks, chronological split and its training runs, retraining-agreement control, asymmetric-cost run, linked-duplicate and edit-history audits |
| `eclipse_60k_report_ids_with_split.csv` | The 60,000 Eclipse report IDs used in the study, with project, severity, label (0–5) and split assignment (`train` 42,000 / `validation` 9,000 / `test` 9,000) |

## Data

The dataset is **not** redistributed here. The notebook downloads it from the original source:

- **Eclipse Issue Report Dataset**, Zenodo record [15348468](https://zenodo.org/records/15348468), version v1.0.1, file `Eclipse_dataset.zip` (MD5 `19494c20f33d5b4d4de2cc98d79fe84d`).
- Nine projects: BIRT, CDT, Equinox, JDT, MYLYN, PDE, Papyrus, Platform, TPTP.
- `enhancement` reports are excluded. The six remaining severity labels are mapped to 0 (Trivial) … 5 (Blocker).

`eclipse_60k_report_ids_with_split.csv` lets you rebuild the exact partitions from the raw files by report `id`. The chronological split in part 2 (Block 35) is derived deterministically from the same 60,000 reports: they are sorted by creation time with ties broken by ID, and the oldest 42,000 form the training set, the next 9,000 validation and the newest 9,000 test.

## Environment

- Google Colab with an NVIDIA T4 GPU. Results are saved to Google Drive under `/content/drive/MyDrive/risk_aware_xlm_r_severity_prediction/`.
- Block 0A pins the main libraries: `transformers==4.57.6`, `tokenizers==0.22.2`, `huggingface-hub==0.36.2`, `sentencepiece==0.2.1`, `pandas==2.2.3`. PyTorch is the version provided by the Colab runtime. Only the five later runs (G2 chronological E2/S0/E4, G3, G4) recorded it: PyTorch 2.14.1 with CUDA 13.0. The other 14 runs did not save their PyTorch version, so identical runtime conditions should not be assumed for them.
- Training protocol (all objectives): 3 epochs, AdamW (learning rate 2e-5, weight decay 0.01), batch 8 × gradient accumulation 2, 10% linear warmup, gradient clipping at 1.0, FP16 forward pass with FP32 loss, maximum length 512 tokens, checkpoint selected by validation Macro-F1, seed 42 unless stated otherwise.

## How to run

**Every session:** Block 0A → *Runtime → Restart session* → Block 0B → Block 1. Then run the block you need. Each block reads its inputs from and writes its outputs to Google Drive, so blocks can be run in later sessions.

**Main notebook**

| Blocks | Step |
|--------|------|
| 2–4 | Download, verify and clean the dataset (deduplication and conflicting-label removal) |
| 5 | Stratified 60,000-report sample and frozen 42k/9k/9k split |
| 6–10 | Tokenizer, model, objectives, train-only class weights, training engine |
| 11–14 | Train E1–E4 |
| 15–17 | Locked-test evaluation, bootstrap confidence intervals, tables and figures |
| 18–21B | λ sensitivity (S0, S1, S2) on validation |
| 22–26 | Additional training seeds (13, 123) and the three-seed paired ablation |
| 27–32 | Leakage audit, locked-test extras, provenance, per-seed tables, figure, capped-weight run |

**Part 2 notebook**

| Blocks | Step |
|--------|------|
| 33–34 | Head–tail (128 + 382 token) run; loss and gradient diagnostics |
| 35, 35B | Cleaning-by-class, training curves, chronological split; validation–test near-duplicate audit |
| G1 | Inference on saved checkpoints: decoder comparison, calibration, paired input-length test |
| GT + run cells | Training engine; G3 (unchanged E4 rerun), G2 (chronological E2 / S0 / E4), G4 (E4 with doubled under-prediction cost) |
| 36 | Opens the chronological test once and runs the test-set statistics and diagnostics |
| 37A | Overlap between the random and chronological splits, chronological near-duplicate audit, order of events, software versions saved with each run (CPU) |
| 37B | Bugzilla duplicate links across partitions and edit-history audit; downloads the original dataset ZIP again; run after 37A (CPU) |

The locked test sets are used only for final evaluation. No model, coefficient or checkpoint was selected using test outcomes.

## Reproducibility notes

- The training and evaluation notebooks behind the reported results are those at commit `ab57189`. They were uploaded after the runs had finished. Blocks 37A and 37B were added to the part 2 notebook later and only audit saved outputs and the raw data.
- GPU training with mixed precision is not bit-for-bit deterministic. A rerun of E4 with the same configuration, seed and data agreed with the original E4 on 73.6% of validation predictions, and the paper reports results with this variability in mind.
- Each run saves its configuration, class weights, cost matrix, data hashes, per-epoch history and validation predictions alongside its results on Drive.

## Citation

If you use this code or the split file, please cite the paper (citation to be added on publication) and the dataset:

> Eclipse Issue Report Dataset, Zenodo, record 15348468, v1.0.1. https://zenodo.org/records/15348468
