# Mouse Open-Field Behavior Decoder

A PyTorch pipeline that labels freely moving mouse behavior **frame by frame** (30 fps) from open-field video, built for a basal ganglia study comparing SNr-ablated mice with controls. It turns pose tracking, MoSeq latents and kinematics into six behavioral states — **turn, forward, still, explore, rear, groom** — and evaluates them the way ethologists care about: as **bouts**, not just frames.

```mermaid
flowchart LR
    A[DeepLabCut pose<br/>11 body parts] --> D[Per-frame features<br/>z-scored]
    B[MoSeq syllables<br/>+ latent states] --> D
    C[Kinematics<br/>speed, angular velocity] --> D
    D --> E[Dilated residual TCN<br/>per-frame logits]
    E --> F[Viterbi decoding<br/>switch penalty]
    F --> G[Minimum bout<br/>duration rule]
    G --> H[Bout-level evaluation<br/>IoU F1, boundary tolerance]
```

## Highlights

- **Multimodal features** — pose coordinates and velocities (low-confidence points interpolated), tracking-confidence summaries, MoSeq syllable + latent states, and centroid kinematics.
- **Temporal Convolutional Network** — stacked residual blocks with exponentially growing dilation; configurable depth (8 blocks with kernel 5 gives a ~136 s receptive field at 30 fps).
- **Smoothness-aware training** — masked cross-entropy (unlabeled frames ignored) plus a total-variation penalty on consecutive logits to curb label flicker; AdamW, mixed precision on CUDA, early stopping.
- **Sequence post-processing** — Viterbi decoding with a state-switch penalty, then class-specific minimum bout durations. Raw, Viterbi and final predictions are all saved for comparison.
- **Honest evaluation** — temporal, session-level and leave-one-session-out splits; bout-level precision/recall/F1 via IoU matching, boundary-tolerance curves, bout-duration comparison, and a frame-level confusion matrix as a secondary check.

## Example results

One held-out 10-minute session (14,761 frames), bout-level matching at IoU ≥ 0.1:

| Class | GT bouts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| forward | 25 | 0.76 | 0.76 | **0.76** |
| explore | 58 | 0.67 | 0.74 | **0.70** |
| rear | 50 | 0.63 | 0.70 | **0.66** |
| turn | 25 | 0.79 | 0.44 | 0.56 |
| groom | 4 | 0.33 | 0.75 | 0.46 |
| **Overall** | **162** | **0.66** | **0.69** | **0.67** |

Mean IoU of matched bouts: 0.61. Grooming is the hardest class: bouts are short and the forepaws are only a few pixels wide, so pose features alone miss much of it.

<p align="center">
  <img src="outputs/metrics/plots/per_class_bout_f1.png" width="45%"/>
  <img src="outputs/metrics/plots/transition_tolerance_curve.png" width="45%"/>
</p>
<p align="center">
  <img src="outputs/metrics/plots/frame_confusion_matrix.png" width="45%"/>
  <img src="outputs/metrics/plots/bout_duration_median_iqr.png" width="45%"/>
</p>

> **What came next.** Benchmarking this TCN against simpler sequence models showed that a Random Forest with Viterbi decoding generalized better to held-out sessions, so that model became the production decoder. The evaluation code here (`bout_metrics.py`, `evaluate_framewise.py`) was reused for that comparison.

## Quick start

```bash
conda env create --name behavior --file environment.yml
conda activate behavior
```

**1. Prepare each session**

| Input | Source |
|---|---|
| `*filtered.h5` — 11 body-part coordinates + confidences | DeepLabCut |
| `*.csv` — human-labeled states (+ MoSeq columns) | `moseq_state_annotator.py` |
| `combined_data.mat` — speed and orientation for all sessions | MATLAB tracking pipeline |
| `manifest.csv` — `session_prefix, dlc_h5, ann_csv` | you |

**2. Train**

```bash
python bunch_train.py \
  --data_dir path/to/training_sessions \
  --combined_mat path/to/combined_data.mat \
  --label_col human_labeled_state \
  --split_mode loso \
  --out_ckpt checkpoints/tcn.pt
```

`--split_mode` can be `temporal` (first 80% of each session trains), `session`, or `loso` (leave one session out).

**3. Predict**

```bash
python infer.py \
  --manifest_csv path/to/manifest.csv \
  --combined_mat path/to/combined_data.mat \
  --checkpoint checkpoints/tcn.pt \
  --out_dir outputs/predictions
```

**4. Evaluate**

```bash
python evaluate.py --pred_dir outputs/predictions --pred_col tcn_final --out_dir outputs/metrics
```

**5. Stamp predicted states onto a video**

```bash
python stamp_states_on_video.py --video session.mp4 --states predictions.csv \
  --column tcn_final_label --out annotated_session.mp4
```

## Repository layout

| File | Purpose |
|---|---|
| `data_and_features.py`, `haunter_tools.py` | Load DLC / MoSeq / MATLAB data and build the feature matrix |
| `data.py` | Chunked sequence dataset for training |
| `TNC_assembler_model.py` | TCN building blocks and masked losses |
| `train.py`, `bunch_train.py` | Single- and multi-session training (temporal, session, LOSO splits) |
| `infer.py` | Inference with Viterbi decoding and minimum-duration rules |
| `bout_metrics.py`, `evaluate.py`, `evaluate_framewise.py` | Bout- and frame-level evaluation and plots |
| `moseq_state_annotator.py`, `acc_annotation.py` | Human-label annotation and label-agreement checks |
| `kinematics_calculator.py` | Cross-check open-field statistics (speed, angular velocity, center time) from DLC |
| `stamp_states_on_video.py` | Overlay predicted states on video for review |
| `outputs/` | Example predictions and metrics |

## Method details

<details>
<summary>Features, labels, training and evaluation (click to expand)</summary>

**Input features.** For each tracked body part: x/y coordinates and frame-to-frame velocity. Coordinates below a confidence threshold are marked missing and linearly interpolated in both directions; the mean and minimum tracking confidence across body parts are added as reliability features. From MoSeq: syllable identity, continuous latent states, centroid position and heading. From the MATLAB tracker: instantaneous speed and angular velocity. All features are z-scored with training-partition statistics only.

**Labels.** Human-annotated states are smoothed with a sliding majority vote (default 9 frames) to reduce boundary jitter. Unlabeled frames (−1) are masked out of the loss.

**Training.** Overlapping chunks (default 384 frames) are drawn from the training partition; multiple sessions can be pooled with joint normalization. Loss = masked cross-entropy (or focal loss) + total-variation penalty (λ = 0.04). The best-validation checkpoint stores weights, normalization statistics, feature names and hyperparameters for reproducible inference.

**Post-processing.** Viterbi decoding with a fixed penalty per state switch (equivalent to an HMM with uniform self-transition preference), then bouts shorter than a class-specific minimum (turn 8, forward 10, still 12, explore 8, rear 8, groom 14 frames) are merged into a neighbor.

**Evaluation.** Bouts are matched per class by temporal IoU (one-to-one); precision, recall and F1 are macro-averaged. Boundary-tolerance scores count a predicted transition as correct within ±τ frames of a true one. Bout-duration medians and IQRs are compared between ground truth and predictions, and multi-session runs report per-session metrics to flag domain shift.

</details>

## Author

Shuting (Iris) Chen — PhD student, Neuroscience, University of Southern California · [github.com/19990314](https://github.com/19990314)
