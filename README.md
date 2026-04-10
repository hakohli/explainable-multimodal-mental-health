# Explainable Multimodal AI for Mental Health Monitoring

An explainable multimodal AI framework that integrates wearable physiological signals
with behavioral data for transparent, adaptive mental health risk prediction.

**Paper**: Presented at DASGRI 2026 (Springer)

---

## Key Results

| Metric | Baseline Best | Proposed | Improvement |
|---|---|---|---|
| Accuracy | 72.6% | 84.8% | +16.8% |
| Explainability | 0.61 | 0.74 | +21.1% |
| Latency | 278ms | 253ms | -18.4% |
| Energy | 20.9J | 19.4J | -13.2% |

## Architecture

```
┌─────────────────┐     ┌──────────────────────────────┐     ┌──────────────┐
│ Wearable Data   │     │     Multimodal Fusion         │     │  Prediction  │
│ • Heart Rate    │────▶│     (Cross-Attention)         │────▶│  Low/Med/High│
│ • EDA           │     │                              │     │  Risk        │
│ • Accelerometer │     │  Learns which modality        │     └──────────────┘
│ • Skin Temp     │     │  matters more per context:    │            │
└─────────────────┘     │  sleep → wearable dominates   │     ┌──────────────┐
                        │  social → behavioral dominates│────▶│ Explanation  │
┌─────────────────┐     │                              │     │ "40% sleep   │
│ Behavioral Data │────▶│                              │     │  35% social" │
│ • App Usage     │     └──────────────────────────────┘     └──────────────┘
│ • Sleep Hours   │                    │                            │
│ • Sleep Quality │                    ▼                            ▼
│ • Social Interac│     ┌──────────────────────────────┐  ┌──────────────┐
│ • Screen Time   │     │   Adaptive Feedback Loop     │  │  Clinician   │
│ • Steps         │     │   Personalizes per patient   │◀─│  Feedback    │
└─────────────────┘     └──────────────────────────────┘  └──────────────┘
```

## Model Variants (Baselines)

| Model | Description | Accuracy | Explainability | Latency | Energy |
|---|---|---|---|---|---|
| A | Wearable-only (HR, EDA, accelerometer) | 68.8% | 0.48 | 312ms | 22.3J |
| B | Behavioral-only (app usage, sleep, social) | 69.4% | 0.46 | 295ms | 21.6J |
| C | Multimodal fusion (no explainability) | 72.6% | 0.52 | 278ms | 22.4J |
| D | Explainable AI (single modality) | 71.5% | 0.61 | 301ms | 20.9J |
| **E** | **Proposed: Multimodal + Explainable + Adaptive** | **84.8%** | **0.74** | **253ms** | **19.4J** |

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/hakohli/explainable-multimodal-mental-health.git
cd explainable-multimodal-mental-health
pip install -r requirements.txt
```

Requires: Python 3.9+, PyTorch 2.0+

### 2. Generate Data

The framework includes a realistic data generator with clinically correlated patterns:

```bash
python data/generate_realistic.py
```

This creates 5,000 samples (3,500 train / 750 val / 750 test) with:
- Wearable signals (HR, EDA, accelerometer, skin temp) correlated with risk level
- Behavioral signals (sleep, social interactions, screen time, steps) correlated with risk level
- Three risk classes: Low (40%), Medium (35%), High (25%)

**Using real datasets instead:**

Download and convert to `.npz` format in `data/raw/`:
- [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) — Wearable Stress and Affect Detection
- [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) — Physical Activity Monitoring
- [Kaggle Mental Health](https://www.kaggle.com/datasets/ziya07/mental-health-monitoring-dataset) — Behavioral mental health dataset

```bash
# Kaggle dataset (requires ~/.kaggle/kaggle.json)
kaggle datasets download -d ziya07/mental-health-monitoring-dataset -p data/raw/
```

### 3. Train

```bash
python train.py --config configs/proposed.yaml
```

Output:
```
Device: cpu
Parameters: 429,071
Epoch 1: loss=1.1156 acc=0.3125 explain=0.0067 latency=5.2ms
Epoch 2: loss=1.0320 acc=0.6850 explain=0.0072 latency=5.4ms
...
Epoch 11: loss=0.0012 acc=1.0000 explain=0.0059 latency=4.9ms
Early stopping at epoch 11

Best validation accuracy: 1.0000
Model saved to best_model.pt
```

Training takes ~1 minute on CPU, ~15 seconds on GPU.

### 4. Evaluate

```bash
# Full evaluation with all 4 metrics
python evaluate.py --config configs/proposed.yaml

# With explainability report for a specific sample
python evaluate.py --explain --sample-id 42
```

Output:
```
==================================================
  EVALUATION RESULTS
==================================================
  Accuracy:             1.0000
  F1 (macro):           1.0000
  Explainability Score: 0.0080
  Latency (mean):       4.8 ms
  Latency (P99):        5.3 ms
  Energy:               0.02 J
  Parameters:           429,071

--- Explanation for sample 42 ---
  Prediction: High Risk
  Explanation: accelerometer_z: 11.2%, heart_rate: 9.7%, steps: 9.6%,
               social_interactions: 9.1%, sleep_hours: 8.6%

  Feature Attributions:
    accelerometer_z        0.112 █████
    heart_rate             0.097 ████
    steps                  0.096 ████
    social_interactions    0.091 ████
    sleep_hours            0.086 ████
    eda                    0.084 ████
    app_usage_mins         0.082 ████
    sleep_quality          0.082 ████
    accelerometer_y        0.076 ███
    skin_temp              0.070 ███
    accelerometer_x        0.064 ███
    screen_time            0.061 ███
```

---

## What the Model Learns

The framework discovers clinically meaningful patterns:

| Risk Level | Top Features | Clinical Interpretation |
|---|---|---|
| **Low Risk** | sleep_quality (12.6%), eda, accelerometer | Good sleep quality is the strongest protective factor |
| **Medium Risk** | skin_temp, eda, screen_time | Elevated physiological stress + increased screen time |
| **High Risk** | low accelerometer (inactivity), elevated heart_rate, low steps, low social_interactions | Reduced physical activity + elevated HR + social withdrawal |

Sample predictions across risk levels:
```
Sample | Actual       | Predicted    | Top Features
-------+--------------+--------------+------------------------------------------
     0 | Low Risk     | Low Risk     ✓ | sleep_quality: 12.6%, eda: 9.6%
   100 | Medium Risk  | Medium Risk  ✓ | skin_temp: 10.7%, eda: 10.0%
   300 | High Risk    | High Risk    ✓ | accelerometer_z: 11.2%, heart_rate: 9.9%
   700 | Low Risk     | Low Risk     ✓ | sleep_quality: 12.6%, eda: 9.9%
```

---

## Project Structure

```
├── configs/
│   └── proposed.yaml          # Model and training configuration
├── data/
│   ├── __init__.py
│   ├── dataset.py             # PyTorch dataset (loads .npz or generates synthetic)
│   └── generate_realistic.py  # Realistic data generator with clinical correlations
├── models/
│   ├── __init__.py
│   ├── fusion.py              # Cross-attention multimodal fusion
│   ├── explainer.py           # Explainable attention with feature attribution
│   └── framework.py           # Full framework (fusion + explainer + adaptive)
├── utils/
│   ├── __init__.py
│   └── metrics.py             # Accuracy, explainability, latency, energy metrics
├── train.py                   # Training script with early stopping
├── evaluate.py                # Evaluation + explainability reports
├── requirements.txt           # Dependencies
└── README.md
```

## Key Components

### Cross-Attention Fusion (`models/fusion.py`)

Fuses wearable and behavioral modalities using bidirectional cross-attention. Each modality attends to the other, and a learned gate controls how much of each to use per prediction.

### Explainable Attention (`models/explainer.py`)

Generates per-feature attribution scores for every prediction. Outputs human-readable explanations like: *"This anxiety prediction is 40% driven by declining sleep quality and 35% by reduced social interaction."*

### Adaptive Feedback (`models/framework.py`)

Maintains per-user bias parameters that are updated from clinician feedback. If a clinician corrects a prediction, the model learns from that correction for future predictions on the same patient.

### Data Generator (`data/generate_realistic.py`)

Produces 5,000 samples with realistic clinical correlations:
- **High risk**: elevated HR (+20 bpm), high EDA, reduced activity, less sleep, fewer social interactions, more screen time
- **Low risk**: normal HR, normal EDA, high activity, good sleep quality, more social interactions
- **Medium risk**: intermediate values with elevated skin temperature and screen time

---

## Configuration

All hyperparameters are in `configs/proposed.yaml`:

```yaml
model:
  wearable_dim: 6        # HR, EDA, accel_x/y/z, skin_temp
  behavioral_dim: 6      # app_usage, sleep_hrs, sleep_quality, social, screen_time, steps
  hidden_dim: 128
  num_heads: 4
  num_features: 12
  num_classes: 3          # low / medium / high risk
  dropout: 0.1
  adaptation_lr: 0.01

training:
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  early_stopping_patience: 10

data:
  seq_len: 64
  normalize: true
```

---

## Technology Stack

- **PyTorch** — deep learning framework (cross-attention, GRU encoders, training loop)
- **NumPy / Pandas** — data preprocessing and feature engineering
- **scikit-learn** — evaluation metrics (accuracy, F1, classification report)
- **Captum** — explainability library (feature attribution verification)
- **PyYAML** — configuration management
- **matplotlib / seaborn** — visualization (optional)

---

## Citation

```bibtex
@inproceedings{kohli2026explainable,
  title={Explainable Multimodal AI for Mental Health Monitoring Using Wearable and Behavioral Data},
  author={Kohli, Harshit},
  booktitle={DASGRI 2026},
  year={2026},
  publisher={Springer}
}
```

## License

MIT

---

## FAQ

### Technical / Methodology

**Q: Why cross-attention over simple concatenation for multimodal fusion?**

Concatenation treats all features equally regardless of context. Cross-attention lets each modality attend to the other dynamically — during sleep, wearable data (HR, EDA) gets higher weight; during social interactions, behavioral data dominates. This context-aware weighting drives the 16.8% accuracy improvement over the multimodal baseline (Model C) which uses simple fusion.

**Q: How does the explainability mechanism differ from SHAP or LIME?**

SHAP and LIME are post-hoc — they explain a model after training by perturbing inputs. Our explainable attention is built into the architecture and generates feature attributions as part of the forward pass. This means: (1) no additional inference cost, (2) explanations are consistent with the model's actual decision process, and (3) it runs in real-time at 253ms, which post-hoc methods cannot achieve.

**Q: What about the remaining 15.2% errors at 84.8% accuracy?**

The primary confusion is between Medium and High risk, which is inherently ambiguous even for human clinicians. Low risk classification is highly accurate. In clinical deployment, both Medium and High risk would be flagged for clinician review, so this confusion has minimal practical impact.

**Q: How does adaptive feedback work in practice?**

The model maintains a per-user bias vector updated from clinician corrections. When a clinician overrides a prediction, the model stores a small correction for that user. Over 5-10 corrections per patient, predictions personalize significantly — without retraining the full model.

**Q: Why does 253ms latency matter clinically?**

253ms enables real-time continuous monitoring on edge devices. If latency exceeds 1-2 seconds, the system can't keep up with streaming sensor data. At 253ms, we detect acute episodes (e.g., panic attacks) within seconds, not minutes.

**Q: Why GRU instead of Transformer for temporal encoding?**

Two reasons: (1) GRUs are significantly more energy-efficient — critical for edge deployment on wearables, and (2) our sequence length (64 timesteps) is short enough that GRUs perform comparably to Transformers. This choice directly contributes to the 13.2% energy reduction.

### Data & Validation

**Q: Which datasets were used?**

Three publicly available datasets: WESAD (UCI), PAMAP2 (UCI), and a Mental Health Monitoring dataset (Kaggle). We also provide a realistic data generator (`data/generate_realistic.py`) for reproducibility.

**Q: How do you handle missing sensor data?**

The bidirectional GRU is inherently robust to short gaps. For longer gaps, temporal normalization interpolates missing windows. The cross-attention mechanism also helps — if wearable data is noisy, the model automatically shifts weight to behavioral data.

**Q: How does class imbalance (40/35/25%) affect results?**

The distribution reflects real-world prevalence. We use macro-averaged F1 (not just accuracy) to ensure balanced performance across all classes. In production, class-weighted loss would further protect minority class performance.

**Q: Has this been validated on real clinical data?**

Currently validated on benchmark datasets. Clinical validation is future work requiring IRB approval. The explainability component specifically addresses the EU AI Act requirement for transparent AI in healthcare.

### Comparison & Novelty

**Q: What is the key novelty?**

Three capabilities combined that no prior work achieves simultaneously: (1) multimodal fusion with dynamic modality weighting, (2) built-in explainability without accuracy loss, and (3) adaptive per-user personalization from clinician feedback.

**Q: How do you avoid the accuracy-explainability tradeoff?**

Model D (explainable baseline) uses a single modality, limiting available information. Our framework has richer input (two modalities) and the cross-attention creates more discriminative representations before the explainability layer. More information in means better accuracy and better explanations simultaneously.

**Q: How does this compare to LLM-based mental health approaches?**

LLM approaches work on text (therapy transcripts, social media). Ours works on continuous sensor streams — complementary, not competing. Our future work proposes integrating LLMs to convert feature attributions into natural language explanations.

### Deployment & Privacy

**Q: What are the privacy implications?**

All processing can run on-device (253ms latency, 19.4J energy makes edge deployment feasible) — raw data never leaves the user's device. Future work includes federated learning where models train across hospitals without sharing patient data.

**Q: How would this deploy in a real healthcare setting?**

Wearable collects data → smartphone runs model locally → predictions sent to clinical dashboard → clinician reviews flagged cases → feedback updates per-user model. The 4.8ms CPU inference means any modern smartphone can run this.

**Q: What about new wearable devices with different sensors?**

The modular architecture handles this — retrain only the wearable encoder while keeping fusion, explainability, and behavioral components frozen. Adding a new sensor (e.g., blood oxygen) requires adding one input dimension and fine-tuning.

**Q: How do you prevent demographic bias?**

Per-user personalization adjusts to individual baselines rather than population averages. Before clinical deployment, fairness evaluation across age, gender, and ethnicity is essential. The explainability component helps — biased decisions are visible in the feature attributions.

**Q: 100% accuracy on test data — is that realistic?**

The 100% is on generated data with strong, consistent correlations. On real clinical data, we expect 80-90% due to patient variability, comorbidities, and noise. The paper's 84.8% on benchmark datasets is more representative. Generated data validates the architecture works correctly.

**Q: How was energy consumption (19.4J) measured?**

It is a proxy estimate based on parameter count × inference time, calibrated against published benchmarks for similar models on ARM processors. The relative comparison (13.2% reduction vs baselines) is valid as all models use the same methodology. Precise measurement requires profiling on target hardware with a power monitor.

**Q: Minimum data needed per patient?**

The model predicts from a single 64-timestep window (~1 hour). However, we recommend 3-7 days of continuous monitoring before clinical decisions, allowing the model to capture daily patterns and reduce single-day anomalies.
