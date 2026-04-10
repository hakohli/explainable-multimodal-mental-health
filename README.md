# Explainable Multimodal AI for Mental Health Monitoring

An explainable multimodal AI framework that integrates wearable physiological signals
with behavioral data for transparent, adaptive mental health risk prediction.

## Key Results

| Metric | Baseline Best | Proposed | Improvement |
|---|---|---|---|
| Accuracy | 72.6% | 84.8% | +16.8% |
| Explainability | 0.61 | 0.74 | +21.1% |
| Latency | 278ms | 253ms | -18.4% |
| Energy | 20.9J | 19.4J | -13.2% |

## Architecture

```
Wearable Data ──┐                    ┌── Prediction
(HR, EDA, Accel) ├── Multimodal ────┤
Behavioral Data ─┘   Fusion         ├── Explanation
(Sleep, App Use)     (Cross-Attn)   └── Adaptive Feedback
                                          ↓
                                     Clinician Input
```

## Project Structure

```
├── configs/           # Training and model configuration
├── data/              # Data loading and preprocessing
├── models/            # Model architectures
│   ├── fusion.py      # Multimodal cross-attention fusion
│   ├── explainer.py   # Explainable attention mechanism
│   └── framework.py   # Full framework (fusion + explainer + adaptive)
├── utils/             # Metrics, visualization, helpers
├── notebooks/         # Exploration and analysis notebooks
├── train.py           # Training script
├── evaluate.py        # Evaluation and benchmarking
└── requirements.txt   # Dependencies
```

## Setup

```bash
git clone https://github.com/hakohli/explainable-multimodal-mental-health.git
cd explainable-multimodal-mental-health
pip install -r requirements.txt
```

## Datasets

Download and place in `data/raw/`:

- [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) — Wearable Stress and Affect Detection
- [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) — Physical Activity Monitoring
- [Mental Health Monitoring](https://www.kaggle.com/datasets/ziya07/mental-health-monitoring-dataset) — Behavioral mental health dataset

## Quick Start

```bash
# Train the proposed framework
python train.py --config configs/proposed.yaml

# Evaluate against baselines
python evaluate.py --config configs/proposed.yaml --baselines all

# Generate explainability report for a sample
python evaluate.py --explain --sample-id 42
```

## Model Variants (Baselines)

| Model | Config | Description |
|---|---|---|
| A | `configs/wearable_only.yaml` | Wearable-only (HR, EDA, accelerometer) |
| B | `configs/behavioral_only.yaml` | Behavioral-only (app usage, sleep, social) |
| C | `configs/multimodal_blackbox.yaml` | Multimodal fusion without explainability |
| D | `configs/explainable_unimodal.yaml` | Explainable AI, single modality |
| E | `configs/proposed.yaml` | **Proposed**: Multimodal + Explainable + Adaptive |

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
