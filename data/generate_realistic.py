"""Generate realistic mental health monitoring data with learnable patterns.

Mimics the structure of the Kaggle Mental Health Monitoring Dataset with
wearable (physiological) and behavioral features that have real correlations
with mental health risk levels.
"""
import numpy as np
import os

np.random.seed(42)

N_SAMPLES = 5000
SEQ_LEN = 64
N_USERS = 100

# Risk levels: 0=Low, 1=Medium, 2=High
RISK_LABELS = {0: "Low", 1: "Medium", 2: "High"}

def generate_wearable(n, seq_len, risk):
    """Generate physiological signals correlated with mental health risk."""
    data = np.zeros((n, seq_len, 6), dtype=np.float32)
    for i in range(n):
        r = risk[i]
        # Heart rate: higher risk → elevated resting HR + more variability
        base_hr = 65 + r * 10 + np.random.randn() * 5
        data[i, :, 0] = base_hr + np.random.randn(seq_len) * (3 + r * 2)

        # EDA (electrodermal activity): higher risk → elevated stress response
        data[i, :, 1] = 0.5 + r * 0.3 + np.random.randn(seq_len) * 0.15

        # Accelerometer x,y,z: lower risk → more physical activity
        activity = max(0.1, 1.0 - r * 0.3 + np.random.randn() * 0.2)
        data[i, :, 2] = np.random.randn(seq_len) * activity
        data[i, :, 3] = np.random.randn(seq_len) * activity
        data[i, :, 4] = np.random.randn(seq_len) * activity

        # Skin temperature: higher risk → slight elevation
        data[i, :, 5] = 33.5 + r * 0.3 + np.random.randn(seq_len) * 0.5
    return data


def generate_behavioral(n, seq_len, risk):
    """Generate behavioral signals correlated with mental health risk."""
    data = np.zeros((n, seq_len, 6), dtype=np.float32)
    for i in range(n):
        r = risk[i]
        # App usage (minutes): higher risk → more screen time
        data[i, :, 0] = 120 + r * 60 + np.random.randn(seq_len) * 30

        # Sleep hours: higher risk → less/irregular sleep
        base_sleep = 7.5 - r * 1.0 + np.random.randn() * 0.5
        data[i, :, 1] = base_sleep + np.random.randn(seq_len) * (0.3 + r * 0.3)

        # Sleep quality (0-1): higher risk → lower quality
        data[i, :, 2] = np.clip(0.8 - r * 0.2 + np.random.randn(seq_len) * 0.1, 0, 1)

        # Social interactions (count): higher risk → fewer
        data[i, :, 3] = np.clip(8 - r * 3 + np.random.randn(seq_len) * 2, 0, 20)

        # Screen time (hours): higher risk → more
        data[i, :, 4] = 4 + r * 2 + np.random.randn(seq_len) * 1

        # Steps: higher risk → fewer
        data[i, :, 5] = np.clip(8000 - r * 2500 + np.random.randn(seq_len) * 1500, 0, 20000)
    return data


def generate_dataset(n, seq_len):
    # Class distribution: 40% low, 35% medium, 25% high risk
    risk = np.random.choice([0, 1, 2], size=n, p=[0.40, 0.35, 0.25])
    user_ids = np.random.randint(0, N_USERS, size=n)

    wearable = generate_wearable(n, seq_len, risk)
    behavioral = generate_behavioral(n, seq_len, risk)

    # Add noise to make it challenging but learnable
    wearable += np.random.randn(*wearable.shape).astype(np.float32) * 0.5
    behavioral += np.random.randn(*behavioral.shape).astype(np.float32) * 0.5

    return wearable, behavioral, risk, user_ids


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "raw")
    os.makedirs(out_dir, exist_ok=True)

    for split, n in [("train", 3500), ("val", 750), ("test", 750)]:
        w, b, labels, uids = generate_dataset(n, SEQ_LEN)
        path = os.path.join(out_dir, f"{split}.npz")
        np.savez(path, wearable=w, behavioral=b, labels=labels, user_ids=uids)
        dist = {RISK_LABELS[i]: int((labels == i).sum()) for i in range(3)}
        print(f"{split}: {n} samples, distribution: {dist}, saved to {path}")
