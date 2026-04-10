"""Evaluation and benchmarking script."""
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from data import MentalHealthDataset, ALL_FEATURES
from models import MentalHealthFramework
from utils import full_evaluation


def evaluate(config_path, explain=False, sample_id=None):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = MentalHealthDataset(config["data"]["dir"], "test", config["data"]["seq_len"])
    test_dl = DataLoader(test_ds, batch_size=config["training"]["batch_size"])

    model = MentalHealthFramework(config["model"]).to(device)
    try:
        model.load_state_dict(torch.load("best_model.pt", map_location=device))
        print("Loaded best_model.pt")
    except FileNotFoundError:
        print("No saved model found, evaluating untrained model")

    results = full_evaluation(model, test_dl, device)

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy:             {results['accuracy']:.4f}")
    print(f"  F1 (macro):           {results['f1_macro']:.4f}")
    print(f"  Explainability Score: {results['explainability_score']:.4f}")
    print(f"  Latency (mean):       {results['latency_ms_mean']:.1f} ms")
    print(f"  Latency (P99):        {results['latency_ms_p99']:.1f} ms")
    print(f"  Energy:               {results['energy_joules']:.2f} J")
    print(f"  Parameters:           {results['param_count']:,}")

    if explain and sample_id is not None:
        print(f"\n--- Explanation for sample {sample_id} ---")
        sample = test_ds[sample_id]
        model.eval()
        with torch.no_grad():
            out = model(
                sample["wearable"].unsqueeze(0).to(device),
                sample["behavioral"].unsqueeze(0).to(device),
            )
        pred = out["logits"].argmax(dim=-1).item()
        risk_levels = ["Low Risk", "Medium Risk", "High Risk"]
        print(f"  Prediction: {risk_levels[pred]}")
        print(f"  Explanation: {out['explanations'][0]}")
        attr = out["attributions"][0].cpu()
        print(f"\n  Feature Attributions:")
        names = config["model"].get("feature_names", ALL_FEATURES)
        for name, score in sorted(zip(names, attr.tolist()), key=lambda x: -x[1]):
            bar = "█" * int(score * 50)
            print(f"    {name:<22s} {score:.3f} {bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--sample-id", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.config, args.explain, args.sample_id)
