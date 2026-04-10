"""Evaluation metrics for accuracy, explainability, latency, and energy."""
import time
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report


def evaluate_accuracy(model, dataloader, device="cpu"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            out = model(batch["wearable"].to(device), batch["behavioral"].to(device))
            preds = out["logits"].argmax(dim=-1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(batch["label"].numpy())
    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro"),
        "report": classification_report(all_labels, all_preds, output_dict=True),
    }


def evaluate_explainability(model, dataloader, device="cpu"):
    """Explainability score: measures how concentrated feature attributions are.
    Higher = more interpretable (fewer features dominate the explanation)."""
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in dataloader:
            out = model(batch["wearable"].to(device), batch["behavioral"].to(device))
            attr = out["attributions"].cpu().numpy()
            # Normalized entropy — lower entropy = more concentrated = more explainable
            entropy = -np.sum(attr * np.log(attr + 1e-10), axis=-1) / np.log(attr.shape[-1])
            scores.extend(1 - entropy)  # Invert: higher = better
    return {"explainability_score": float(np.mean(scores))}


def evaluate_latency(model, dataloader, device="cpu", num_runs=100):
    """Measure inference latency in milliseconds."""
    model.eval()
    batch = next(iter(dataloader))
    w, b = batch["wearable"][:1].to(device), batch["behavioral"][:1].to(device)

    # Warmup
    for _ in range(10):
        model(w, b)

    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            model(w, b)
            times.append((time.perf_counter() - start) * 1000)

    return {"latency_ms_mean": float(np.mean(times)), "latency_ms_p99": float(np.percentile(times, 99))}


def evaluate_energy(model, dataloader, device="cpu"):
    """Estimate energy consumption in joules (proxy: FLOPs × time)."""
    latency = evaluate_latency(model, dataloader, device)
    params = sum(p.numel() for p in model.parameters())
    # Rough estimate: energy ∝ params × latency
    energy_j = (params / 1e6) * (latency["latency_ms_mean"] / 1000) * 10  # scaling factor
    return {"energy_joules": round(energy_j, 2), "param_count": params}


def full_evaluation(model, dataloader, device="cpu"):
    """Run all four evaluation metrics."""
    results = {}
    results.update(evaluate_accuracy(model, dataloader, device))
    results.update(evaluate_explainability(model, dataloader, device))
    results.update(evaluate_latency(model, dataloader, device))
    results.update(evaluate_energy(model, dataloader, device))
    return results
