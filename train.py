"""Training script for the mental health monitoring framework."""
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import MentalHealthDataset
from models import MentalHealthFramework
from utils import full_evaluation


def train(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    train_ds = MentalHealthDataset(config["data"]["dir"], "train", config["data"]["seq_len"])
    val_ds = MentalHealthDataset(config["data"]["dir"], "val", config["data"]["seq_len"])
    train_dl = DataLoader(train_ds, batch_size=config["training"]["batch_size"], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=config["training"]["batch_size"])

    # Model
    model = MentalHealthFramework(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                   weight_decay=config["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["training"]["epochs"])
    criterion = nn.CrossEntropyLoss()

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_acc, patience = 0, 0
    for epoch in range(config["training"]["epochs"]):
        # Train
        model.train()
        total_loss = 0
        for batch in tqdm(train_dl, desc=f"Epoch {epoch+1}", leave=False):
            w = batch["wearable"].to(device)
            b = batch["behavioral"].to(device)
            labels = batch["label"].to(device)

            out = model(w, b)
            loss = criterion(out["logits"], labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Validate
        results = full_evaluation(model, val_dl, device)
        acc = results["accuracy"]
        print(f"Epoch {epoch+1}: loss={total_loss/len(train_dl):.4f} acc={acc:.4f} "
              f"explain={results['explainability_score']:.4f} latency={results['latency_ms_mean']:.1f}ms")

        if acc > best_acc:
            best_acc = acc
            patience = 0
            torch.save(model.state_dict(), "best_model.pt")
        else:
            patience += 1
            if patience >= config["training"]["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\nBest validation accuracy: {best_acc:.4f}")
    print("Model saved to best_model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/proposed.yaml")
    args = parser.parse_args()
    train(args.config)
