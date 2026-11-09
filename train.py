from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from data_prep import DataConfig, get_dataloaders
from model import ViT, ViTConfig

# Override whatever you need from the default model config
cfg = ViTConfig(
    # emb_dim=128,
    # n_layers=4,
)

TRAIN_CFG = {
    "data_root": "./data",
    "batch_size": 128,
    "epochs": 5,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "log_every": 100,  # steps
    "save_every": 2,  # epochs
    "checkpoint_dir": "checkpoints",  # already in .gitignore
}


def run_epoch(model, loader, device, optimizer=None, log_every=0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, n_correct, n_samples = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, 1):
            images, labels = images.to(device), labels.to(device)  # (batch, in_channels, height, width), (batch,)
            logits = model(images)  # (batch, num_classes)
            loss = F.cross_entropy(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if log_every and step % log_every == 0:
                    print(f"  step {step}/{len(loader)} | loss {loss.item():.4f}")

            total_loss += loss.item() * labels.size(0)  # weight by batch size (the last batch is smaller)
            n_correct += (logits.argmax(dim=-1) == labels).sum().item()
            n_samples += labels.size(0)
    return total_loss / max(n_samples, 1), n_correct / max(n_samples, 1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    data_cfg = DataConfig(root=TRAIN_CFG["data_root"], batch_size=TRAIN_CFG["batch_size"])
    train_loader, test_loader = get_dataloaders(data_cfg)
    print(f"train images: {len(train_loader.dataset)} | test images: {len(test_loader.dataset)}")

    model = ViT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])

    ckpt_dir = Path(TRAIN_CFG["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, TRAIN_CFG["log_every"])
        test_loss, test_acc = run_epoch(model, test_loader, device)
        print(
            f"epoch {epoch}/{TRAIN_CFG['epochs']} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | test loss {test_loss:.4f} acc {test_acc:.4f}"
        )

        # Save every `save_every` epochs, and always after the last one
        if epoch % TRAIN_CFG["save_every"] == 0 or epoch == TRAIN_CFG["epochs"]:
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "cfg": asdict(cfg),
            }
            path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            torch.save(checkpoint, path)
            print("  saved to", path)


if __name__ == "__main__":
    main()
