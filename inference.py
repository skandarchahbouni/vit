import argparse

import torch
from PIL import Image
from torchvision import datasets, transforms

from data_prep import DataConfig
from model import ViT, ViTConfig


@torch.no_grad()
def predict(model, images):
    """Class id and probability for each image in `images` (batch, in_channels, height, width)."""
    model.eval()
    logits = model(images)  # (batch, num_classes)
    probs = torch.softmax(logits, dim=-1)  # (batch, num_classes)
    conf, ids = probs.max(dim=-1)  # (batch,), (batch,)
    return ids, conf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="checkpoint saved by train.py")
    parser.add_argument("--n", type=int, default=8, help="number of test images to classify")
    parser.add_argument("--image", default=None, help="classify your own image file instead of the test set")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_cfg = DataConfig()

    cfg = ViTConfig()
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        cfg = ViTConfig(**checkpoint["cfg"])  # train.py saves the model config as a dict
    else:
        print("[warning] no checkpoint given: using random weights, predictions will be random")

    model = ViT(cfg).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])

    transform = transforms.Compose([
        transforms.Resize((cfg.height, cfg.width)),  # no-op for CIFAR-10 images, needed for your own images
        transforms.ToTensor(),
        transforms.Normalize(data_cfg.mean, data_cfg.std),
    ])
    test_set = datasets.CIFAR10(data_cfg.root, train=False, download=True, transform=transform)

    if args.image:
        image = Image.open(args.image).convert("RGB")
        images = transform(image).unsqueeze(0)  # add batch dim: (1, in_channels, height, width)
        labels = None
    else:
        images = torch.stack([test_set[i][0] for i in range(args.n)])  # (n, in_channels, height, width)
        labels = [test_set[i][1] for i in range(args.n)]

    ids, conf = predict(model, images.to(device))  # (n,), (n,)
    for i, (pred, p) in enumerate(zip(ids.tolist(), conf.tolist())):
        line = f"predicted: {test_set.classes[pred]:<10} ({p:.1%})"
        if labels is not None:
            ok = "ok" if pred == labels[i] else "WRONG"
            line += f" | true: {test_set.classes[labels[i]]:<10} {ok}"
        print(line)


if __name__ == "__main__":
    main()
