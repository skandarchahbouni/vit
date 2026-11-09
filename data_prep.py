from dataclasses import dataclass

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass
class DataConfig:
    root: str = "./data"
    batch_size: int = 128
    num_workers: int = 0
    # Per-channel (R, G, B) mean/std of the CIFAR-10 training set, computed over all
    # 50k images with pixels scaled to [0, 1]. These are the widely used standard values.
    mean: tuple = (0.4914, 0.4822, 0.4465)
    std: tuple = (0.2470, 0.2435, 0.2616)


def get_dataloaders(cfg: DataConfig) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) for CIFAR-10."""
    transform = transforms.Compose([
        transforms.ToTensor(),                    # shape (3, 32, 32)
        transforms.Normalize(cfg.mean, cfg.std),
    ])

    train_set = datasets.CIFAR10(cfg.root, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(cfg.root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers)
    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders(DataConfig())
    images, labels = next(iter(train_loader))
    print("train batches:", len(train_loader), "| test batches:", len(test_loader))
    print("images:", images.shape, images.dtype)   # torch.Size([128, 3, 32, 32])
    print("labels:", labels.shape, labels[:10].tolist())
    print(f"mean={images.mean():.3f} std={images.std():.3f}")  # ~0 and ~1
