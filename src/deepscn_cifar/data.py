from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _cifar_mean_std() -> Tuple[tuple, tuple]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    return mean, std


def get_loaders(
    data_root: str,
    batch_size: int,
    workers: int,
) -> Tuple[DataLoader, DataLoader]:
    mean, std = _cifar_mean_std()
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_set = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader
