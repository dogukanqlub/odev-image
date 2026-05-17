import argparse

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 baseline vs binary-weight CNN")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "bnn", "hybrid"],
        default="baseline",
        help="hybrid: first conv block float32, deeper blocks binary weights (STE)",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run-name", type=str, default="single")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Train baseline, bnn, hybrid with same protocol and write comparison CSV",
    )
    parser.add_argument("--plot", action="store_true", help="Save learning curves PNG")
    parser.add_argument("--device", type=str, default="", help="cuda/cpu; empty = auto")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="0=all batches per epoch; >0 stops early for smoke tests",
    )
    parser.add_argument(
        "--max-test-batches",
        type=int,
        default=0,
        help="0=full test loader; >0 caps batches per evaluation",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="checkpoint .pt path to continue training",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="if run_dir/checkpoint.pt exists, load it and continue",
    )
    return parser.parse_args()


def effective_device(preferred: str) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
