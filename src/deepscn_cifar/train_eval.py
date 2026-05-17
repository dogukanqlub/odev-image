import csv
import json
import os
import time
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from torch.optim import AdamW


def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for bi, (images, targets) in enumerate(loader):
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item() * images.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == targets).sum().item()
            total += images.size(0)
            if max_batches and bi + 1 >= max_batches:
                break
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for bi, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == targets).sum().item()
        total += images.size(0)
        if max_batches and bi + 1 >= max_batches:
            break
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


def _save_training_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    completed_epochs: int,
    epochs: int,
    best_acc: float,
    history: List[Dict[str, Any]],
    lr: float,
    weight_decay: float,
    max_train_batches: int,
    max_test_batches: int,
    train_wall_seconds: float,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "completed_epochs": completed_epochs,
        "epochs": epochs,
        "best_test_accuracy": best_acc,
        "history": history,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_train_batches": max_train_batches,
        "max_test_batches": max_test_batches,
        "train_wall_seconds": train_wall_seconds,
    }
    torch.save(payload, path)


def _apply_training_checkpoint(
    ckpt: Dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
) -> tuple[int, float, List[Dict[str, Any]], float]:
    if int(ckpt["epochs"]) != int(epochs):
        raise ValueError(
            f"checkpoint epochs ({ckpt['epochs']}) != current --epochs ({epochs})"
        )
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    completed = int(ckpt["completed_epochs"])
    best_acc = float(ckpt["best_test_accuracy"])
    history = list(ckpt["history"])
    wall = float(ckpt.get("train_wall_seconds", 0.0))
    return completed, best_acc, history, wall


def _load_training_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
) -> tuple[int, float, List[Dict[str, Any]], float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return _apply_training_checkpoint(ckpt, model, optimizer, scheduler, device, epochs)


def train_model(
    model: nn.Module,
    train_loader,
    test_loader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    max_train_batches: int = 0,
    max_test_batches: int = 0,
    history_csv_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    resume_path: Optional[str] = None,
    auto_resume: bool = False,
) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    best_acc = 0.0
    start_epoch = 0
    resume_blob: Optional[Dict[str, Any]] = None
    load_ckpt = resume_path or (
        checkpoint_path if auto_resume and checkpoint_path and os.path.isfile(checkpoint_path) else None
    )
    explicit_resume = bool(resume_path)
    if load_ckpt and not explicit_resume:
        resume_blob = torch.load(load_ckpt, map_location=device, weights_only=False)
        if int(resume_blob.get("epochs", -1)) != int(epochs):
            print(
                f"skipping incompatible checkpoint {load_ckpt}: "
                f"saved_epochs={resume_blob.get('epochs')} current_epochs={epochs}",
                flush=True,
            )
            load_ckpt = None
            resume_blob = None
    wall_offset = 0.0
    if load_ckpt:
        if resume_blob is not None:
            prev_completed, best_acc, history, wall_offset = _apply_training_checkpoint(
                resume_blob, model, optimizer, scheduler, device, epochs
            )
        else:
            prev_completed, best_acc, history, wall_offset = _load_training_checkpoint(
                load_ckpt, model, optimizer, scheduler, device, epochs
            )
        start_epoch = prev_completed
        if history_csv_path and history:
            write_history_csv(history_csv_path, history)
        t0 = time.perf_counter()

    if start_epoch >= epochs:
        final_metrics = evaluate(model, test_loader, criterion, device, max_batches=max_test_batches)
        elapsed = wall_offset + (time.perf_counter() - t0)
        return {
            "history": history,
            "best_test_accuracy": max(best_acc, final_metrics["accuracy"]),
            "final_test_accuracy": final_metrics["accuracy"],
            "final_test_loss": final_metrics["loss"],
            "train_wall_seconds": elapsed,
        }

    for epoch in range(start_epoch, epochs):
        tr = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_batches=max_train_batches,
        )
        va = evaluate(model, test_loader, criterion, device, max_batches=max_test_batches)
        scheduler.step()
        best_acc = max(best_acc, va["accuracy"])
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": tr["loss"],
                "train_accuracy": tr["accuracy"],
                "test_loss": va["loss"],
                "test_accuracy": va["accuracy"],
            }
        )
        print(
            f"epoch {epoch + 1}/{epochs} "
            f"train_acc={tr['accuracy']:.4f} test_acc={va['accuracy']:.4f}",
            flush=True,
        )
        if history_csv_path:
            write_history_csv(history_csv_path, history)
        completed = epoch + 1
        if checkpoint_path:
            ckpt_wall = wall_offset + (time.perf_counter() - t0)
            _save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                completed,
                epochs,
                best_acc,
                history,
                lr,
                weight_decay,
                max_train_batches,
                max_test_batches,
                ckpt_wall,
            )
    elapsed = wall_offset + (time.perf_counter() - t0)
    final_metrics = evaluate(model, test_loader, criterion, device, max_batches=max_test_batches)
    return {
        "history": history,
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_loss": final_metrics["loss"],
        "train_wall_seconds": elapsed,
    }


def write_history_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def append_comparison_row(path: str, row: Dict[str, Any], fieldnames: List[str]) -> None:
    import os

    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_run_summary(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
