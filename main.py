import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def main() -> None:
    from deepscn_cifar.config import effective_device, parse_args
    from deepscn_cifar.data import get_loaders
    from deepscn_cifar.models.bnn import build_model
    from deepscn_cifar.train_eval import (
        append_comparison_row,
        save_run_summary,
        train_model,
        write_history_csv,
    )
    from deepscn_cifar.utils import count_parameters, ensure_dir, set_seed

    args = parse_args()
    resume_path = (args.resume or "").strip() or None
    if args.compare and resume_path:
        print(
            "--resume cannot be combined with --compare; use --auto-resume "
            "(loads results/compare_<model>_seed*/checkpoint.pt per run)",
            file=sys.stderr,
        )
        sys.exit(2)
    device = effective_device(args.device)
    set_seed(args.seed)
    ensure_dir(args.results_dir)
    ensure_dir(args.data_root)

    train_loader, test_loader = get_loaders(args.data_root, args.batch_size, args.workers)

    comparison_fields = [
        "model",
        "seed",
        "epochs",
        "batch_size",
        "lr",
        "params",
        "best_test_accuracy",
        "final_test_accuracy",
        "train_wall_seconds",
    ]

    def run_single(model_name: str, run_tag: str) -> dict:
        model = build_model(model_name).to(device)
        params = count_parameters(model)
        run_dir = os.path.join(args.results_dir, run_tag)
        ensure_dir(run_dir)
        hist_path = os.path.join(run_dir, "history.csv")
        checkpoint_pt = os.path.join(run_dir, "checkpoint.pt")
        out = train_model(
            model,
            train_loader,
            test_loader,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            max_train_batches=args.max_train_batches,
            max_test_batches=args.max_test_batches,
            history_csv_path=hist_path,
            checkpoint_path=checkpoint_pt,
            resume_path=resume_path,
            auto_resume=args.auto_resume,
        )
        write_history_csv(hist_path, out["history"])
        summary = {
            "model": model_name,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "params": params,
            "best_test_accuracy": out["best_test_accuracy"],
            "final_test_accuracy": out["final_test_accuracy"],
            "final_test_loss": out["final_test_loss"],
            "train_wall_seconds": out["train_wall_seconds"],
            "device": str(device),
            "max_train_batches": args.max_train_batches,
            "max_test_batches": args.max_test_batches,
        }
        save_run_summary(os.path.join(run_dir, "summary.json"), summary)
        if args.plot:
            import matplotlib.pyplot as plt

            epochs_axis = [h["epoch"] for h in out["history"]]
            train_acc = [h["train_accuracy"] for h in out["history"]]
            test_acc = [h["test_accuracy"] for h in out["history"]]
            plt.figure(figsize=(7, 4))
            plt.plot(epochs_axis, train_acc, label="train_acc")
            plt.plot(epochs_axis, test_acc, label="test_acc")
            plt.xlabel("epoch")
            plt.ylabel("accuracy")
            plt.title(f"{model_name} ({run_tag})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(run_dir, "curves.png"))
            plt.close()
        row = {
            "model": model_name,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "params": params,
            "best_test_accuracy": out["best_test_accuracy"],
            "final_test_accuracy": out["final_test_accuracy"],
            "train_wall_seconds": out["train_wall_seconds"],
        }
        return row

    if args.compare:
        comparison_path = os.path.join(args.results_dir, "comparison.csv")
        if os.path.isfile(comparison_path):
            os.remove(comparison_path)
        rows = []
        for name in ("baseline", "bnn", "hybrid"):
            tag = f"compare_{name}_seed{args.seed}"
            rows.append(run_single(name, tag))
            append_comparison_row(comparison_path, rows[-1], comparison_fields)
        save_run_summary(os.path.join(args.results_dir, "comparison_summary.json"), {"runs": rows})
    else:
        tag = f"{args.run_name}_{args.model}_seed{args.seed}"
        row = run_single(args.model, tag)
        append_comparison_row(os.path.join(args.results_dir, "last_single.csv"), row, comparison_fields)


if __name__ == "__main__":
    main()
