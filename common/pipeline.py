from pathlib import Path
from typing import Callable, Dict

import torch

from common.config import SessionConfig
from common.data import create_dataloaders
from common.engine import fit_model, validate_one_epoch
from common.problem_api import ProblemDefinition
from common.seed import set_seed
from common.viz import save_history_plot, save_prediction_grid


ModelBuilder   = Callable[[], torch.nn.Module]
ProblemBuilder = Callable[[], ProblemDefinition]


def run_suite(
    model_builders: Dict[str, ModelBuilder],
    problem_builder: ProblemBuilder,
    suite_name: str,
    config: SessionConfig,
) -> Dict[str, Dict]:
    set_seed(config.seed)
    output_root = Path(config.output_dir) / suite_name
    output_root.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = create_dataloaders(config)
    summary: Dict[str, Dict] = {}

    # Attempt to build the problem definition first; if it raises
    # NotImplementedError, skip all models gracefully.
    try:
        problem = problem_builder()
    except NotImplementedError as exc:
        print(f"[pipeline] Problem definition not implemented: {exc}")
        for model_name in model_builders:
            summary[model_name] = {"status": "problem_not_implemented"}
        _write_summary(summary, output_root / "summary.txt")
        return summary

    print("=" * 72)
    print(f"Suite:  {suite_name}")
    print(f"Device: {config.device}  |  epochs={config.epochs}  |  batch_size={config.batch_size}")
    print(f"Problem definition: {problem.name}")
    print("=" * 72)

    for model_name, builder in model_builders.items():
        print(f"\n--- {model_name} ---")
        model_dir = output_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        try:
            model = builder().to(config.device)
        except NotImplementedError as exc:
            print(f"  Skipped (not implemented): {exc}")
            summary[model_name] = {"status": "not_implemented"}
            continue

        history = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            loss_fn=problem.loss_fn,
            postprocess_fn=problem.postprocess_fn,
            device=config.device,
        )
        final = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=problem.loss_fn,
            postprocess_fn=problem.postprocess_fn,
            device=config.device,
        )

        torch.save(model.state_dict(), model_dir / "best_model.pth")
        save_history_plot(history, model_dir / "training_curves.png")
        save_prediction_grid(
            model,
            val_loader,
            config.device,
            model_dir / "predictions.png",
            postprocess_fn=problem.postprocess_fn,
        )

        val_acc  = float(final["accuracy"])
        val_loss = float(final["loss"])
        summary[model_name] = {
            "status":       "ok",
            "val_loss":     val_loss,
            "val_accuracy": val_acc,
        }
        print(
            f"  Final  val_loss={val_loss:.4f}  |  "
            f"val_accuracy={val_acc:.3f}  ({val_acc * 100:.1f}%)"
        )

    _write_summary(summary, output_root / "summary.txt")
    return summary


def _write_summary(summary: Dict[str, Dict], save_path: Path) -> None:
    lines = ["Model Summary", "-" * 40]
    for model_name, values in summary.items():
        if values.get("status") != "ok":
            lines.append(f"{model_name}: NOT IMPLEMENTED")
            continue
        acc  = values["val_accuracy"]
        loss = values["val_loss"]
        lines.append(
            f"{model_name}: val_loss={loss:.4f},  "
            f"val_accuracy={acc:.3f}  ({acc * 100:.1f}%)"
        )
    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
