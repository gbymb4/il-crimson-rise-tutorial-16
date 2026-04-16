import argparse

from common.config import SessionConfig
from common.pipeline import run_suite
from common.problem_exercise import build_problem_definition
from models.fpn_exercise import BiFPNClassifier
from models.se_exercise import SENet
from models.se_fpn_exercise import SEBiFPNClassifier
from models.simple_cnn import SimpleCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Run Session 16 student models.")
    parser.add_argument("--epochs",     type=int, default=5,  help="Training epochs per model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    return parser.parse_args()


def main():
    args   = parse_args()
    config = SessionConfig(epochs=args.epochs, batch_size=args.batch_size)

    model_builders = {
        "simple_cnn_baseline":          SimpleCNN,
        "se_net_exercise":              SENet,
        "bifpn_classifier_exercise":    BiFPNClassifier,
        "se_bifpn_classifier_exercise": SEBiFPNClassifier,
    }

    summary = run_suite(
        model_builders,
        problem_builder=build_problem_definition,
        suite_name="student_models",
        config=config,
    )

    print("\nSummary:")
    for name, values in summary.items():
        if values.get("status") != "ok":
            print(f"  - {name}: NOT IMPLEMENTED")
            continue
        acc  = values["val_accuracy"]
        loss = values["val_loss"]
        print(f"  - {name}: val_loss={loss:.4f},  val_accuracy={acc:.3f}  ({acc * 100:.1f}%)")


if __name__ == "__main__":
    main()
