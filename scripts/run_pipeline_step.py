"""Run one ML pipeline step and save its result for the orchestrator."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

# An absolute gain of two macro-F1 points triggers a review in this demo.
MIN_GAIN = Decimal("0.02")


def compare_models(baseline: dict, candidate: dict) -> dict:
    """Recommend a review only for a clear gain on the same validation sample."""
    if (
        baseline["validation_file"] != candidate["validation_file"]
        or baseline["example_count"] != candidate["example_count"]
        or baseline["example_count"] <= 0
    ):
        raise ValueError("Both models must use the same nonempty validation sample")

    # Compare unrounded scores. Decimal keeps a gain of exactly 0.02 inclusive.
    current = Decimal(str(baseline["macro_f1"]))
    proposed = Decimal(str(candidate["macro_f1"]))
    for score in (current, proposed):
        if not score.is_finite() or not 0 <= score <= 1:
            raise ValueError("Macro-F1 must be between 0 and 1")

    gain = proposed - current
    # TweetEval alone cannot justify replacing the model served by the API.
    return {
        "baseline_macro_f1": float(current),
        "macro_f1_delta": float(gain),
        "minimum_gain": float(MIN_GAIN),
        "decision": "review_candidate" if gain >= MIN_GAIN else "keep_current",
    }


def main():
    """Execute the requested step and write a compact JSON result."""
    parser = argparse.ArgumentParser(
        description="Run one step of the sentiment ML pipeline."
    )

    parser.add_argument(
        "step",
        choices=["prepare", "evaluate", "train", "evaluate-candidate"],
        help="Pipeline step to execute.",
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        required=True,
        help="JSON file where the step result will be written.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Output directory for prepared dataset samples.",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        help="Prepared training JSON file.",
    )
    parser.add_argument(
        "--validation-file",
        type=Path,
        help="Prepared validation JSON file.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        help="Directory used to save or load a candidate model.",
    )
    parser.add_argument(
        "--baseline-file",
        type=Path,
        help="Compare the candidate with this run's baseline evaluation JSON.",
    )

    args = parser.parse_args()

    # Import each operation only when needed. Airflow runs this script using
    # the project's ML environment, where these dependencies are installed.
    if args.step == "prepare":
        if args.dataset_dir is None:
            parser.error("--dataset-dir is required for prepare")

        from scripts.prepare_dataset import prepare_dataset

        result = prepare_dataset(output_dir=args.dataset_dir.resolve())

    elif args.step == "evaluate":
        if args.validation_file is None:
            parser.error("--validation-file is required for evaluate")

        from scripts.evaluate_model import evaluate_model

        result = evaluate_model(validation_file=args.validation_file.resolve())

    elif args.step == "train":
        if args.train_file is None or args.candidate_dir is None:
            parser.error("--train-file and --candidate-dir are required for train")

        from scripts.train_model import train_model

        result = train_model(
            train_file=args.train_file.resolve(),
            candidate_dir=args.candidate_dir.resolve(),
        )

    else:
        if args.validation_file is None or args.candidate_dir is None:
            parser.error(
                "--validation-file and --candidate-dir are required "
                "for evaluate-candidate"
            )

        from scripts.evaluate_candidate import evaluate_candidate

        result = evaluate_candidate(
            candidate_dir=args.candidate_dir.resolve(),
            validation_file=args.validation_file.resolve(),
        )

        # Airflow supplies the baseline. Standalone evaluation is still possible.
        if args.baseline_file is not None:
            with args.baseline_file.open(encoding="utf-8") as file:
                baseline = json.load(file)
            result.update(compare_models(baseline, result))

    # Store only metadata and metrics here; model weights and dataset samples
    # remain in their own files.
    result_file = args.result_file.resolve()
    result_file.parent.mkdir(parents=True, exist_ok=True)

    with result_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"\nStep result saved to: {result_file}")


if __name__ == "__main__":
    main()
