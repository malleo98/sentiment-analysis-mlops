"""Run one ML pipeline step and save its result for the orchestrator."""

import argparse
import json
from pathlib import Path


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

    # Store only metadata and metrics here; model weights and dataset samples
    # remain in their own files.
    result_file = args.result_file.resolve()
    result_file.parent.mkdir(parents=True, exist_ok=True)

    with result_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"\nStep result saved to: {result_file}")


if __name__ == "__main__":
    main()
