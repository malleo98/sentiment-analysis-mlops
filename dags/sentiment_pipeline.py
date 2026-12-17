"""Orchestrate data preparation, evaluation, and model retraining."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow.sdk import dag, get_current_context, task

# Airflow and the ML scripts use separate virtual environments.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
RUNS_DIR = PROJECT_ROOT / "artifacts" / "airflow-runs"


def run_pipeline_step(step: str, result_file: Path, arguments: list[str]) -> dict:
    """Run an ML step in its environment and read its compact JSON result."""
    if not ML_PYTHON.is_file():
        raise FileNotFoundError(f"ML environment not found: {ML_PYTHON}")

    command = [
        str(ML_PYTHON),
        "-m",
        "scripts.run_pipeline_step",
        step,
        "--result-file",
        str(result_file),
        *arguments,
    ]

    # A nonzero exit code fails the Airflow task.
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    with result_file.open(encoding="utf-8") as file:
        return json.load(file)


@dag(
    dag_id="sentiment_pipeline",
    # Run the demonstration workflow once a week.
    schedule="@weekly",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["sentiment", "mlops"],
)
def sentiment_pipeline():
    """Prepare data, evaluate the current model, and test a candidate."""

    @task
    def prepare_data() -> dict:
        """Create separate dataset samples for this DAG run."""
        context = get_current_context()
        run_id = context["dag_run"].run_id

        # Hash the run ID to obtain a short, filesystem-safe directory name.
        run_key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
        run_dir = RUNS_DIR / run_key
        dataset_dir = run_dir / "dataset"
        result_file = run_dir / "prepare-result.json"

        result = run_pipeline_step(
            step="prepare",
            result_file=result_file,
            arguments=["--dataset-dir", str(dataset_dir)],
        )

        # Only paths and provenance are passed through Airflow.
        result["run_dir"] = str(run_dir)
        print(f"Prepared data for run: {run_id}")
        return result

    @task
    def evaluate_current(data_result: dict) -> dict:
        """Evaluate the pinned model using this run's validation sample."""
        run_dir = Path(data_result["run_dir"])
        result_file = run_dir / "baseline-result.json"

        result = run_pipeline_step(
            step="evaluate",
            result_file=result_file,
            arguments=[
                "--validation-file",
                data_result["validation_file"],
            ],
        )

        print(f"Current model macro-F1: {result['macro_f1']:.4f}")

        # The report identifies the validation sample as well as the score.
        return {
            "run_dir": str(run_dir),
            "train_file": data_result["train_file"],
            "validation_file": data_result["validation_file"],
            "baseline_file": str(result_file),
            "baseline_macro_f1": result["macro_f1"],
        }

    @task
    def train_candidate(evaluation_result: dict) -> dict:
        """Train a candidate model using this run's training sample."""
        run_dir = Path(evaluation_result["run_dir"])
        candidate_dir = run_dir / "candidate-model"
        result_file = run_dir / "training-result.json"

        run_pipeline_step(
            step="train",
            result_file=result_file,
            arguments=[
                "--train-file",
                evaluation_result["train_file"],
                "--candidate-dir",
                str(candidate_dir),
            ],
        )

        print(f"Candidate model saved to: {candidate_dir}")

        # Pass the candidate path and baseline information to evaluation.
        return {
            **evaluation_result,
            "candidate_dir": str(candidate_dir),
        }

    @task
    def evaluate_candidate(training_result: dict) -> dict:
        """Record whether the candidate merits an independent review."""
        run_dir = Path(training_result["run_dir"])
        result_file = run_dir / "candidate-result.json"

        result = run_pipeline_step(
            step="evaluate-candidate",
            result_file=result_file,
            arguments=[
                "--validation-file",
                training_result["validation_file"],
                "--candidate-dir",
                training_result["candidate_dir"],
                "--baseline-file",
                training_result["baseline_file"],
            ],
        )

        baseline_f1 = result["baseline_macro_f1"]
        candidate_f1 = result["macro_f1"]

        print(f"Current model macro-F1: {baseline_f1:.4f}")
        print(f"Candidate model macro-F1: {candidate_f1:.4f}")

        print(f"Macro-F1 change: {result['macro_f1_delta']:+.4f}")
        print(
            f"Decision: {result['decision']} (minimum gain: {result['minimum_gain']})"
        )

        # A review still requires independent data and explicit approval.
        return {
            "baseline_macro_f1": baseline_f1,
            "candidate_macro_f1": candidate_f1,
            "macro_f1_delta": result["macro_f1_delta"],
            "decision": result["decision"],
            "candidate_dir": training_result["candidate_dir"],
        }

    # Passing each result to the next task establishes their execution order.
    prepared_data = prepare_data()
    current_evaluation = evaluate_current(prepared_data)
    trained_candidate = train_candidate(current_evaluation)
    evaluate_candidate(trained_candidate)


sentiment_pipeline()
