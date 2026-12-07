from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = (
    PROJECT_ROOT
    / "configs"
    / "core72"
)

STATUS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "core72"
    / "experiment_status.csv"
)


def timestamp():
    return datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def load_config(
    path: Path,
):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)


def append_status(
    config_name: str,
    output_dir: str,
    stage: str,
    status: str,
    seconds: float,
    message: str = "",
):

    STATUS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = STATUS_PATH.exists()

    with open(
        STATUS_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        if not exists:
            writer.writerow(
                [
                    "timestamp",
                    "config",
                    "output_dir",
                    "stage",
                    "status",
                    "seconds",
                    "message",
                ]
            )

        writer.writerow(
            [
                timestamp(),
                config_name,
                output_dir,
                stage,
                status,
                f"{seconds:.2f}",
                message,
            ]
        )


def run_command(
    command,
    log_path: Path,
    env,
):

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        log_path,
        "a",
        encoding="utf-8",
    ) as log:

        log.write(
            "\n"
            + "=" * 72
            + "\n"
        )

        log.write(
            f"{timestamp()}\n"
        )

        log.write(
            "COMMAND: "
            + " ".join(command)
            + "\n"
        )

        log.write(
            "=" * 72
            + "\n"
        )

        log.flush()

        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert process.stdout is not None

        for line in process.stdout:

            print(
                line,
                end="",
                flush=True,
            )

            log.write(line)
            log.flush()

        return process.wait()


def count_completed(
    configs,
):

    completed = 0

    for config_path in configs:

        cfg = load_config(
            config_path
        )

        output_dir = (
            PROJECT_ROOT
            / cfg["output_dir"]
        )

        evaluation_path = (
            output_dir
            / "evaluation.json"
        )

        if evaluation_path.exists():
            completed += 1

    return completed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-runs",
        type=int,
        default=1,
        help=(
            "Maximum number of NEW unfinished "
            "experiments to run in this session. "
            "Completed experiments do not count."
        ),
    )

    args = parser.parse_args()

    configs = sorted(
        CONFIG_DIR.glob(
            "*.yaml"
        )
    )

    if len(configs) != 72:

        raise RuntimeError(
            f"Expected 72 configs in "
            f"{CONFIG_DIR}, "
            f"found {len(configs)}."
        )

    # ========================================================
    # CPU thread limits
    # ========================================================

    env = os.environ.copy()

    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["BLIS_NUM_THREADS"] = "1"

    completed_before = count_completed(
        configs
    )

    print()
    print("=" * 72)
    print("CORE72 SESSION RUNNER")
    print("=" * 72)

    print(
        "Total experiments:",
        len(configs),
    )

    print(
        "Already completed:",
        completed_before,
    )

    print(
        "Remaining:",
        len(configs)
        - completed_before,
    )

    print(
        "New models this session:",
        args.max_runs,
    )

    print(
        "Execution: SEQUENTIAL"
    )

    print(
        "GPU jobs simultaneously: 1"
    )

    print("=" * 72)
    print()

    new_runs = 0

    for index, config_path in enumerate(
        configs,
        start=1,
    ):

        # Stop only after requested number
        # of NEW experiments has finished.
        if (
            new_runs
            >= args.max_runs
        ):
            break

        cfg = load_config(
            config_path
        )

        output_dir = (
            PROJECT_ROOT
            / cfg["output_dir"]
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        best_path = (
            output_dir
            / "best.pt"
        )

        test_metrics_path = (
            output_dir
            / "test_metrics.json"
        )

        evaluation_path = (
            output_dir
            / "evaluation.json"
        )

        log_path = (
            output_dir
            / "run.log"
        )

        # ====================================================
        # Skip finished experiments WITHOUT counting them
        # toward --max-runs
        # ====================================================

        if evaluation_path.exists():
            continue

        new_runs += 1

        completed_now = count_completed(
            configs
        )

        print()
        print("=" * 72)

        print(
            f"CORE MODEL {completed_now + 1}/72"
        )

        print(
            f"Config position: {index}/72"
        )

        print(
            "Config:",
            config_path.name,
        )

        print(
            "Output:",
            output_dir,
        )

        print("=" * 72)

        experiment_start = (
            time.perf_counter()
        )

        # ====================================================
        # TRAIN
        # ====================================================

        if not (
            best_path.exists()
            and test_metrics_path.exists()
        ):

            print()
            print(
                "STAGE 1/2: TRAINING"
            )

            train_start = (
                time.perf_counter()
            )

            train_cmd = [
                sys.executable,
                "train.py",
                "--config",
                str(config_path),
            ]

            code = run_command(
                train_cmd,
                log_path,
                env,
            )

            train_seconds = (
                time.perf_counter()
                - train_start
            )

            if code != 0:

                append_status(
                    config_path.name,
                    str(output_dir),
                    "train",
                    "failed",
                    train_seconds,
                    f"exit_code={code}",
                )

                print()
                print(
                    "TRAINING FAILED."
                )

                print(
                    "The session has stopped."
                )

                sys.exit(code)

            if not best_path.exists():

                raise RuntimeError(
                    "Training returned success "
                    "but best.pt was not created."
                )

            if not test_metrics_path.exists():

                raise RuntimeError(
                    "Training returned success "
                    "but test_metrics.json "
                    "was not created."
                )

            append_status(
                config_path.name,
                str(output_dir),
                "train",
                "complete",
                train_seconds,
            )

        else:

            print()
            print(
                "Training already complete."
            )

        # ====================================================
        # EVALUATE
        # ====================================================

        if not evaluation_path.exists():

            print()
            print(
                "STAGE 2/2: POLICY-AWARE EVALUATION"
            )

            eval_start = (
                time.perf_counter()
            )

            eval_cmd = [
                sys.executable,
                "evaluate.py",
                "--config",
                str(config_path),
                "--checkpoint",
                str(best_path),
            ]

            code = run_command(
                eval_cmd,
                log_path,
                env,
            )

            eval_seconds = (
                time.perf_counter()
                - eval_start
            )

            if code != 0:

                append_status(
                    config_path.name,
                    str(output_dir),
                    "evaluation",
                    "failed",
                    eval_seconds,
                    f"exit_code={code}",
                )

                print()
                print(
                    "EVALUATION FAILED."
                )

                print(
                    "The session has stopped."
                )

                sys.exit(code)

            if not evaluation_path.exists():

                raise RuntimeError(
                    "Evaluation returned success "
                    "but evaluation.json "
                    "was not created."
                )

            append_status(
                config_path.name,
                str(output_dir),
                "evaluation",
                "complete",
                eval_seconds,
            )

        experiment_seconds = (
            time.perf_counter()
            - experiment_start
        )

        completed_after = count_completed(
            configs
        )

        print()
        print("=" * 72)

        print(
            "MODEL COMPLETE"
        )

        print(
            f"Completed: "
            f"{completed_after}/72"
        )

        print(
            f"Remaining: "
            f"{72 - completed_after}"
        )

        print(
            "This model took:",
            f"{experiment_seconds / 60:.1f} minutes",
        )

        print("=" * 72)

    completed_final = count_completed(
        configs
    )

    print()
    print("=" * 72)
    print("SESSION FINISHED")
    print("=" * 72)

    print(
        "New models completed "
        "this session:",
        new_runs,
    )

    print(
        "Overall completed:",
        f"{completed_final}/72",
    )

    print(
        "Overall remaining:",
        72 - completed_final,
    )

    print()

    if completed_final < 72:

        print(
            "You can now take a break, "
            "sleep, or shut down the laptop."
        )

        print()

        print(
            "When ready, run the SAME command "
            "to continue with the next model:"
        )

        print()

        print(
            "python scripts\\run_core72.py --max-runs 1"
        )

    else:

        print(
            "ALL 72 CORE MODELS COMPLETE."
        )

    print("=" * 72)


if __name__ == "__main__":
    main()