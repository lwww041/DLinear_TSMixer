"""Staged hyperparameter search for TSMixer experiments.

The script runs run.py many times, stores every trial in a dataset-specific
CSV, and writes a compact best-result summary chosen by validation MSE.
"""

import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


BASE_CONFIG = {
    "ETTh1": {"learning_rate": 0.0001, "dropout": 0.3, "n_block": 4, "ff_dim": 32},
    "weather": {"learning_rate": 0.0001, "dropout": 0.3, "n_block": 4, "ff_dim": 32},
    "electricity": {
        "learning_rate": 0.0001,
        "dropout": 0.3,
        "n_block": 4,
        "ff_dim": 32,
    },
}

DEFAULT_LR = [0.0001, 0.0005, 0.001, 0.005]
DEFAULT_DROPOUT = [0.1, 0.3, 0.5, 0.7]
DEFAULT_N_BLOCK = [2, 4, 8]
DEFAULT_FF_DIM = [32, 64, 128]


def parse_args():
    parser = argparse.ArgumentParser(description="Search TSMixer hyperparameters.")
    parser.add_argument("--data", required=True, choices=sorted(BASE_CONFIG))
    parser.add_argument("--pred_lens", nargs="+", type=int, default=[96, 192])
    parser.add_argument("--seq_len", type=int, default=336)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--result_dir", default="search_results")
    parser.add_argument("--keep_checkpoints", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--max_trials",
        type=int,
        default=0,
        help="Stop after N new trials. Use 0 to run all planned trials.",
    )
    return parser.parse_args()


def trial_key(row):
    return (
        str(row["data"]),
        int(row["pred_len"]),
        float(row["lr"]),
        int(row["n_block"]),
        float(row["dropout"]),
        int(row["ff_dim"]),
    )


def existing_trials(result_path):
    if not result_path.exists() or result_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(result_path)
    required = {"data", "pred_len", "lr", "n_block", "dropout", "ff_dim"}
    if not required.issubset(df.columns):
        return set()
    return {trial_key(row) for _, row in df.iterrows()}


def load_results(result_path):
    if not result_path.exists() or result_path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(result_path)


def best_config(result_path, data, pred_len, fallback):
    df = load_results(result_path)
    if df.empty or "val_mse" not in df.columns:
        return dict(fallback)
    df = df[(df["data"] == data) & (df["pred_len"] == pred_len)]
    if df.empty:
        return dict(fallback)
    row = df.sort_values("val_mse", ascending=True).iloc[0]
    return {
        "learning_rate": float(row["lr"]),
        "dropout": float(row["dropout"]),
        "n_block": int(row["n_block"]),
        "ff_dim": int(row["ff_dim"]),
    }


def planned_trials(data, pred_len, result_path):
    base = dict(BASE_CONFIG[data])

    yield dict(base)

    for learning_rate in DEFAULT_LR:
        cfg = dict(base)
        cfg["learning_rate"] = learning_rate
        yield cfg

    lr_best = best_config(result_path, data, pred_len, base)
    for dropout in DEFAULT_DROPOUT:
        cfg = dict(lr_best)
        cfg["dropout"] = dropout
        yield cfg

    regularized_best = best_config(result_path, data, pred_len, lr_best)
    for n_block, ff_dim in itertools.product(DEFAULT_N_BLOCK, DEFAULT_FF_DIM):
        cfg = dict(regularized_best)
        cfg["n_block"] = n_block
        cfg["ff_dim"] = ff_dim
        yield cfg


def run_trial(args, pred_len, cfg, result_path):
    cmd = [
        sys.executable,
        "run.py",
        "--model",
        "tsmixer",
        "--data",
        args.data,
        "--seq_len",
        str(args.seq_len),
        "--pred_len",
        str(pred_len),
        "--learning_rate",
        str(cfg["learning_rate"]),
        "--n_block",
        str(cfg["n_block"]),
        "--dropout",
        str(cfg["dropout"]),
        "--ff_dim",
        str(cfg["ff_dim"]),
        "--batch_size",
        str(args.batch_size),
        "--train_epochs",
        str(args.train_epochs),
        "--patience",
        str(args.patience),
        "--seed",
        str(args.seed),
        "--result_path",
        str(result_path),
    ]
    if not args.keep_checkpoints:
        cmd.append("--delete_checkpoint")

    print("\nRunning:", " ".join(cmd), flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


def write_summary(result_path, summary_path):
    df = load_results(result_path)
    if df.empty:
        return
    best_rows = []
    for (_, pred_len), group in df.groupby(["data", "pred_len"]):
        best_rows.append(group.sort_values("val_mse", ascending=True).iloc[0])
    summary = pd.DataFrame(best_rows)
    summary.to_csv(summary_path, index=False)


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"{args.data}_hparam_trials.csv"
    summary_path = result_dir / f"{args.data}_best_summary.csv"
    seen = existing_trials(result_path)
    new_trials = 0

    for pred_len in args.pred_lens:
        for cfg in planned_trials(args.data, pred_len, result_path):
            key = (
                args.data,
                pred_len,
                float(cfg["learning_rate"]),
                int(cfg["n_block"]),
                float(cfg["dropout"]),
                int(cfg["ff_dim"]),
            )
            if key in seen:
                print(f"Skip existing trial: {key}", flush=True)
                continue
            if args.max_trials and new_trials >= args.max_trials:
                write_summary(result_path, summary_path)
                print(f"Stopped after {new_trials} new trial(s).", flush=True)
                return
            run_trial(args, pred_len, cfg, result_path)
            seen.add(key)
            new_trials += 1
            write_summary(result_path, summary_path)

    write_summary(result_path, summary_path)
    print(f"\nTrials saved to: {result_path}", flush=True)
    print(f"Best summary saved to: {summary_path}", flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
