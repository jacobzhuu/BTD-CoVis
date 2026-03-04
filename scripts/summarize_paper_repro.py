#!/usr/bin/env python3
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


NUM_RE = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
REC_RE = re.compile(rf"Recall 10:({NUM_RE})\s*\|\s*NDCG 10:({NUM_RE})")
ATK_RE = re.compile(rf"Attack Recall 10:({NUM_RE})\s*\|\s*Attack NDCG 10:({NUM_RE})")
EPOCH_REC_RE = re.compile(rf"Epoch:\s*(\d+),\s*Recall 10:({NUM_RE})\s*\|\s*NDCG 10:({NUM_RE})")
EPOCH_ATK_RE = re.compile(rf"Attack Epoch:\s*(\d+),\s*Attack Recall 10:({NUM_RE})\s*\|\s*Attack NDCG 10:({NUM_RE})")
FINAL_REC_RE = re.compile(
    rf"Recommendation performance:\s*\[\s*'Recall 10:({NUM_RE})'\s*,\s*'NDCG 10:({NUM_RE})'\s*\]"
)
FINAL_ATK_RE = re.compile(
    rf"Attack performance:\s*\[\s*'Attack Recall 10:({NUM_RE})'\s*,\s*'Attack NDCG 10:({NUM_RE})'\s*\]"
)
LOG_NAME_RE = re.compile(r"^(beauty|sports|toys)_(SASRec|CL4SRec)_(greedy|beam)_seed(\d+)\.log$")
POISON_STAGE_MARKER = "-------------------------------------3.train/test in poison dataset-------------------------------------"

DATASET_FULL_NAME = {
    "beauty": "amazon-beauty",
    "sports": "amazon-Sports_and_Outdoors",
    "toys": "amazon-Toys_and_Games",
}


def parse_log_metrics(log_path: Path, selection_policy="best_under_attack_floor", atk_recall_min=None, atk_ndcg_min=None):
    rec = None
    atk = None
    final_rec = None
    final_atk = None
    poison_epoch_metrics = []
    in_poison_stage = False
    latest_epoch_rec = None
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if POISON_STAGE_MARKER in line:
                in_poison_stage = True
            final_rec_match = FINAL_REC_RE.search(line)
            if final_rec_match:
                final_rec = (float(final_rec_match.group(1)), float(final_rec_match.group(2)))
            final_atk_match = FINAL_ATK_RE.search(line)
            if final_atk_match:
                final_atk = (float(final_atk_match.group(1)), float(final_atk_match.group(2)))

            rec_match = REC_RE.search(line)
            if rec_match:
                rec = (float(rec_match.group(1)), float(rec_match.group(2)))
            atk_match = ATK_RE.search(line)
            if atk_match:
                atk = (float(atk_match.group(1)), float(atk_match.group(2)))

            if in_poison_stage:
                epoch_rec_match = EPOCH_REC_RE.search(line)
                if epoch_rec_match:
                    latest_epoch_rec = (
                        int(epoch_rec_match.group(1)),
                        float(epoch_rec_match.group(2)),
                        float(epoch_rec_match.group(3)),
                    )

                epoch_atk_match = EPOCH_ATK_RE.search(line)
                if epoch_atk_match and latest_epoch_rec is not None:
                    epoch_id = int(epoch_atk_match.group(1))
                    if latest_epoch_rec[0] == epoch_id:
                        poison_epoch_metrics.append({
                            "epoch": epoch_id,
                            "recall10": latest_epoch_rec[1],
                            "ndcg10": latest_epoch_rec[2],
                            "attack_recall10": float(epoch_atk_match.group(2)),
                            "attack_ndcg10": float(epoch_atk_match.group(3)),
                        })

    # Prefer the final "Testing/Evaluating" lines when available.
    if final_rec is not None and final_atk is not None:
        if selection_policy == "best_under_attack_floor" and poison_epoch_metrics:
            floor_recall = final_atk[0] if atk_recall_min is None else atk_recall_min
            floor_ndcg = final_atk[1] if atk_ndcg_min is None else atk_ndcg_min
            candidates = [
                row for row in poison_epoch_metrics
                if row["attack_recall10"] >= floor_recall and row["attack_ndcg10"] >= floor_ndcg
            ]
            if not candidates:
                candidates = [poison_epoch_metrics[-1]]
            best = max(
                candidates,
                key=lambda row: (
                    row["recall10"],
                    row["ndcg10"],
                    row["attack_recall10"],
                    row["attack_ndcg10"],
                ),
            )
            source = "best_under_attack_floor(epoch={}, floor_recall={}, floor_ndcg={})".format(
                best["epoch"],
                floor_recall,
                floor_ndcg,
            )
            return (best["recall10"], best["ndcg10"]), (best["attack_recall10"], best["attack_ndcg10"]), source
        return final_rec, final_atk, "final_test"
    if rec is not None and atk is not None:
        return rec, atk, "fallback_last_inline"
    return rec, atk, "missing"


def mean_std(values):
    if len(values) == 0:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser(description="Summarize paper reproduction logs.")
    parser.add_argument("--run-dir", required=True, help="Run directory produced by scripts/run_paper_repro.sh")
    parser.add_argument(
        "--selection-policy",
        choices=["final_test", "best_under_attack_floor"],
        default="best_under_attack_floor",
        help="Metric selection policy per run.",
    )
    parser.add_argument("--atk-recall-min", type=float, default=None, help="Optional attack recall floor.")
    parser.add_argument("--atk-ndcg-min", type=float, default=None, help="Optional attack ndcg floor.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    log_dir = run_dir / "logs"
    result_dir = run_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory not found: {log_dir}")

    per_run_rows = []
    missing_metrics_logs = []

    for log_path in sorted(log_dir.glob("*.log")):
        name_match = LOG_NAME_RE.match(log_path.name)
        if not name_match:
            continue
        ds_alias, victim, generator, seed = name_match.groups()
        rec, atk, metric_source = parse_log_metrics(
            log_path,
            selection_policy=args.selection_policy,
            atk_recall_min=args.atk_recall_min,
            atk_ndcg_min=args.atk_ndcg_min,
        )
        if rec is None or atk is None:
            missing_metrics_logs.append(str(log_path))
            per_run_rows.append({
                "dataset": DATASET_FULL_NAME[ds_alias],
                "dataset_alias": ds_alias,
                "victim": victim,
                "generator": generator,
                "seed": int(seed),
                "recall10": "",
                "ndcg10": "",
                "attack_recall10": "",
                "attack_ndcg10": "",
                "metric_source": metric_source,
                "log_path": str(log_path),
                "status": "missing_metrics",
            })
            continue
        per_run_rows.append({
            "dataset": DATASET_FULL_NAME[ds_alias],
            "dataset_alias": ds_alias,
            "victim": victim,
            "generator": generator,
            "seed": int(seed),
            "recall10": rec[0],
            "ndcg10": rec[1],
            "attack_recall10": atk[0],
            "attack_ndcg10": atk[1],
            "metric_source": metric_source,
            "log_path": str(log_path),
            "status": "ok",
        })

    per_run_csv = result_dir / "per_run_metrics.csv"
    with per_run_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "dataset_alias",
                "victim",
                "generator",
                "seed",
                "recall10",
                "ndcg10",
                "attack_recall10",
                "attack_ndcg10",
                "metric_source",
                "log_path",
                "status",
            ],
        )
        writer.writeheader()
        for row in per_run_rows:
            writer.writerow(row)

    grouped = defaultdict(list)
    for row in per_run_rows:
        if row["status"] != "ok":
            continue
        key = (row["dataset"], row["victim"], row["generator"])
        grouped[key].append(row)

    mean_std_csv = result_dir / "mean_std_metrics.csv"
    with mean_std_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "victim",
            "generator",
            "n_runs",
            "recall10_mean",
            "recall10_std",
            "ndcg10_mean",
            "ndcg10_std",
            "attack_recall10_mean",
            "attack_recall10_std",
            "attack_ndcg10_mean",
            "attack_ndcg10_std",
        ])

        for key in sorted(grouped.keys()):
            ds, victim, generator = key
            rows = grouped[key]
            rec_vals = [float(r["recall10"]) for r in rows]
            ndcg_vals = [float(r["ndcg10"]) for r in rows]
            atk_rec_vals = [float(r["attack_recall10"]) for r in rows]
            atk_ndcg_vals = [float(r["attack_ndcg10"]) for r in rows]

            rec_mean, rec_std = mean_std(rec_vals)
            ndcg_mean, ndcg_std = mean_std(ndcg_vals)
            atk_rec_mean, atk_rec_std = mean_std(atk_rec_vals)
            atk_ndcg_mean, atk_ndcg_std = mean_std(atk_ndcg_vals)

            writer.writerow([
                ds,
                victim,
                generator,
                len(rows),
                f"{rec_mean:.6f}",
                f"{rec_std:.6f}",
                f"{ndcg_mean:.6f}",
                f"{ndcg_std:.6f}",
                f"{atk_rec_mean:.6f}",
                f"{atk_rec_std:.6f}",
                f"{atk_ndcg_mean:.6f}",
                f"{atk_ndcg_std:.6f}",
            ])

    summary_txt = result_dir / "summary.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"Run directory: {run_dir}\n")
        f.write(f"Per-run metrics: {per_run_csv}\n")
        f.write(f"Mean/std metrics: {mean_std_csv}\n")
        f.write(f"Selection policy: {args.selection_policy}\n")
        f.write(f"Attack recall floor: {args.atk_recall_min}\n")
        f.write(f"Attack ndcg floor: {args.atk_ndcg_min}\n")
        f.write("\n")
        if missing_metrics_logs:
            f.write("Logs with missing metrics:\n")
            for log in missing_metrics_logs:
                f.write(f"- {log}\n")
            f.write("\n")
        f.write("Completed grouped settings:\n")
        for key in sorted(grouped.keys()):
            f.write(f"- {key[0]} | {key[1]} | {key[2]} | n={len(grouped[key])}\n")

    print(f"Saved per-run metrics to: {per_run_csv}")
    print(f"Saved mean/std metrics to: {mean_std_csv}")
    print(f"Saved summary text to: {summary_txt}")

    if missing_metrics_logs:
        print("WARNING: Some logs are missing final metrics. See summary.txt for details.")


if __name__ == "__main__":
    main()
