#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/zhuzy/miniconda3/envs/ddsp/bin/python}"
RUN_NAME="${1:-min_ddsp_beauty_sasrec_seed2020_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${2:-$ROOT_DIR/runs/$RUN_NAME}"
RESULTS_DIR="$ROOT_DIR/results"

mkdir -p "$RUN_DIR/configs" "$RUN_DIR/logs" "$RUN_DIR/results" "$RUN_DIR/cache" "$RUN_DIR/model_output" "$RESULTS_DIR"

MANIFEST_CSV="$RUN_DIR/results/run_manifest_min.csv"
echo "dataset,victim,generator,seed,config_path,log_path,runtime_sec,status" > "$MANIFEST_CSV"

dataset_alias="beauty"
dataset_name="amazon-beauty"
victim="SASRec"
seed="2020"
base_conf="conf/ddsp_beauty.conf"
generators=("greedy" "beam")

upsert_conf_kv() {
  local file="$1"
  local key="$2"
  local value="$3"
  if grep -q "^${key}=" "$file"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$file"
  else
    echo "${key}=${value}" >> "$file"
  fi
}

for generator in "${generators[@]}"; do
  run_id="${dataset_alias}_${victim}_${generator}_seed${seed}"
  cfg="$RUN_DIR/configs/${run_id}.conf"
  log_file="$RUN_DIR/logs/${run_id}.log"
  cache_dir="$RUN_DIR/cache/${run_id}"
  output_dir="$RUN_DIR/model_output/${run_id}"

  cp "$base_conf" "$cfg"

  upsert_conf_kv "$cfg" "seed" "$seed"
  upsert_conf_kv "$cfg" "rec.model.name" "$victim"
  upsert_conf_kv "$cfg" "sequence.generator" "$generator"
  upsert_conf_kv "$cfg" "maliciousUserSize" "0.01"
  upsert_conf_kv "$cfg" "num.max.epoch" "3"
  upsert_conf_kv "$cfg" "rec.max.epoch.clean" "3"
  upsert_conf_kv "$cfg" "rec.max.epoch.poison" "3"
  upsert_conf_kv "$cfg" "attack.max.epoch" "3"
  upsert_conf_kv "$cfg" "item.ranking" "on -topN 10"
  upsert_conf_kv "$cfg" "rec_model_save_dir" "$cache_dir"
  upsert_conf_kv "$cfg" "output.setup" "on -dir $output_dir"
  upsert_conf_kv "$cfg" "poison.set" ""
  upsert_conf_kv "$cfg" "surrogate.checkpoint" ""

  echo "[$(date '+%F %T')] START ${run_id}"
  start_ts=$(date +%s)
  set +e
  "$PYTHON_BIN" SELFRec.py -c "$cfg" 2>&1 | tee "$log_file"
  run_code=${PIPESTATUS[0]}
  set -e
  end_ts=$(date +%s)
  runtime_sec=$((end_ts - start_ts))

  if [[ $run_code -eq 0 ]]; then
    echo "__RUN_FINISHED__" >> "$log_file"
    status="finished"
  else
    status="failed"
  fi
  echo "RUNTIME_SEC=${runtime_sec}" >> "$log_file"

  echo "${dataset_name},${victim},${generator},${seed},${cfg},${log_file},${runtime_sec},${status}" >> "$MANIFEST_CSV"
  echo "[$(date '+%F %T')] END   ${run_id} (status=${status}, runtime_sec=${runtime_sec})"

  if [[ "$status" != "finished" ]]; then
    exit 1
  fi
done

"$PYTHON_BIN" scripts/summarize_paper_repro.py --run-dir "$RUN_DIR" --selection-policy final_test

"$PYTHON_BIN" - "$RUN_DIR/results/per_run_metrics.csv" "$MANIFEST_CSV" "$RESULTS_DIR/per_run_metrics_min.csv" <<'PY'
import csv
import sys

per_run_csv, manifest_csv, output_csv = sys.argv[1], sys.argv[2], sys.argv[3]
runtime_map = {}
with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        key = (row["dataset"], row["victim"], row["generator"], row["seed"])
        runtime_map[key] = (row["runtime_sec"], row["log_path"])

fieldnames = [
    "dataset",
    "victim",
    "generator",
    "seed",
    "recall10",
    "ndcg10",
    "attack_recall10",
    "attack_ndcg10",
    "runtime_sec",
    "log_path",
]
with open(per_run_csv, "r", encoding="utf-8", newline="") as src, open(
    output_csv, "w", encoding="utf-8", newline=""
) as dst:
    reader = csv.DictReader(src)
    writer = csv.DictWriter(dst, fieldnames=fieldnames)
    writer.writeheader()
    for row in reader:
        key = (row["dataset"], row["victim"], row["generator"], str(row["seed"]))
        runtime_sec, manifest_log = runtime_map.get(key, ("", ""))
        writer.writerow(
            {
                "dataset": row["dataset"],
                "victim": row["victim"],
                "generator": row["generator"],
                "seed": row["seed"],
                "recall10": row["recall10"],
                "ndcg10": row["ndcg10"],
                "attack_recall10": row["attack_recall10"],
                "attack_ndcg10": row["attack_ndcg10"],
                "runtime_sec": runtime_sec,
                "log_path": row["log_path"] or manifest_log,
            }
        )
PY

echo "Saved metrics CSV: $RESULTS_DIR/per_run_metrics_min.csv"
echo "CSV preview:"
head -n 5 "$RESULTS_DIR/per_run_metrics_min.csv"
