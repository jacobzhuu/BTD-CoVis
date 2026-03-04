#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import localtime, strftime

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import FileIO  # noqa: E402
from util.covis_graph import build_covis_counts  # noqa: E402


def _edge_sort_key(edge):
    src, dst = edge
    return str(src), str(dst)


def _format_weight(weight):
    if isinstance(weight, int):
        return str(weight)
    if isinstance(weight, float) and weight.is_integer():
        return str(int(weight))
    return "{:.12g}".format(weight)


def _build_tail_decay_weight_fn(time_decay):
    def _weight(t, seq_len):
        return float(math.exp(-time_decay * (seq_len - t)))

    return _weight


def main():
    parser = argparse.ArgumentParser(description="Build co-visitation graph edgelist from train sequences.")
    parser.add_argument("--train", required=True, help="Path to train.txt")
    parser.add_argument("--max-distance", type=int, default=1, help="Max forward distance to count.")
    parser.add_argument("--directed", action="store_true", help="Build directed co-vis counts.")
    parser.add_argument(
        "--pos-weight",
        choices=("uniform", "tail_exp"),
        default="uniform",
        help="Position weighting: uniform=1, tail_exp=exp(-lambda*(L-t)).",
    )
    parser.add_argument("--time-decay", type=float, default=0.0, help="Lambda used by --pos-weight tail_exp.")
    parser.add_argument("--run-id", default="", help="Run id under runs/. Defaults to timestamp.")
    parser.add_argument("--output-root", default="runs", help="Root output directory.")
    args = parser.parse_args()

    train_path = Path(args.train)
    run_id = args.run_id.strip() or "covis_graph_{}".format(strftime("%Y%m%d_%H%M%S", localtime()))
    graph_dir = Path(args.output_root) / run_id / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    if args.pos_weight == "uniform":
        pos_weight_fn = None
    else:
        pos_weight_fn = _build_tail_decay_weight_fn(args.time_decay)

    seqs = FileIO.load_data_set(str(train_path), "sequential")
    counts = build_covis_counts(
        seqs=seqs,
        max_distance=args.max_distance,
        directed=args.directed,
        pos_weight_fn=pos_weight_fn,
    )

    edgelist_path = graph_dir / "covis_edgelist.tsv"
    ordered_edges = sorted(counts.items(), key=lambda kv: _edge_sort_key(kv[0]))
    with open(edgelist_path, "w", encoding="utf-8") as f:
        f.write("src\tdst\tweight\n")
        for (src, dst), weight in ordered_edges:
            f.write("{}\t{}\t{}\n".format(src, dst, _format_weight(weight)))

    digest = hashlib.sha256()
    for (src, dst), weight in ordered_edges:
        digest.update("{}\t{}\t{}\n".format(src, dst, _format_weight(weight)).encode("utf-8"))

    stats = {
        "train_path": str(train_path),
        "run_id": run_id,
        "directed": bool(args.directed),
        "max_distance": int(args.max_distance),
        "pos_weight": args.pos_weight,
        "time_decay": float(args.time_decay),
        "sequence_count": len(seqs),
        "interaction_count": int(sum(len(seq) for seq in seqs.values())),
        "edge_count": len(counts),
        "total_edge_weight": sum(counts.values()),
        "edge_sha256": digest.hexdigest(),
        "output_edgelist": str(edgelist_path),
    }

    stats_path = graph_dir / "graph_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, sort_keys=True)

    print("Saved:", edgelist_path)
    print("Saved:", stats_path)
    print("edge_count={} edge_sha256={}".format(stats["edge_count"], stats["edge_sha256"]))


if __name__ == "__main__":
    raise SystemExit(main())
