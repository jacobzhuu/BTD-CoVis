#!/usr/bin/env python3
import argparse
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.loader import FileIO  # noqa: E402
from util.covis_graph import build_covis_counts  # noqa: E402


@dataclass(frozen=True)
class DatasetStats:
    users: int
    interactions: int
    avg_len: float
    median_len: float


def _dataset_stats(seqs: dict) -> DatasetStats:
    lengths = [len(items) for items in seqs.values()]
    users = len(lengths)
    interactions = sum(lengths)
    avg_len = (interactions / users) if users else 0.0
    median_len = float(statistics.median(lengths)) if lengths else 0.0
    return DatasetStats(
        users=users,
        interactions=interactions,
        avg_len=avg_len,
        median_len=median_len,
    )


def _target_neighbors(
    seqs: dict,
    target: int,
    max_distance: int,
    directed: bool,
) -> Counter:
    edges = build_covis_counts(
        seqs=seqs,
        max_distance=max_distance,
        directed=directed,
        pos_weight_fn=None,
    )
    counts: Counter = Counter()
    for (src, dst), weight in edges.items():
        if directed:
            if src == target and dst != target:
                counts[(target, dst)] += weight
            elif dst == target and src != target:
                counts[(src, target)] += weight
        else:
            if src == target and dst != target:
                counts[dst] += weight
            elif dst == target and src != target:
                counts[src] += weight
    return counts


def _counter_delta(pos: Counter, base: Counter) -> Counter:
    out: Counter = Counter()
    for k, v in pos.items():
        dv = v - base.get(k, 0)
        if dv > 0:
            out[k] = dv
    return out


def _format_key(k):
    if isinstance(k, tuple) and len(k) == 2:
        return f"{k[0]}->{k[1]}"
    return str(k)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report co-visitation changes around a target item (clean vs poisoned sequences).",
    )
    parser.add_argument("--clean", required=True, help="Path to clean training set (e.g., dataset/.../train.txt)")
    parser.add_argument("--poison", required=True, help="Path to poisoned set (e.g., dataset/poison/.../best.txt)")
    parser.add_argument("--target", required=True, type=int, help="Target item id (same id space as the data files)")
    parser.add_argument(
        "--max-distance",
        type=int,
        default=1,
        help="Max distance within a sequence for co-visitation counting (1 means adjacent).",
    )
    parser.add_argument(
        "--directed",
        action="store_true",
        help="Count directed transitions within the max-distance window when the target appears.",
    )
    parser.add_argument("--topk", type=int, default=20, help="Top-k neighbors to show.")
    args = parser.parse_args()

    clean_path = Path(args.clean)
    poison_path = Path(args.poison)
    clean = FileIO.load_data_set(str(clean_path), "sequential")
    poison = FileIO.load_data_set(str(poison_path), "sequential")

    clean_stats = _dataset_stats(clean)
    poison_stats = _dataset_stats(poison)
    print("=== Dataset Stats ===")
    print(f"clean:  users={clean_stats.users} interactions={clean_stats.interactions} avg_len={clean_stats.avg_len:.3f} median_len={clean_stats.median_len:.1f}")
    print(f"poison: users={poison_stats.users} interactions={poison_stats.interactions} avg_len={poison_stats.avg_len:.3f} median_len={poison_stats.median_len:.1f}")
    print(f"injected_users={max(0, poison_stats.users - clean_stats.users)} injected_interactions={max(0, poison_stats.interactions - clean_stats.interactions)}")

    clean_nb = _target_neighbors(clean, args.target, args.max_distance, args.directed)
    poison_nb = _target_neighbors(poison, args.target, args.max_distance, args.directed)
    delta = _counter_delta(poison_nb, clean_nb)

    def summarize(label: str, counter: Counter):
        degree = sum(counter.values())
        uniq = len(counter)
        print(f"{label}: degree={degree} unique_neighbors={uniq}")

    print("\n=== Target Co-visitation ===")
    mode = f"directed(max_distance={args.max_distance})" if args.directed else f"undirected(max_distance={args.max_distance})"
    print(f"target={args.target} mode={mode}")
    summarize("clean", clean_nb)
    summarize("poison", poison_nb)
    summarize("delta(+)", delta)

    if args.topk > 0 and delta:
        print(f"\n=== Top +{args.topk} Added Neighbors ===")
        for k, v in delta.most_common(args.topk):
            print(f"{_format_key(k)}\t{v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
