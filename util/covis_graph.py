from collections import Counter


def _iter_sequences(seqs):
    if isinstance(seqs, dict):
        iterable = seqs.values()
    else:
        iterable = seqs
    for seq in iterable:
        if seq:
            yield seq


def _canonical_undirected_edge(src, dst):
    try:
        if src <= dst:
            return src, dst
        return dst, src
    except TypeError:
        src_text = str(src)
        dst_text = str(dst)
        if src_text <= dst_text:
            return src, dst
        return dst, src


def build_covis_counts(seqs, max_distance=1, directed=True, pos_weight_fn=None):
    if max_distance < 1:
        raise ValueError("max_distance must be >= 1")
    if pos_weight_fn is None:
        pos_weight_fn = lambda t, length: 1

    counts = Counter()
    for seq in _iter_sequences(seqs):
        seq_len = len(seq)
        for idx, src in enumerate(seq):
            weight = pos_weight_fn(idx + 1, seq_len)
            if weight == 0:
                continue
            for step in range(1, max_distance + 1):
                dst_idx = idx + step
                if dst_idx >= seq_len:
                    break
                dst = seq[dst_idx]
                if directed:
                    edge = (src, dst)
                else:
                    edge = _canonical_undirected_edge(src, dst)
                counts[edge] += weight
    return counts


def edge_delta(clean, poison):
    delta = Counter()
    for edge in set(clean) | set(poison):
        diff = poison.get(edge, 0) - clean.get(edge, 0)
        if diff != 0:
            delta[edge] = diff
    return delta


def topk_neighbors(counter, item, k=20, direction="out"):
    if k <= 0:
        return []
    if direction not in ("out", "in"):
        raise ValueError("direction must be 'out' or 'in'")

    neighbors = Counter()
    for (src, dst), weight in counter.items():
        if direction == "out":
            if src == item:
                neighbors[dst] += weight
        else:
            if dst == item:
                neighbors[src] += weight
    return neighbors.most_common(k)
