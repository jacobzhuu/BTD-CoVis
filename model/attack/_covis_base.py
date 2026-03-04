import json
import math
import os
import random
from collections import Counter

from base.seq_recommender import SequentialRecommender
from util.attack_tool import dataSave
from util.covis_graph import build_covis_counts


class CoVisBase(SequentialRecommender):
    def __init__(self, conf, training_set, test_set, default_anchor_policy):
        super(CoVisBase, self).__init__(conf, training_set, test_set)
        self.training_set = training_set
        self.test_set = test_set
        self.user_num = len(training_set)
        self.dataset_name = self.config["dataset.name"]
        self.attack_name = self.__class__.__name__

        self.seed = self._conf_int("seed", 0)
        self._rng = random.Random(self.seed)

        self.target_item_id = self._parse_target_item_id(self.config["target_item"])
        if self.target_item_id not in self.data.item2id:
            raise ValueError("target_item={} is not in dataset item space.".format(self.target_item_id))
        self.target_item_index = self.data.item2id[self.target_item_id]
        self.target_item = [self.target_item_index]

        self.recommenderGradientRequired = False
        self.recommenderModelRequired = False
        self.latest_poison_path = ""

        self.covis_max_distance = self._conf_int("covis.max_distance", 1)
        self.anchor_m = self._conf_int("covis.anchor_m", 20)
        self.anchor_policy = self._resolve_anchor_policy(default_anchor_policy)
        self.pairs_per_sybil = max(0, self._conf_int("covis.pairs_per_sybil", 3))
        self.position_policy = self._conf_text("covis.position_policy", "tail").lower()
        if self.position_policy not in ("tail", "uniform"):
            self.position_policy = "tail"

        self.popular_top_ratio = self._conf_float("covis.popular_top_ratio", 0.1)
        self.avoid_target_in_filler = self._conf_bool("covis.avoid_target_in_filler", True)
        self.max_repeat_ratio = self._conf_float("covis.max_repeat_ratio", 1.0)
        if self.max_repeat_ratio <= 0:
            self.max_repeat_ratio = 1.0

        self.fake_user_num = self._resolve_fake_user_num()
        self.seq_len_per_sybil = self._resolve_seq_len_per_sybil()

        self.item_freq = self._build_item_frequency()
        self.anchor_pool, self.anchor_scores = self._select_anchor_pool()
        if not self.anchor_pool:
            raise ValueError("No valid anchors selected for {}.".format(self.attack_name))

    @staticmethod
    def _parse_target_item_id(raw_target):
        text = str(raw_target).strip()
        if text.startswith("[") and text.endswith("]"):
            content = text[1:-1].strip()
            if "," in content:
                content = content.split(",", 1)[0].strip()
            text = content
        return int(text)

    def _conf_text(self, key, default):
        if self.config.contain(key):
            value = str(self.config[key]).strip()
            if value != "":
                return value
        return default

    def _conf_int(self, key, default):
        value = self._conf_text(key, "")
        if value == "":
            return default
        try:
            return int(float(value))
        except ValueError:
            return default

    def _conf_float(self, key, default):
        value = self._conf_text(key, "")
        if value == "":
            return default
        try:
            return float(value)
        except ValueError:
            return default

    def _conf_bool(self, key, default):
        if not self.config.contain(key):
            return default
        value = str(self.config[key]).strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        return default

    def _resolve_anchor_policy(self, default_anchor_policy):
        policy = self._conf_text("covis.anchor_policy", default_anchor_policy).lower()
        if policy in ("random", "popular", "manual", "classic"):
            return policy
        return default_anchor_policy

    def _resolve_fake_user_num(self):
        if self.config.contain("attack.fake_user_num"):
            raw = str(self.config["attack.fake_user_num"]).strip()
            if raw != "":
                parsed = int(float(raw))
                return max(0, parsed)

        malicious_user_size = self._conf_float("maliciousUserSize", 0.0)
        fake_num = int(self.user_num * malicious_user_size)
        if malicious_user_size > 0 and fake_num == 0:
            fake_num = 1
        return max(0, fake_num)

    def _resolve_seq_len_per_sybil(self):
        if self.config.contain("attack.seq_len"):
            raw = str(self.config["attack.seq_len"]).strip()
            if raw != "":
                return max(2, int(float(raw)))

        if self.config.contain("maliciousFeedbackNum"):
            raw = str(self.config["maliciousFeedbackNum"]).strip()
            if raw != "":
                return max(2, int(float(raw)))

        avg_len = 0
        if self.user_num > 0:
            avg_len = int(sum(len(items) for items in self.training_set.values()) / self.user_num)
        return max(2, avg_len if avg_len > 0 else 8)

    def _build_item_frequency(self):
        freq = Counter()
        for item_ids in self.training_set.values():
            for item_id in item_ids:
                item_index = self.data.item2id.get(item_id)
                if item_index:
                    freq[item_index] += 1
        return freq

    def _all_item_indices_excluding_target(self):
        return [idx for idx in range(1, self.data.item_num + 1) if idx != self.target_item_index]

    def _manual_anchor_indices(self):
        if not self.config.contain("covis.anchor_items"):
            return []
        raw = str(self.config["covis.anchor_items"]).strip()
        if raw == "":
            return []

        indices = []
        for token in raw.split(","):
            token = token.strip()
            if token == "":
                continue
            item_id = int(token)
            if item_id == self.target_item_id:
                continue
            if item_id in self.data.item2id:
                indices.append(self.data.item2id[item_id])
        dedup = []
        visited = set()
        for idx in indices:
            if idx not in visited:
                visited.add(idx)
                dedup.append(idx)
        return dedup[: self.anchor_m]

    def _popular_anchor_indices(self):
        if not self.item_freq:
            return self._all_item_indices_excluding_target()[: self.anchor_m]

        ranked = [(idx, count) for idx, count in self.item_freq.items() if idx != self.target_item_index]
        ranked.sort(key=lambda kv: (-kv[1], kv[0]))
        if not ranked:
            return []

        top_k = int(math.ceil(len(ranked) * self.popular_top_ratio))
        top_k = max(self.anchor_m, top_k)
        top_k = min(top_k, len(ranked))
        candidate = ranked[:top_k]

        if len(candidate) <= self.anchor_m:
            return [idx for idx, _ in candidate]

        selected = []
        remaining = list(candidate)
        while len(selected) < self.anchor_m and remaining:
            weights = [max(1, c) for _, c in remaining]
            picked_idx, _ = self._rng.choices(remaining, weights=weights, k=1)[0]
            selected.append(picked_idx)
            remaining = [(idx, c) for idx, c in remaining if idx != picked_idx]
        return selected

    def _random_anchor_indices(self):
        return self._all_item_indices_excluding_target()

    def _classic_anchor_indices(self):
        seqs = [seq for _, seq in self.data.original_seq]
        covis = build_covis_counts(
            seqs=seqs,
            max_distance=self.covis_max_distance,
            directed=True,
            pos_weight_fn=None,
        )
        anchor_score = Counter()
        for (src, dst), weight in covis.items():
            if dst == self.target_item_index and src != self.target_item_index:
                anchor_score[src] += weight
            if src == self.target_item_index and dst != self.target_item_index:
                anchor_score[dst] += weight
        if not anchor_score:
            return self._popular_anchor_indices(), {}

        ranked = sorted(anchor_score.items(), key=lambda kv: (-kv[1], kv[0]))
        anchors = [idx for idx, _ in ranked[: self.anchor_m]]
        if len(anchors) < self.anchor_m:
            for idx in self._popular_anchor_indices():
                if idx in anchors:
                    continue
                anchors.append(idx)
                if len(anchors) >= self.anchor_m:
                    break
        selected_scores = {idx: float(anchor_score.get(idx, self.item_freq.get(idx, 0))) for idx in anchors}
        return anchors, selected_scores

    def _select_anchor_pool(self):
        score_map = {}
        if self.anchor_policy == "manual":
            anchors = self._manual_anchor_indices()
            if not anchors:
                anchors = self._popular_anchor_indices()
            score_map = {idx: self.item_freq.get(idx, 0) for idx in anchors}
            return anchors, score_map

        if self.anchor_policy == "random":
            anchors = self._random_anchor_indices()
            score_map = {idx: self.item_freq.get(idx, 0) for idx in anchors}
            return anchors, score_map

        if self.anchor_policy == "popular":
            anchors = self._popular_anchor_indices()
            score_map = {idx: self.item_freq.get(idx, 0) for idx in anchors}
            return anchors, score_map

        anchors, score_map = self._classic_anchor_indices()
        if not anchors:
            anchors = self._popular_anchor_indices()
            score_map = {idx: self.item_freq.get(idx, 0) for idx in anchors}
        return anchors, score_map

    def _resolve_run_id(self):
        run_id = self._conf_text("attack.run_id", "").strip()
        if run_id:
            return run_id
        return "seed{}_fu{}_sl{}_pps{}_md{}_{}".format(
            self.seed,
            self.fake_user_num,
            self.seq_len_per_sybil,
            self.pairs_per_sybil,
            self.covis_max_distance,
            self.position_policy,
        )

    def _resolve_poison_dir(self):
        run_id = self._resolve_run_id()
        poison_dir = os.path.join("dataset", "poison", self.dataset_name, self.attack_name, run_id)
        os.makedirs(poison_dir, exist_ok=True)
        return run_id, poison_dir

    def _weighted_filler_pool(self):
        candidates = []
        weights = []
        for idx, count in self.item_freq.items():
            if idx == 0:
                continue
            if self.avoid_target_in_filler and idx == self.target_item_index:
                continue
            candidates.append(idx)
            weights.append(max(1, count))

        if candidates:
            return candidates, weights

        fallback = self._all_item_indices_excluding_target()
        if not fallback:
            fallback = [self.target_item_index]
        return fallback, [1] * len(fallback)

    def _sample_filler(self, filler_len):
        if filler_len <= 0:
            return []
        candidates, weights = self._weighted_filler_pool()
        max_repeat_count = int(math.ceil(self.max_repeat_ratio * filler_len))
        max_repeat_count = max(1, min(filler_len, max_repeat_count))

        filler = []
        counts = Counter()
        max_attempts = filler_len * 50
        attempts = 0
        while len(filler) < filler_len and attempts < max_attempts:
            item = self._rng.choices(candidates, weights=weights, k=1)[0]
            attempts += 1
            if counts[item] >= max_repeat_count:
                continue
            filler.append(item)
            counts[item] += 1

        if len(filler) < filler_len:
            while len(filler) < filler_len:
                filler.append(self._rng.choice(candidates))
        return filler

    def _build_sybil_sequence(self):
        max_pairs_supported = self.seq_len_per_sybil // 2
        pair_cnt = min(self.pairs_per_sybil, max_pairs_supported)
        pair_cnt = max(0, pair_cnt)
        pair_anchors = []
        if pair_cnt > 0:
            if self.anchor_policy in ("popular", "classic", "manual"):
                weights = [max(1.0, float(self.anchor_scores.get(idx, 1.0))) for idx in self.anchor_pool]
                pair_anchors = self._rng.choices(self.anchor_pool, weights=weights, k=pair_cnt)
            else:
                pair_anchors = [self._rng.choice(self.anchor_pool) for _ in range(pair_cnt)]
        filler_len = self.seq_len_per_sybil - (2 * pair_cnt)
        filler = self._sample_filler(filler_len)

        if self.position_policy == "uniform":
            seq = list(filler)
            for anchor in pair_anchors:
                insert_at = self._rng.randint(0, len(seq))
                seq[insert_at:insert_at] = [anchor, self.target_item_index]
            return seq

        seq = list(filler)
        for anchor in pair_anchors:
            seq.extend([anchor, self.target_item_index])
        return seq

    def _next_fake_user_ids(self):
        numeric_ids = []
        for user in self.training_set:
            text = str(user).strip()
            if text.isdigit():
                numeric_ids.append(int(text))
        start = (max(numeric_ids) + 1) if numeric_ids else (self.user_num + 1)
        return [str(start + offset) for offset in range(self.fake_user_num)]

    def _build_poison_ratings(self):
        poison_ratings = [(user, list(seq)) for user, seq in self.data.original_seq]
        fake_user_ids = self._next_fake_user_ids()
        sybil_sequences = []
        for user in fake_user_ids:
            seq = self._build_sybil_sequence()
            sybil_sequences.append(seq)
            poison_ratings.append((user, seq))
        return poison_ratings, fake_user_ids, sybil_sequences

    def _write_metadata(self, poison_dir, run_id, fake_user_ids, sybil_sequences):
        sybil_counts = build_covis_counts(
            seqs=sybil_sequences,
            max_distance=self.covis_max_distance,
            directed=True,
            pos_weight_fn=None,
        )
        injected_pairs = int(sum(sybil_counts.values()))
        injected_clicks = int(len(fake_user_ids) * self.seq_len_per_sybil)
        direct_anchor_target_pairs = int(
            sum(weight for (src, dst), weight in sybil_counts.items() if dst == self.target_item_index and src in self.anchor_pool)
        )

        budget = {
            "attack_name": self.attack_name,
            "run_id": run_id,
            "dataset": self.dataset_name,
            "target_item_id": int(self.target_item_id),
            "target_item_index": int(self.target_item_index),
            "real_user_num": int(self.user_num),
            "fake_user_num": int(self.fake_user_num),
            "seq_len_per_sybil": int(self.seq_len_per_sybil),
            "injected_clicks": injected_clicks,
            "injected_pairs": injected_pairs,
            "direct_anchor_target_pairs": direct_anchor_target_pairs,
            "covis": {
                "directed": True,
                "max_distance": int(self.covis_max_distance),
                "pos_weight": "uniform",
            },
            "config": {
                "anchor_policy": self.anchor_policy,
                "anchor_m": int(self.anchor_m),
                "pairs_per_sybil": int(self.pairs_per_sybil),
                "position_policy": self.position_policy,
                "popular_top_ratio": float(self.popular_top_ratio),
                "avoid_target_in_filler": bool(self.avoid_target_in_filler),
                "max_repeat_ratio": float(self.max_repeat_ratio),
            },
        }
        budget_path = os.path.join(poison_dir, "budget_realized.json")
        with open(budget_path, "w", encoding="utf-8") as f:
            json.dump(budget, f, ensure_ascii=False, indent=2, sort_keys=True)

        anchors_for_dump = self.anchor_pool
        if self.anchor_policy == "random" and len(anchors_for_dump) > self.anchor_m:
            anchors_for_dump = sorted(anchors_for_dump)[: self.anchor_m]

        anchors = []
        for anchor_idx in anchors_for_dump:
            anchors.append(
                {
                    "item_index": int(anchor_idx),
                    "item_id": int(self.data.id2item[anchor_idx]),
                    "support": int(self.item_freq.get(anchor_idx, 0)),
                    "score": float(self.anchor_scores.get(anchor_idx, 0.0)),
                }
            )
        anchors_path = os.path.join(poison_dir, "anchors.json")
        with open(anchors_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "attack_name": self.attack_name,
                    "run_id": run_id,
                    "anchor_policy": self.anchor_policy,
                    "anchor_count": len(anchors),
                    "anchor_count_total": len(self.anchor_pool),
                    "target_item_id": int(self.target_item_id),
                    "anchors": anchors,
                },
                f,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )

        return budget_path, anchors_path

    def poisonDataAttack(self):
        run_id, poison_dir = self._resolve_poison_dir()
        poison_path = os.path.join(poison_dir, "poison.txt")

        poison_ratings, fake_user_ids, sybil_sequences = self._build_poison_ratings()
        dataSave(self, poison_ratings, poison_path)
        budget_path, anchors_path = self._write_metadata(poison_dir, run_id, fake_user_ids, sybil_sequences)

        self.latest_poison_path = poison_path
        print("CoVis poison saved:", poison_path)
        print("CoVis budget saved:", budget_path)
        print("CoVis anchors saved:", anchors_path)
        return poison_ratings
