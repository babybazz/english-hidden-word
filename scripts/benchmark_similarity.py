#!/usr/bin/env python3
"""Benchmark calibrated English semantic similarity quality and >=95% reachability."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# 28 canonical English word pairs across high / medium / unrelated tiers
BENCHMARK_PAIRS: List[Tuple[str, str, str]] = [
    # High similarity (target: ~85% - 99%)
    ("raincoat", "umbrella", "HIGH"),
    ("raincoat", "poncho", "HIGH"),
    ("raincoat", "waterproof", "HIGH"),
    ("doctor", "physician", "HIGH"),
    ("doctor", "hospital", "HIGH"),
    ("doctor", "nurse", "HIGH"),
    ("volcano", "lava", "HIGH"),
    ("volcano", "eruption", "HIGH"),
    ("library", "bookstore", "HIGH"),
    ("telescope", "observatory", "HIGH"),
    ("violin", "cello", "HIGH"),
    ("glacier", "iceberg", "HIGH"),
    ("democracy", "election", "HIGH"),
    ("bakery", "pastry", "HIGH"),
    ("empathy", "compassion", "HIGH"),
    ("prejudice", "bias", "HIGH"),
    # Medium / Same-domain similarity (target: ~45% - 85%)
    ("raincoat", "storm", "MEDIUM"),
    ("raincoat", "winter", "MEDIUM"),
    ("airport", "passport", "MEDIUM"),
    ("hospital", "medicine", "MEDIUM"),
    ("democracy", "freedom", "MEDIUM"),
    ("orchestra", "melody", "MEDIUM"),
    ("compass", "map", "MEDIUM"),
    ("vaccine", "virus", "MEDIUM"),
    # Unrelated pairs (target: ~1% - 20%)
    ("raincoat", "novel", "LOW"),
    ("raincoat", "piano", "LOW"),
    ("doctor", "volcano", "LOW"),
    ("democracy", "banana", "LOW"),
    ("telescope", "bakery", "LOW"),
    ("violin", "inflation", "LOW"),
]


def common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def is_root_cheat(hidden: str, candidate: str, vocab_set: set[str]) -> bool:
    """Detect morphological inflections, shared roots, and compound word splits."""
    h = hidden.lower().strip()
    c = candidate.lower().strip()
    if h == c:
        return True

    shorter, longer = (h, c) if len(h) <= len(c) else (c, h)

    # 1. Simple inflection / suffix extensions (e.g., mirror -> mirrors, mirrored)
    if longer.startswith(shorter) and len(shorter) >= 3:
        tail = longer[len(shorter) :]
        if tail in {"s", "es", "ed", "er", "est", "ing", "ly", "al", "ic", "y", "d", "n", "r"}:
            return True

    # 2. Compound component match (e.g., raincoat -> rain / coat, airport -> air / port)
    if len(shorter) >= 3:
        if longer.startswith(shorter):
            rem = longer[len(shorter) :]
            if rem in vocab_set and len(rem) >= 4:
                return True
        if longer.endswith(shorter):
            rem = longer[: len(longer) - len(shorter)]
            if rem in vocab_set and len(rem) >= 4:
                return True

    # 3. Shared stem prefix (e.g., democracy / democratic, volcano / volcanic)
    pref = common_prefix_len(h, c)
    if pref >= 5 and (pref / len(shorter)) >= 0.68:
        return True

    # 4. Prefix/suffix substring for longer parts (>= 4 chars)
    if len(shorter) >= 4 and (longer.startswith(shorter) or longer.endswith(shorter)):
        return True

    return False


class SimilarityModel:
    """Reference Python implementation matching js/similarity-engine.js."""

    def __init__(self, repo_root: Path) -> None:
        vocab_data = json.loads((repo_root / "data" / "vocab.json").read_text(encoding="utf-8"))
        self.words: List[str] = vocab_data["words"]
        self.word_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.words)}
        self.vocab_set: set[str] = set(self.words)
        self.dims: int = int(vocab_data["dims"])
        self.cal = vocab_data["calibration"]

        raw = np.fromfile(repo_root / "data" / "vectors.bin", dtype=np.int8)
        mat = raw.reshape(len(self.words), self.dims).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.unit_mat = mat / np.where(norms > 1e-8, norms, 1.0)

        self._profile_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_profile(self, hidden: str) -> Tuple[np.ndarray, np.ndarray]:
        """Compute all cosines and monotonic calibration anchors for hidden word."""
        if hidden in self._profile_cache:
            return self._profile_cache[hidden]

        idx = self.word_to_idx[hidden]
        cosines = self.unit_mat @ self.unit_mat[idx]

        # Build non-cheat mask for valid anchors
        valid_pairs = [
            (float(cosines[i]), w)
            for i, w in enumerate(self.words)
            if i != idx and not is_root_cheat(hidden, w, self.vocab_set)
        ]
        valid_pairs.sort(key=lambda pair: -pair[0])
        sorted_desc = np.array([p[0] for p in valid_pairs], dtype=np.float32)
        n = len(sorted_desc)

        # Find 5th stem-deduplicated valid neighbor so >=5 distinct words reach >=95%
        seen_top: List[str] = []
        top5_distinct_cos = float(sorted_desc[min(4, n - 1)])
        for cos_val, cand_word in valid_pairs[:40]:
            if any(is_root_cheat(prev, cand_word, self.vocab_set) for prev in seen_top):
                continue
            seen_top.append(cand_word)
            if len(seen_top) == 5:
                top5_distinct_cos = cos_val
                break

        anchors_x = np.array(
            [
                float(sorted_desc[int(n * 0.90)]),   # p10
                float(sorted_desc[int(n * 0.50)]),   # p50
                float(sorted_desc[int(n * 0.10)]),   # p90
                float(sorted_desc[min(599, n - 1)]), # top600
                float(sorted_desc[min(179, n - 1)]), # top180
                float(sorted_desc[min(29, n - 1)]),  # top30
                top5_distinct_cos,                   # top5 distinct stems
                float(sorted_desc[0]),               # top1
            ],
            dtype=np.float32,
        )
        # Ensure strictly non-decreasing anchors
        for k in range(1, len(anchors_x)):
            if anchors_x[k] <= anchors_x[k - 1]:
                anchors_x[k] = anchors_x[k - 1] + 1e-5

        self._profile_cache[hidden] = (cosines, anchors_x)
        return cosines, anchors_x

    def score(self, hidden: str, hint: str) -> Tuple[float, float, int]:
        """Return (calibrated_pct, raw_cosine, valid_rank)."""
        h = hidden.lower().strip()
        w = hint.lower().strip()
        if h == w:
            return 100.0, 1.0, 0

        cosines, anchors_x = self._get_profile(h)
        w_idx = self.word_to_idx[w]
        raw_cos = float(cosines[w_idx])

        targets_y = np.array(self.cal["anchorTargets"], dtype=np.float32)
        min_score = float(self.cal["minScore"])
        max_distinct = float(self.cal["maxDistinctScore"])

        if raw_cos <= anchors_x[0]:
            pct = min_score + (targets_y[0] - min_score) * max(
                0.0, (raw_cos + 0.3) / (anchors_x[0] + 0.3 + 1e-6)
            )
        elif raw_cos >= anchors_x[-1]:
            extra = (raw_cos - anchors_x[-1]) / max(0.05, 1.0 - anchors_x[-1])
            pct = targets_y[-1] + extra * (max_distinct - targets_y[-1])
        else:
            pct = float(np.interp(raw_cos, anchors_x, targets_y))

        pct = max(min_score, min(max_distinct, pct))
        rank = int(np.sum(cosines > raw_cos))
        return round(pct, 1), round(raw_cos, 4), rank

    def top_neighbors(self, hidden: str, k: int = 10) -> List[Tuple[str, float, float]]:
        """Return top-k valid, stem-deduplicated neighbors with calibrated % and raw cosine."""
        h = hidden.lower().strip()
        cosines, _ = self._get_profile(h)
        order = np.argsort(cosines)[::-1]
        results: List[Tuple[str, float, float]] = []
        seen_words: List[str] = []
        for i in order:
            w = self.words[int(i)]
            if w == h or is_root_cheat(h, w, self.vocab_set):
                continue
            if any(is_root_cheat(prev, w, self.vocab_set) for prev in seen_words):
                continue
            pct, raw_cos, _ = self.score(h, w)
            results.append((w, pct, raw_cos))
            seen_words.append(w)
            if len(results) >= k:
                break
        return results


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    model = SimilarityModel(repo_root)

    print("=" * 78)
    print("  ENGLISH HIDDEN WORD — SEMANTIC SIMILARITY BENCHMARK REPORT")
    print("=" * 78)
    print(f"{'Tier':<8} {'Hidden Word':<14} {'Hint Word':<14} {'Calibrated %':>13} {'Raw Cos':>9} {'Rank':>8}")
    print("-" * 78)

    tier_scores: Dict[str, List[float]] = {"HIGH": [], "MEDIUM": [], "LOW": []}
    for hidden, hint, tier in BENCHMARK_PAIRS:
        if hidden not in model.word_to_idx or hint not in model.word_to_idx:
            print(f"MISSING WORD: {hidden} / {hint}", file=sys.stderr)
            return 1
        pct, raw_cos, rank = model.score(hidden, hint)
        tier_scores[tier].append(pct)
        print(f"{tier:<8} {hidden:<14} {hint:<14} {pct:>12.1f}% {raw_cos:>9.4f} {rank:>8}")

    print("-" * 78)
    for tier in ("HIGH", "MEDIUM", "LOW"):
        arr = tier_scores[tier]
        print(
            f"  {tier:<6} summary -> mean: {np.mean(arr):5.1f}% | "
            f"min: {np.min(arr):5.1f}% | max: {np.max(arr):5.1f}%"
        )

    # Check ALL 165 curriculum hidden words for >= 95% reachability
    packs_data = json.loads((repo_root / "data" / "packs.json").read_text(encoding="utf-8"))
    total_words = 0
    missing_words: List[str] = []
    unreachable_words: List[str] = []

    print("\nChecking >=95.0% reachability across ALL built-in classroom words...")
    for pack in packs_data["packs"]:
        for entry in pack["words"]:
            w = entry["word"].lower()
            total_words += 1
            if w not in model.word_to_idx:
                missing_words.append(w)
                continue
            top5 = model.top_neighbors(w, k=5)
            n_ge_95 = sum(1 for _, pct, _ in top5 if pct >= 95.0)
            if n_ge_95 < 5:
                unreachable_words.append(f"{w} (only {n_ge_95} >=95%)")

    print(f"  Total curriculum hidden words checked: {total_words}")
    print(f"  Missing from vocab: {len(missing_words)} {missing_words}")
    print(f"  Words with <5 reachable >=95% hints: {len(unreachable_words)} {unreachable_words}")

    # Show sample Top-5 neighborhoods for intuitive inspection
    print("\nSample Top-6 Valid Neighbors (anti-cheat applied):")
    for sample in ["raincoat", "democracy", "volcano", "bank", "pupil", "nostalgia"]:
        top6 = model.top_neighbors(sample, k=6)
        formatted = ", ".join(f"{w} ({pct:.1f}%)" for w, pct, _ in top6)
        print(f"  {sample:<11} -> {formatted}")

    # Assertions
    assert not missing_words, f"Missing words: {missing_words}"
    assert not unreachable_words, f"Unreachable >=95% words: {unreachable_words}"
    assert np.mean(tier_scores["HIGH"]) >= 82.0, "HIGH tier average too low"
    assert np.mean(tier_scores["LOW"]) <= 18.0, "LOW tier average too high"
    assert np.mean(tier_scores["HIGH"]) > np.mean(tier_scores["MEDIUM"]) > np.mean(tier_scores["LOW"])
    print("\nALL BENCHMARK CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
