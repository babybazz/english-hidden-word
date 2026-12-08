#!/usr/bin/env python3
"""v3.5 Benchmark: 3-Axis + ConceptNet 5.7 English Similarity, 300-Word >=95% Reachability & Common-Noun Hygiene."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

POS_NOUN: int = 1 << 0
POS_PRIMARY_NOUN: int = 1 << 4
POS_PROPER_NOUN: int = 1 << 5

# 30 canonical English common-noun pairs across HIGH / MEDIUM / LOW tiers
BENCHMARK_PAIRS: List[Tuple[str, str, str]] = [
    # High similarity (common singular nouns)
    ("raincoat", "overcoat", "HIGH"),
    ("raincoat", "poncho", "HIGH"),
    ("raincoat", "umbrella", "HIGH"),
    ("doctor", "physician", "HIGH"),
    ("doctor", "hospital", "HIGH"),
    ("doctor", "nurse", "HIGH"),
    ("volcano", "lava", "HIGH"),
    ("volcano", "eruption", "HIGH"),
    ("library", "bookstore", "HIGH"),
    ("telescope", "observatory", "HIGH"),
    ("violin", "cello", "HIGH"),
    ("glacier", "iceberg", "HIGH"),
    ("democracy", "republic", "HIGH"),
    ("bakery", "pastry", "HIGH"),
    ("empathy", "compassion", "HIGH"),
    ("prejudice", "bias", "HIGH"),
    # Medium / Same-scene & contextual similarity
    ("raincoat", "storm", "MEDIUM"),
    ("raincoat", "winter", "MEDIUM"),
    ("airport", "passport", "MEDIUM"),
    ("hospital", "medicine", "MEDIUM"),
    ("democracy", "freedom", "MEDIUM"),
    ("orchestra", "melody", "MEDIUM"),
    ("compass", "map", "MEDIUM"),
    ("vaccine", "virus", "MEDIUM"),
    # Unrelated pairs (must stay cleanly low)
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
    h = hidden.lower().strip()
    c = candidate.lower().strip()
    if h == c:
        return True

    shorter, longer = (h, c) if len(h) <= len(c) else (c, h)

    if longer.startswith(shorter) and len(shorter) >= 3:
        tail = longer[len(shorter) :]
        if tail in {"s", "es", "ed", "er", "est", "ing", "ly", "al", "ic", "y", "d", "n", "r"}:
            return True

    if len(shorter) >= 3:
        if longer.startswith(shorter):
            rem = longer[len(shorter) :]
            if rem in vocab_set and len(rem) >= 4:
                return True
        if longer.endswith(shorter):
            rem = longer[: len(longer) - len(shorter)]
            if rem in vocab_set and len(rem) >= 4:
                return True

    pref = common_prefix_len(h, c)
    if pref >= 5 and (pref / len(shorter)) >= 0.68:
        return True

    if len(shorter) >= 4 and (longer.startswith(shorter) or longer.endswith(shorter)):
        return True

    return False


class SimilarityModelV3:
    """Reference Python v3.0 3-Axis implementation matching js/similarity-engine.js."""

    def __init__(self, repo_root: Path) -> None:
        vocab_data = json.loads((repo_root / "data" / "vocab.json").read_text(encoding="utf-8"))
        self.words: List[str] = vocab_data["words"]
        self.word_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.words)}
        self.vocab_set: set[str] = set(self.words)
        self.sem_dims: int = int(vocab_data.get("semanticDims", vocab_data["dims"]))
        self.ctx_dims: int = int(vocab_data.get("contextDims", 96))
        self.cal = vocab_data["calibration"]

        sem_raw = np.fromfile(repo_root / "data" / "vec_semantic.bin", dtype=np.int8)
        sem_mat = sem_raw.reshape(len(self.words), self.sem_dims).astype(np.float32)
        sem_norms = np.linalg.norm(sem_mat, axis=1, keepdims=True)
        self.sem_unit = sem_mat / np.where(sem_norms > 1e-8, sem_norms, 1.0)

        ctx_raw = np.fromfile(repo_root / "data" / "vec_context.bin", dtype=np.int8)
        ctx_mat = ctx_raw.reshape(len(self.words), self.ctx_dims).astype(np.float32)
        ctx_norms = np.linalg.norm(ctx_mat, axis=1, keepdims=True)
        self.ctx_unit = ctx_mat / np.where(ctx_norms > 1e-8, ctx_norms, 1.0)

        self.pos_flags = np.fromfile(repo_root / "data" / "pos.bin", dtype=np.uint8)
        self.wordnet = json.loads((repo_root / "data" / "wordnet.json").read_text(encoding="utf-8"))
        self._profile_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_profile(self, hidden: str, nouns_only: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        key = f"{hidden}|{int(nouns_only)}"
        if key in self._profile_cache:
            return self._profile_cache[key]

        idx = self.word_to_idx[hidden]
        sem_cos = self.sem_unit @ self.sem_unit[idx]
        ctx_cos = self.ctx_unit @ self.ctx_unit[idx]

        w_sem = float(self.cal.get("semanticWeight", 0.72))
        w_ctx = float(self.cal.get("contextWeight", 0.28))
        direct_boost = float(self.cal.get("wordnetDirectBoost", 0.042))
        hyper_boost = float(self.cal.get("wordnetHypernymBoost", 0.024))
        dom_boost = float(self.cal.get("wordnetDomainBoost", 0.008))
        cn_boosts = self.cal.get("cnRelationBoosts", [0.042, 0.048, 0.046, 0.044, 0.042, 0.034])

        base = w_sem * sem_cos + w_ctx * ctx_cos
        cosines = base.copy()

        # Apply exact WordNet + ConceptNet 5.7 structural boost matching js/similarity-engine.js
        domains = self.wordnet["domains"]
        chains = self.wordnet["chains"]
        links = self.wordnet.get("links", {})
        cn_graph = self.wordnet.get("cn", {})
        h_dom = domains[idx]
        h_direct = set(links.get(str(idx), []))
        h_cn_map: Dict[int, int] = {}
        cn_flat = cn_graph.get(str(idx), [])
        for k in range(0, len(cn_flat), 2):
            h_cn_map[cn_flat[k]] = cn_flat[k + 1]
        h_chain_map = {cid: pos for pos, cid in enumerate(chains.get(str(idx), []))}

        for i in range(len(self.words)):
            if i == idx:
                continue
            cn_code = h_cn_map.get(i)
            if cn_code is not None:
                rel_lift = float(cn_boosts[cn_code]) if cn_code < len(cn_boosts) else 0.04
                scene_rescue = (0.30 - float(base[i])) * 0.68 if (cn_code <= 4 and base[i] < 0.30) else 0.0
                cosines[i] += rel_lift + scene_rescue + (0.014 if i in h_direct else 0.0)
            elif i in h_direct:
                cosines[i] += direct_boost
            elif base[i] > 0.14:
                lift = 0.0
                if h_chain_map:
                    cb = chains.get(str(i))
                    if cb:
                        for pos_b, cid in enumerate(cb):
                            pos_a = h_chain_map.get(cid)
                            if pos_a is not None:
                                depth_f = max(0.4, 1.0 - (pos_a + pos_b) * 0.18)
                                lift = hyper_boost * depth_f
                                break
                if lift == 0.0 and h_dom > 0 and domains[i] == h_dom and base[i] > 0.22:
                    lift = dom_boost
                cosines[i] += lift

        valid_pairs = [
            (float(cosines[i]), w)
            for i, w in enumerate(self.words)
            if i != idx
            and (not nouns_only or bool(self.pos_flags[i] & POS_PRIMARY_NOUN))
            and not is_root_cheat(hidden, w, self.vocab_set)
        ]
        valid_pairs.sort(key=lambda pair: -pair[0])
        sorted_desc = np.array([p[0] for p in valid_pairs], dtype=np.float32)
        n = len(sorted_desc)

        seen_top: List[str] = []
        top5_distinct_cos = float(sorted_desc[min(4, n - 1)])
        for cos_val, cand_word in valid_pairs[:55]:
            if any(is_root_cheat(prev, cand_word, self.vocab_set) for prev in seen_top):
                continue
            seen_top.append(cand_word)
            if len(seen_top) == 5:
                top5_distinct_cos = cos_val
                break

        anchors_x = np.array(
            [
                float(sorted_desc[int(n * 0.90)]),
                float(sorted_desc[int(n * 0.50)]),
                float(sorted_desc[int(n * 0.15)]),
                float(sorted_desc[int(n * 0.07)]),
                float(sorted_desc[min(449, n - 1)]),
                float(sorted_desc[min(139, n - 1)]),
                float(sorted_desc[min(24, n - 1)]),
                top5_distinct_cos,
                float(sorted_desc[0]),
            ],
            dtype=np.float32,
        )
        for k in range(1, len(anchors_x)):
            if anchors_x[k] <= anchors_x[k - 1]:
                anchors_x[k] = anchors_x[k - 1] + 1e-5

        self._profile_cache[key] = (cosines, anchors_x)
        return cosines, anchors_x

    def score(self, hidden: str, hint: str, nouns_only: bool = True) -> Tuple[float, float, int]:
        h = hidden.lower().strip()
        w = hint.lower().strip()
        if h == w:
            return 100.0, 1.0, 0

        cosines, anchors_x = self._get_profile(h, nouns_only=nouns_only)
        w_idx = self.word_to_idx[w]
        raw_val = float(cosines[w_idx])

        targets_y = np.array(self.cal["anchorTargets"], dtype=np.float32)
        min_score = float(self.cal["minScore"])
        max_distinct = float(self.cal["maxDistinctScore"])

        if raw_val <= anchors_x[0]:
            pct = min_score + (targets_y[0] - min_score) * max(
                0.0, (raw_val + 0.35) / (anchors_x[0] + 0.35 + 1e-6)
            )
        elif raw_val >= anchors_x[-1]:
            extra = (raw_val - anchors_x[-1]) / max(0.05, 1.0 - anchors_x[-1])
            pct = targets_y[-1] + extra * (max_distinct - targets_y[-1])
        else:
            pct = float(np.interp(raw_val, anchors_x, targets_y))

        pct = max(min_score, min(max_distinct, pct))
        mask = (self.pos_flags & POS_PRIMARY_NOUN) > 0 if nouns_only else np.ones(len(self.words), dtype=bool)
        rank = int(np.sum((cosines > raw_val) & mask))
        return round(pct, 1), round(raw_val, 4), rank

    def top_neighbors(self, hidden: str, k: int = 10, nouns_only: bool = True) -> List[Tuple[str, float, float]]:
        h = hidden.lower().strip()
        cosines, _ = self._get_profile(h, nouns_only=nouns_only)
        order = np.argsort(cosines)[::-1]
        results: List[Tuple[str, float, float]] = []
        seen_words: List[str] = []
        for i in order:
            idx = int(i)
            w = self.words[idx]
            if w == h:
                continue
            if nouns_only and not (self.pos_flags[idx] & POS_PRIMARY_NOUN):
                continue
            if is_root_cheat(h, w, self.vocab_set):
                continue
            if any(is_root_cheat(prev, w, self.vocab_set) for prev in seen_words):
                continue
            sc, raw, _ = self.score(h, w, nouns_only=nouns_only)
            results.append((w, sc, raw))
            seen_words.append(w)
            if len(results) >= k:
                break
        return results


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    model = SimilarityModelV3(repo_root)

    print("=" * 84)
    print("  ENGLISH HIDDEN WORD v3.5 — 3-AXIS + CONCEPTNET 5.7 BENCHMARK & NOUN HYGIENE AUDIT")
    print("=" * 84)
    print(f"{'Tier':<8} {'Hidden Word':<14} {'Hint Noun':<14} {'Calibrated %':>13} {'3-Axis Raw':>11} {'Rank':>8}")
    print("-" * 84)

    tier_scores: Dict[str, List[float]] = {"HIGH": [], "MEDIUM": [], "LOW": []}
    for hidden, hint, tier in BENCHMARK_PAIRS:
        sc, raw, rank = model.score(hidden, hint, nouns_only=True)
        tier_scores[tier].append(sc)
        print(f"{tier:<8} {hidden:<14} {hint:<14} {sc:>12.1f}% {raw:>11.4f} {rank:>8}")

    print("-" * 84)
    for tier in ("HIGH", "MEDIUM", "LOW"):
        vals = tier_scores[tier]
        print(
            f"  {tier:<6} summary -> mean: {np.mean(vals):5.1f}% | min: {min(vals):5.1f}% | max: {max(vals):5.1f}%"
        )

    packs_data = json.loads((repo_root / "data" / "packs.json").read_text(encoding="utf-8"))
    all_pack_words: List[str] = []
    for pack in packs_data["packs"]:
        for entry in pack["words"]:
            all_pack_words.append(entry["word"].strip().lower())
    unique_pack_words = sorted(set(all_pack_words))

    print(f"\nChecking >=95.0% COMMON-NOUN reachability across ALL {len(unique_pack_words)} curriculum words...")
    failures: List[Tuple[str, int, List[Tuple[str, float, float]]]] = []
    missing: List[str] = []
    for w in unique_pack_words:
        if w not in model.word_to_idx:
            missing.append(w)
            continue
        top5 = model.top_neighbors(w, k=5, nouns_only=True)
        n_ge95 = sum(1 for _, sc, _ in top5 if sc >= 95.0)
        if n_ge95 < 5:
            failures.append((w, n_ge95, top5))

    print(f"  Total curriculum hidden nouns checked: {len(unique_pack_words)}")
    print(f"  Missing from vocab: {len(missing)} {missing}")
    print(f"  Words with <5 reachable >=95% common nouns: {len(failures)}")

    print("\nSample Top-6 CLEAN COMMON-NOUN Neighbors (no plurals, no proper nouns, no adj):")
    for sample in ["raincoat", "doctor", "library", "democracy", "volcano", "pizza", "coffee", "smartphone"]:
        top6 = model.top_neighbors(sample, k=6, nouns_only=True)
        formatted = ", ".join(f"{w} ({sc:.1f}%)" for w, sc, _ in top6)
        print(f"  {sample:<11} -> {formatted}")

    ok = True
    if missing or failures:
        ok = False
    if np.mean(tier_scores["HIGH"]) < 90.0:
        print("FAIL: HIGH tier mean below 90.0%", file=sys.stderr)
        ok = False
    if np.mean(tier_scores["LOW"]) > 12.0 or max(tier_scores["LOW"]) > 18.0:
        print("FAIL: LOW tier scores too high", file=sys.stderr)
        ok = False

    print("\n" + ("ALL v3.5 BENCHMARK CHECKS PASSED!" if ok else "BENCHMARK FAILED!"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
