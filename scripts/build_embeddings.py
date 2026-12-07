#!/usr/bin/env python3
"""Build v2.0 browser-native English semantic embeddings + WordNet linguistic tables.

Outputs:
  - data/vocab.json   : 25,000 English words, metadata, and calibration parameters
  - data/vectors.bin  : Int8 per-vector full-range quantized embedding matrix (N x 128)
  - data/pos.bin      : Uint8 WordNet POS bitmask per word (Noun/Verb/Adj/Adv/PrimaryNoun)
  - data/wordnet.json : Compact WordNet domains (lexnames), hypernym chains, and synonym/antonym pairs
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

NUMBERBATCH_URL: str = (
    "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
    "numberbatch-en-19.08.txt.gz"
)
VOCAB_SIZE: int = 25000
TARGET_DIMS: int = 128
MIN_ZIPF_SCORE: float = 1.65
INT8_MAX: float = 127.0
VALID_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Web/markup junk tokens to exclude from classroom vocabulary
EXCLUDED_JUNK_WORDS: Set[str] = {
    "www", "http", "https", "com", "org", "net", "html", "htm", "php", "css",
    "sql", "xml", "json", "pdf", "jpg", "jpeg", "png", "gif", "svg", "url",
    "etc", "vs", "img", "src", "href", "nbsp", "utf", "ascii", "faq", "lol",
    "omg", "wtf", "idk", "tbh", "imo", "fyi", "asap", "aka", "diy",
}

# POS bitmask flags (must match js/similarity-engine.js)
POS_NOUN: int = 1 << 0
POS_VERB: int = 1 << 1
POS_ADJ: int = 1 << 2
POS_ADV: int = 1 << 3
POS_PRIMARY_NOUN: int = 1 << 4

# Overly generic WordNet root concepts skipped when picking informative shared hypernyms
GENERIC_HYPERNYMS: Set[str] = {
    "entity", "physical_entity", "abstraction", "thing", "object", "whole",
    "causal_agent", "matter", "psychological_feature", "attribute", "state",
    "event", "act", "group", "relation", "possession", "phenomenon",
}

LEXNAME_KO: Dict[str, str] = {
    "noun.act": "행위·사건",
    "noun.animal": "동물",
    "noun.artifact": "인공물·도구",
    "noun.attribute": "속성·성질",
    "noun.body": "신체",
    "noun.cognition": "인지·개념",
    "noun.communication": "언어·매체",
    "noun.event": "사건·행사",
    "noun.feeling": "감정·심리",
    "noun.food": "음식·식재료",
    "noun.group": "집단·제도",
    "noun.location": "장소·지리",
    "noun.motive": "동기·목적",
    "noun.object": "자연물",
    "noun.person": "인물·직업",
    "noun.phenomenon": "자연현상",
    "noun.plant": "식물",
    "noun.possession": "자산·금융",
    "noun.process": "과정·변화",
    "noun.quantity": "수량·단위",
    "noun.relation": "관계",
    "noun.shape": "형태·구조",
    "noun.state": "상태",
    "noun.substance": "물질·원소",
    "noun.time": "시간·기간",
    "noun.Tops": "일반 개념",
}

CALIBRATION_CONFIG: Dict[str, object] = {
    "version": "2.0.0",
    "anchorLabels": ["p10", "p50", "p90", "top600", "top180", "top30", "top5_distinct", "top1"],
    "anchorTargets": [0.5, 3.0, 10.5, 28.0, 58.0, 86.0, 95.4, 98.6],
    "exactMatchScore": 100.0,
    "minScore": 0.1,
    "maxDistinctScore": 99.4,
    "triggerThreshold": 95.0,
}

MUST_INCLUDE_WORDS: Set[str] = {
    "raincoat", "umbrella", "poncho", "mackintosh", "waterproof", "rain", "storm",
    "drizzle", "downpour", "overcoat", "parka", "jacket", "coat", "boot", "boots",
    "novel", "piano", "banana", "doctor", "hospital", "nurse", "medicine", "patient",
    "clinic", "surgery", "physician", "stethoscope", "airport", "airplane", "flight",
    "runway", "pilot", "luggage", "passport", "terminal", "democracy", "election",
    "voting", "parliament", "constitution", "freedom", "liberty", "justice", "fairness",
    "volcano", "lava", "magma", "eruption", "crater", "ash", "earthquake", "tsunami",
    "library", "bookshelf", "librarian", "book", "reading", "archive", "bookstore",
    "telescope", "astronomy", "galaxy", "star", "planet", "observatory", "lens",
    "microscope", "bacteria", "cell", "laboratory", "violin", "cello", "bow",
    "orchestra", "symphony", "conductor", "melody", "concert", "glacier", "iceberg",
    "snow", "frost", "arctic", "compass", "north", "magnet", "navigation", "map",
    "algorithm", "software", "computer", "code", "programming", "data", "vaccine",
    "immunity", "virus", "injection", "antibody", "pandemic", "bakery", "bread",
    "pastry", "flour", "oven", "croissant", "cake", "lighthouse", "beacon", "coast",
    "ship", "harbor", "ocean", "sailor", "bank", "river", "deposit", "loan", "vault",
    "spring", "season", "coil", "fountain", "crane", "bird", "hoist", "construction",
    "pupil", "student", "iris", "eye", "cornea", "nostalgia", "memory", "homesickness",
    "longing", "reminiscence", "empathy", "compassion", "sympathy", "kindness",
    "prejudice", "bias", "stereotype", "discrimination", "paradox", "contradiction",
    "irony", "riddle", "dilemma", "predicament", "quandary", "choice", "gravity",
    "mass", "orbit", "attraction", "newton", "ecosystem", "habitat", "biodiversity",
    "environment", "species", "inflation", "economy", "recession", "currency", "price",
}


def load_pack_words(packs_path: Path) -> Set[str]:
    """Load all curriculum words from data/packs.json."""
    if not packs_path.exists():
        raise FileNotFoundError(f"Packs file not found: {packs_path}")
    data = json.loads(packs_path.read_text(encoding="utf-8"))
    words: Set[str] = set()
    for pack in data.get("packs", []):
        for entry in pack.get("words", []):
            word = str(entry.get("word", "")).strip().lower()
            if word:
                words.add(word)
    return words


def download_numberbatch(dest_path: Path) -> None:
    """Download ConceptNet Numberbatch 19.08 English vectors."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ConceptNet Numberbatch from {NUMBERBATCH_URL} -> {dest_path}")
    urllib.request.urlretrieve(NUMBERBATCH_URL, dest_path)


def parse_numberbatch(
    gz_path: Path,
    forced_words: Set[str],
    vocab_size: int,
) -> Tuple[List[str], np.ndarray]:
    """Stream Numberbatch gzip, select top frequent English words + forced words."""
    if not gz_path.exists():
        raise FileNotFoundError(f"Numberbatch file not found: {gz_path}")

    scored_candidates: List[Tuple[float, str]] = []
    forced_found: Set[str] = set()

    print(f"[1/5] Scanning vocabulary in {gz_path.name}...")
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        total_lines = int(header[0]) if len(header) >= 2 else 0
        raw_dims = int(header[1]) if len(header) >= 2 else 300
        print(f"      Header: {total_lines:,} entries, {raw_dims} dims")

        for line in f:
            space_idx = line.find(" ")
            if space_idx <= 0:
                continue
            token = line[:space_idx]
            if not VALID_WORD_RE.match(token) or token in EXCLUDED_JUNK_WORDS:
                continue

            if token in forced_words:
                forced_found.add(token)
                continue

            z = zipf_frequency(token, "en")
            if z >= MIN_ZIPF_SCORE:
                scored_candidates.append((z, token))

    missing_forced = sorted(forced_words - forced_found)
    if missing_forced:
        print(f"      WARNING: {len(missing_forced)} forced words not in Numberbatch: {missing_forced}")

    scored_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    remaining_slots = max(0, vocab_size - len(forced_found))
    selected_set: Set[str] = set(forced_found)
    for _, tok in scored_candidates[:remaining_slots]:
        selected_set.add(tok)

    print(
        f"      Selected {len(selected_set):,} words "
        f"({len(forced_found)} forced + {len(selected_set) - len(forced_found):,} top frequency)"
    )

    print("[2/5] Extracting 300d vectors for selected vocabulary...")
    words_map: Dict[str, np.ndarray] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            space_idx = line.find(" ")
            if space_idx <= 0:
                continue
            token = line[:space_idx]
            if token not in selected_set:
                continue
            vec = np.fromstring(line[space_idx + 1 :], dtype=np.float32, sep=" ")
            if vec.shape[0] == raw_dims:
                words_map[token] = vec

    ordered_words = sorted(
        words_map.keys(),
        key=lambda w: (-zipf_frequency(w, "en"), w),
    )
    matrix_300 = np.vstack([words_map[w] for w in ordered_words]).astype(np.float32)
    return ordered_words, matrix_300


def reduce_and_quantize(
    matrix_300: np.ndarray,
    target_dims: int,
) -> Tuple[np.ndarray, float, float]:
    """Centered PCA reduction to target_dims + per-row Int8 full-range quantization."""
    print(f"[3/5] Reducing {matrix_300.shape[1]}d -> {target_dims}d via PCA & Int8 quantization...")

    norms_300 = np.linalg.norm(matrix_300, axis=1, keepdims=True)
    norms_300 = np.where(norms_300 > 1e-8, norms_300, 1.0)
    unit_300 = matrix_300 / norms_300

    mean_vec = unit_300.mean(axis=0, keepdims=True)
    centered = unit_300 - mean_vec
    cov = (centered.T @ centered) / float(centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    proj_matrix = eigvecs[:, order[:target_dims]].astype(np.float32)

    explained_ratio = float(eigvals[:target_dims].sum() / eigvals.sum())
    reduced = centered @ proj_matrix

    norms_red = np.linalg.norm(reduced, axis=1, keepdims=True)
    norms_red = np.where(norms_red > 1e-8, norms_red, 1.0)
    unit_red = reduced / norms_red

    row_max = np.max(np.abs(unit_red), axis=1, keepdims=True)
    row_max = np.where(row_max > 1e-8, row_max, 1.0)
    quantized = np.clip(np.rint(unit_red / row_max * INT8_MAX), -INT8_MAX, INT8_MAX).astype(np.int8)

    rng = np.random.default_rng(seed=42)
    n_words = unit_300.shape[0]
    idx_a = rng.integers(0, n_words, size=5000)
    idx_b = rng.integers(0, n_words, size=5000)
    cos_300 = np.sum(unit_300[idx_a] * unit_300[idx_b], axis=1)

    q_float = quantized.astype(np.float32)
    q_norms = np.linalg.norm(q_float, axis=1, keepdims=True)
    q_unit = q_float / np.where(q_norms > 1e-8, q_norms, 1.0)
    cos_q = np.sum(q_unit[idx_a] * q_unit[idx_b], axis=1)

    corr = float(np.corrcoef(cos_300, cos_q)[0, 1])
    print(f"      PCA variance retained ({target_dims}d): {explained_ratio * 100:.2f}%")
    print(f"      Cosine Pearson r (300d float32 vs {target_dims}d int8): {corr:.4f}")
    return quantized, explained_ratio, corr


def _lemma_freq(synset, word: str) -> int:
    total = 0
    for lem in synset.lemmas():
        if lem.name().lower() == word:
            total += lem.count()
    return total


def build_wordnet_metadata(
    words: List[str],
    pack_words: Set[str],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build WordNet POS bitmask, semantic domains (lexnames), and compact hypernym chains."""
    print("[4/5] Extracting Princeton WordNet POS tags, domains, and hypernym taxonomy...")

    n = len(words)
    pos_flags = np.zeros(n, dtype=np.uint8)
    lex_list = sorted(LEXNAME_KO.keys())
    lex_to_id = {name: i + 1 for i, name in enumerate(lex_list)}  # 0 = unknown

    word_domains: List[int] = [0] * n
    raw_chains: Dict[int, List[str]] = {}
    concept_counter: Counter[str] = Counter()
    noun_count = 0
    primary_noun_count = 0

    for idx, w in enumerate(words):
        n_syns = wn.synsets(w, pos=wn.NOUN)
        v_syns = wn.synsets(w, pos=wn.VERB)
        a_syns = wn.synsets(w, pos=wn.ADJ)
        r_syns = wn.synsets(w, pos=wn.ADV)

        # Avoid counting inflected past-tense/gerund forms as nouns if WordNet only matches via morphy
        exact_n = [
            s for s in n_syns
            if any(lem.name().lower() == w for lem in s.lemmas())
        ]
        exact_v = [
            s for s in v_syns
            if any(lem.name().lower() == w for lem in s.lemmas())
        ]
        exact_a = [
            s for s in a_syns
            if any(lem.name().lower() == w for lem in s.lemmas())
        ]
        exact_r = [
            s for s in r_syns
            if any(lem.name().lower() == w for lem in s.lemmas())
        ]

        # If exact match absent (e.g., plural "raincoats" or "umbrellas"), fall back to morphy synsets
        use_n = exact_n if exact_n else n_syns
        use_v = exact_v if exact_v else v_syns
        use_a = exact_a if exact_a else a_syns
        use_r = exact_r if exact_r else r_syns

        # Don't let pure past-tense/participle verbs like "erupted" or "lit" masquerade as primary nouns
        is_participle_only = (
            not exact_n and (w.endswith("ed") or w.endswith("ing") or w.endswith("ly"))
        )

        flags = 0
        if use_n and not is_participle_only:
            flags |= POS_NOUN
            noun_count += 1
        if use_v:
            flags |= POS_VERB
        if use_a:
            flags |= POS_ADJ
        if use_r:
            flags |= POS_ADV

        # Primary noun heuristic: curriculum nouns OR strong noun usage in WordNet
        if w in pack_words:
            flags |= POS_NOUN | POS_PRIMARY_NOUN
            primary_noun_count += 1
        elif flags & POS_NOUN:
            n_freq = sum(_lemma_freq(s, w) for s in exact_n[:3])
            other_freq = (
                sum(_lemma_freq(s, w) for s in exact_v[:3])
                + sum(_lemma_freq(s, w) for s in exact_a[:3])
                + sum(_lemma_freq(s, w) for s in exact_r[:3])
            )
            only_noun = not (flags & (POS_VERB | POS_ADJ | POS_ADV))
            strong_noun = (
                only_noun
                or (len(exact_n) > 0 and n_freq >= other_freq * 0.35 and (n_freq > 0 or len(exact_n) >= len(exact_a) + len(exact_r)))
                or (not exact_v and not exact_a and not exact_r and len(use_n) > 0)
            )
            if strong_noun:
                flags |= POS_PRIMARY_NOUN
                primary_noun_count += 1

        pos_flags[idx] = flags

        # Extract primary WordNet domain & mid-level hypernym chain for noun words
        target_syns = exact_n[:2] if exact_n else (use_n[:1] if (flags & POS_NOUN) else [])
        if target_syns:
            primary_lex = target_syns[0].lexname()
            word_domains[idx] = lex_to_id.get(primary_lex, 0)

            chain: List[str] = []
            seen_c: Set[str] = set()
            for syn in target_syns:
                paths = syn.hypernym_paths()
                if not paths:
                    continue
                # Walk from specific parent upward to informative mid-level concepts
                path_nodes = list(reversed(paths[0][:-1]))
                for node in path_nodes[:6]:
                    cname = node.name().split(".")[0]
                    if cname in GENERIC_HYPERNYMS or cname in seen_c:
                        continue
                    seen_c.add(cname)
                    chain.append(cname)
                    concept_counter[cname] += 1
                    if len(chain) >= 5:
                        break
                if len(chain) >= 5:
                    break
            if chain:
                raw_chains[idx] = chain

    # Keep concepts shared by >= 2 words so they actually connect pairs cleanly
    shared_concepts = [c for c, cnt in concept_counter.most_common(2200) if cnt >= 2]
    concept_to_id = {c: i for i, c in enumerate(shared_concepts)}

    compact_chains: Dict[str, List[int]] = {}
    for idx, chain in raw_chains.items():
        ids = [concept_to_id[c] for c in chain if c in concept_to_id][:4]
        if ids:
            compact_chains[str(idx)] = ids

    print(
        f"      WordNet tagged: {noun_count:,} nouns ({primary_noun_count:,} primary nouns), "
        f"{len(shared_concepts):,} shared hypernym concepts, {len(compact_chains):,} noun chains"
    )

    wordnet_payload: Dict[str, object] = {
        "version": "2.0.0",
        "lexnames": [""] + lex_list,
        "lexnamesKo": [""] + [LEXNAME_KO[k] for k in lex_list],
        "domains": word_domains,
        "concepts": shared_concepts,
        "chains": compact_chains,
    }
    return pos_flags, wordnet_payload


def save_outputs(
    repo_root: Path,
    words: List[str],
    quantized: np.ndarray,
    pos_flags: np.ndarray,
    wordnet_payload: Dict[str, object],
    explained_ratio: float,
    fidelity_r: float,
) -> None:
    """Write data/vocab.json, data/vectors.bin, data/pos.bin, and data/wordnet.json."""
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    vectors_path = data_dir / "vectors.bin"
    pos_path = data_dir / "pos.bin"
    vocab_path = data_dir / "vocab.json"
    wordnet_path = data_dir / "wordnet.json"

    print(f"[5/5] Writing outputs into {data_dir}...")
    quantized.tofile(vectors_path)
    pos_flags.tofile(pos_path)

    meta = {
        "version": "2.0.0",
        "source": "ConceptNet Numberbatch 19.08 (en) -> PCA-128 -> Int8 + Princeton WordNet 3.0",
        "count": len(words),
        "dims": int(quantized.shape[1]),
        "pcaVarianceRetained": round(explained_ratio, 4),
        "cosineFidelityR": round(fidelity_r, 4),
        "calibration": CALIBRATION_CONFIG,
        "words": words,
    }
    vocab_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    wordnet_path.write_text(json.dumps(wordnet_payload, separators=(",", ":")), encoding="utf-8")

    print(
        f"      Done! vectors.bin={vectors_path.stat().st_size / (1024*1024):.2f} MB | "
        f"vocab.json={vocab_path.stat().st_size / 1024:.1f} KB | "
        f"pos.bin={pos_path.stat().st_size / 1024:.1f} KB | "
        f"wordnet.json={wordnet_path.stat().st_size / 1024:.1f} KB"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v2.0 English embeddings + WordNet tables.")
    parser.add_argument("--input", type=Path, required=True, help="Path to numberbatch-en-19.08.txt.gz")
    parser.add_argument("--download", action="store_true", help="Download Numberbatch if missing")
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--dims", type=int, default=TARGET_DIMS)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    packs_path = repo_root / "data" / "packs.json"

    if not args.input.exists():
        if args.download:
            download_numberbatch(args.input)
        else:
            print(f"Error: {args.input} not found. Pass --download to fetch it.", file=sys.stderr)
            return 1

    pack_words = load_pack_words(packs_path)
    forced_words = pack_words | MUST_INCLUDE_WORDS
    words, matrix_300 = parse_numberbatch(args.input, forced_words, args.vocab_size)
    quantized, explained_ratio, fidelity_r = reduce_and_quantize(matrix_300, args.dims)
    pos_flags, wordnet_payload = build_wordnet_metadata(words, pack_words)
    save_outputs(repo_root, words, quantized, pos_flags, wordnet_payload, explained_ratio, fidelity_r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
