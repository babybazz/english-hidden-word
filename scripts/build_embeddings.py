#!/usr/bin/env python3
"""Build compact browser-native English semantic embeddings from ConceptNet Numberbatch.

Outputs:
  - data/vocab.json   : Word list, metadata, and calibration parameters
  - data/vectors.bin  : Int8 per-vector full-range quantized embedding matrix (N x D)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from wordfreq import zipf_frequency

NUMBERBATCH_URL: str = (
    "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
    "numberbatch-en-19.08.txt.gz"
)
VOCAB_SIZE: int = 20000
TARGET_DIMS: int = 128
MIN_WORD_LEN: int = 2
MAX_WORD_LEN: int = 20
MIN_ZIPF_SCORE: float = 1.8
INT8_MAX: float = 127.0
VALID_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Shared calibration anchor specification (must match js/similarity-engine.js)
CALIBRATION_CONFIG: Dict[str, object] = {
    "version": "1.1.0",
    "anchorLabels": ["p10", "p50", "p90", "top600", "top180", "top30", "top5", "top1"],
    "anchorTargets": [0.5, 3.0, 10.5, 28.0, 58.0, 86.0, 95.4, 98.6],
    "exactMatchScore": 100.0,
    "minScore": 0.1,
    "maxDistinctScore": 99.4,
    "triggerThreshold": 95.0,
}

# Benchmark / classroom words to guarantee inclusion even if frequency varies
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

    # Pass 1: score candidate tokens cleanly without keeping all 516k vectors in RAM
    scored_candidates: List[Tuple[float, str]] = []
    forced_found: Set[str] = set()

    print(f"[1/4] Scanning vocabulary in {gz_path.name}...")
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
            if not VALID_WORD_RE.match(token):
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

    # Pass 2: load vectors for selected words
    print("[2/4] Extracting 300d vectors for selected vocabulary...")
    words_map: Dict[str, np.ndarray] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()  # skip header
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

    # Deterministic ordering: sorted by descending frequency (helps fast lookup & tie-breaking)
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
    """Centered PCA/SVD reduction to target_dims + per-row Int8 full-range quantization."""
    print(f"[3/4] Reducing {matrix_300.shape[1]}d -> {target_dims}d via PCA & Int8 quantization...")

    # L2-normalize original 300d rows
    norms_300 = np.linalg.norm(matrix_300, axis=1, keepdims=True)
    norms_300 = np.where(norms_300 > 1e-8, norms_300, 1.0)
    unit_300 = matrix_300 / norms_300

    # Center and compute top-D principal components via covariance eigendecomposition (fast & exact)
    mean_vec = unit_300.mean(axis=0, keepdims=True)
    centered = unit_300 - mean_vec
    cov = (centered.T @ centered) / float(centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    proj_matrix = eigvecs[:, order[:target_dims]].astype(np.float32)

    explained_ratio = float(eigvals[:target_dims].sum() / eigvals.sum())
    reduced = centered @ proj_matrix

    # Re-normalize reduced vectors to unit length
    norms_red = np.linalg.norm(reduced, axis=1, keepdims=True)
    norms_red = np.where(norms_red > 1e-8, norms_red, 1.0)
    unit_red = reduced / norms_red

    # Per-vector full-range Int8 quantization (scale cancels out in cosine similarity!)
    row_max = np.max(np.abs(unit_red), axis=1, keepdims=True)
    row_max = np.where(row_max > 1e-8, row_max, 1.0)
    quantized = np.clip(np.rint(unit_red / row_max * INT8_MAX), -INT8_MAX, INT8_MAX).astype(np.int8)

    # Verify fidelity against original 300d cosines on 5,000 deterministic pairs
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


def save_outputs(
    repo_root: Path,
    words: List[str],
    quantized: np.ndarray,
    explained_ratio: float,
    fidelity_r: float,
) -> None:
    """Write data/vocab.json and data/vectors.bin."""
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    vectors_path = data_dir / "vectors.bin"
    vocab_path = data_dir / "vocab.json"

    print(f"[4/4] Writing {vectors_path} and {vocab_path}...")
    quantized.tofile(vectors_path)

    meta = {
        "version": "1.0.0",
        "source": "ConceptNet Numberbatch 19.08 (en) -> PCA-128 -> Int8",
        "count": len(words),
        "dims": int(quantized.shape[1]),
        "pcaVarianceRetained": round(explained_ratio, 4),
        "cosineFidelityR": round(fidelity_r, 4),
        "calibration": CALIBRATION_CONFIG,
        "words": words,
    }
    vocab_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    vec_mb = vectors_path.stat().st_size / (1024 * 1024)
    voc_kb = vocab_path.stat().st_size / 1024
    print(f"      Done! vectors.bin = {vec_mb:.2f} MB, vocab.json = {voc_kb:.1f} KB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build browser-native English embeddings.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to numberbatch-en-19.08.txt.gz",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Numberbatch automatically if --input does not exist",
    )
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

    forced_words = load_pack_words(packs_path) | MUST_INCLUDE_WORDS
    words, matrix_300 = parse_numberbatch(args.input, forced_words, args.vocab_size)
    quantized, explained_ratio, fidelity_r = reduce_and_quantize(matrix_300, args.dims)
    save_outputs(repo_root, words, quantized, explained_ratio, fidelity_r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
