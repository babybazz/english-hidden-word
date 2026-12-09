#!/usr/bin/env python3
"""Tag Objective High-School Standard Vocabulary Scope (bit 6) & Residual Plural Duplicates (bit 7)
directly onto `data/pos.bin` WITHOUT modifying any similarity vectors or formulas.

Objective Standard Sources (100% peer-reviewed / international educational standards):
  - CEFR-J Vocabulary Profile v1.5 (A1–B2, Tokyo University of Foreign Studies)
  - Octanove Vocabulary Profile v1.0 (C1 subset, upper high-school / CSAT level)
  - Oxford 3000 + Oxford 5000 (CEFR A1–C1 core learner vocabulary)
  - NGSL 1.01 (New General Service List, Browne et al.) + NAWL 1.0 (New Academic Word List)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Set

import numpy as np
from nltk.corpus import wordnet as pwn

VALID_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# POS bitmask flags (must match js/similarity-engine.js & scripts/build_embeddings.py)
POS_NOUN: int = 1 << 0
POS_VERB: int = 1 << 1
POS_ADJ: int = 1 << 2
POS_ADV: int = 1 << 3
POS_PRIMARY_NOUN: int = 1 << 4
POS_PROPER_NOUN: int = 1 << 5
POS_HS_SCOPE: int = 1 << 6      # Objective High-School Standard (CEFR A1-C1 + Oxford 5000 + NGSL/NAWL)
POS_PLURAL_DUP: int = 1 << 7    # Residual plural whose singular base form is already in vocab

# Genuine 2-letter English nouns allowed as playable words (excludes abbreviations/function words like dr, to, of, st)
VALID_TWO_LETTER_NOUNS: Set[str] = {"ox", "ax", "tv", "cd", "id", "ad", "ai", "dj", "pi"}

# Genuine English pluralia tantum / -s stems that should NOT be flagged as duplicate plurals
PLURALIA_TANTUM_OR_S_STEM: Set[str] = {
    "glasses", "sunglasses", "jeans", "pants", "trousers", "shorts", "scissors", "clothes", "stairs",
    "savings", "news", "physics", "politics", "economics", "ethics", "mathematics", "species", "series",
    "headquarters", "binoculars", "goods", "customs", "woods", "thanks", "odds", "outskirts",
    "belongings", "earnings", "surroundings", "groceries", "lyrics", "statistics", "athletics",
    "gymnastics", "linguistics", "tactics", "electronics", "mechanics", "optics", "robotics",
    "billiards", "darts", "dominoes", "chess", "headphones", "sneakers", "fireworks", "earbuds",
    "fries", "chopsticks", "gloves", "boots", "shoes", "socks", "sandals", "slippers", "goggles",
    "pliers", "tweezers", "manners", "morals", "arms", "means", "works", "grounds", "quarters",
    "pajamas", "leggings", "tights", "earphones", "nachos", "braces", "overalls", "suspenders",
    "cornflakes", "cosmetics", "comics", "classics", "ceramics", "acoustics", "aerobics",
    "genetics", "graphics", "logistics", "plastics", "semantics", "tropics", "esports",
    "credentials", "refreshments", "valuables", "premises", "riches", "spoils", "mittens", "archives",
    "lens", "gas", "bus", "plus", "bias", "alias", "compass", "mattress", "fortress", "actress",
    "princess", "goddess", "harness", "witness", "tennis", "pelvis", "iris", "mantis", "canvas",
    "atlas", "chaos", "cosmos", "status", "campus", "cactus", "radius", "focus", "bonus", "virus",
    "genius", "census", "chorus", "circus", "citrus", "fungus", "octopus", "syllabus", "crisis",
    "basis", "thesis", "oasis", "axis", "analysis", "diagnosis", "hypothesis", "photosynthesis",
}


def _add_tokens(target: Set[str], raw: str) -> None:
    for part in re.split(r"[/,\s()]+", raw.strip().lower()):
        if VALID_WORD_RE.match(part):
            target.add(part)


def load_objective_hs_union(lists_dir: Path) -> Set[str]:
    """Load the strict union of CEFR-J v1.5 (A1-B2), Octanove C1, Oxford 3000/5000, NGSL & NAWL."""
    required = [
        "cefrj-1.5.csv",
        "octanove-c1c2.csv",
        "ngsl.csv",
        "nawl.csv",
        "oxford3000.txt",
        "oxford5000.txt",
    ]
    for fn in required:
        if not (lists_dir / fn).exists():
            raise FileNotFoundError(f"Missing standard wordlist file: {lists_dir / fn}")

    hs_union: Set[str] = set()

    with open(lists_dir / "cefrj-1.5.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            _add_tokens(hs_union, row.get("headword", ""))

    with open(lists_dir / "octanove-c1c2.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("CEFR", "").strip().upper() == "C1":
                _add_tokens(hs_union, row.get("headword", ""))

    for fn in ("ngsl.csv", "nawl.csv"):
        with open(lists_dir / fn, encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                if row and row[0].strip():
                    _add_tokens(hs_union, row[0])

    for fn in ("oxford3000.txt", "oxford5000.txt"):
        with open(lists_dir / fn, encoding="utf-8-sig") as f:
            for line in f:
                w = line.strip().lower()
                if VALID_WORD_RE.match(w):
                    hs_union.add(w)

    return hs_union


def main() -> int:
    parser = argparse.ArgumentParser(description="Tag objective High-School CEFR A1-C1 scope onto data/pos.bin.")
    parser.add_argument("--hs-lists-dir", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    vocab_path = repo_root / "data" / "vocab.json"
    pos_path = repo_root / "data" / "pos.bin"

    vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
    words = vocab_data["words"]
    word_set = set(words)
    pos_flags = np.fromfile(pos_path, dtype=np.uint8).copy()

    if len(pos_flags) != len(words):
        print(f"Error: pos.bin length ({len(pos_flags)}) != vocab length ({len(words)})", file=sys.stderr)
        return 1

    hs_union = load_objective_hs_union(args.hs_lists_dir)

    # Clear previous bit 6 & bit 7 before re-tagging cleanly
    pos_flags &= np.uint8(~(POS_HS_SCOPE | POS_PLURAL_DUP) & 0xFF)

    cleaned_two_letter = 0
    plural_dup_count = 0
    hs_total_count = 0
    hs_primary_noun_count = 0

    for i, w in enumerate(words):
        flags = int(pos_flags[i])

        # 1. Strip bogus 2-letter abbreviations/function words from PRIMARY_NOUN (e.g. dr, to, of, st, ll)
        if len(w) == 2 and w not in VALID_TWO_LETTER_NOUNS:
            if flags & POS_PRIMARY_NOUN:
                flags &= ~POS_PRIMARY_NOUN
                cleaned_two_letter += 1

        # 2. Flag residual plural duplicates whose singular exists in vocab (e.g. organs, papers, feelings, conditions)
        is_plural_dup = False
        if (
            w not in PLURALIA_TANTUM_OR_S_STEM
            and len(w) > 3
            and w.endswith("s")
            and not w.endswith(("ss", "us", "is", "ness"))
        ):
            lem = pwn.morphy(w, pwn.NOUN)
            if lem and lem != w and lem in word_set:
                is_plural_dup = True
            elif not w.endswith(("as", "os", "es")) and w[:-1] in word_set:
                is_plural_dup = True

        if is_plural_dup:
            flags |= POS_PLURAL_DUP
            plural_dup_count += 1

        # 3. Tag Objective High-School Standard Scope (bit 6)
        in_hs = (
            (w in hs_union)
            and not is_plural_dup
            and not (flags & POS_PROPER_NOUN)
            and (len(w) >= 3 or w in VALID_TWO_LETTER_NOUNS)
        )
        if in_hs:
            flags |= POS_HS_SCOPE
            hs_total_count += 1
            if flags & POS_PRIMARY_NOUN:
                hs_primary_noun_count += 1

        pos_flags[i] = np.uint8(flags)

    pos_flags.tofile(pos_path)

    vocab_data["version"] = "3.6.0"
    vocab_data["hsScopeSource"] = "CEFR-J v1.5 (A1–B2) + Octanove C1 + Oxford 3000/5000 + NGSL 1.01 + NAWL 1.0"
    vocab_data["hsScopeWordCount"] = hs_total_count
    vocab_data["hsScopeNounCount"] = hs_primary_noun_count
    vocab_path.write_text(json.dumps(vocab_data, separators=(",", ":")), encoding="utf-8")

    print(f"Tagged data/pos.bin cleanly (0 bytes added, 0 similarity vectors altered!):")
    print(f"  - Objective HS Standard union size : {len(hs_union):,} raw headwords")
    print(f"  - Tagged POS_HS_SCOPE in 28K vocab : {hs_total_count:,} words ({hs_primary_noun_count:,} clean primary nouns)")
    print(f"  - Flagged POS_PLURAL_DUP           : {plural_dup_count:,} residual plurals")
    print(f"  - Cleaned bogus 2-letter nouns     : {cleaned_two_letter:,} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
