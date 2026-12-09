#!/usr/bin/env python3
"""Enrich `data/wordnet.json` with explicit lexical `syn` (true synonyms & direct near-synonyms)
and `ant` (antonyms) fields from Princeton WordNet 3.0 + Open English WordNet 2024
WITHOUT modifying any similarity vectors or similarity scoring formulas.

Used solely to cleanly separate Review TOP-10 words into:
  1. 핵심 유의어 · 유사 표현 (Synonyms & Near-Synonyms)
  2. 함께 쓰이는 문맥 · 장면 연상어 (Context / Topic Associations, with antonym guard)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
from nltk.corpus import wordnet as pwn

POS_NOUN: int = 1 << 0
POS_PROPER_NOUN: int = 1 << 5
POS_PLURAL_DUP: int = 1 << 7

# Semantic cosine floor prevents unrelated secondary-sense polysemy (e.g. doctor -> play, canyon -> canon)
MIN_SYN_SEMANTIC_COS: float = 0.28
MAX_SYNS_PER_WORD: int = 12


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"

    vocab_data = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    words: List[str] = vocab_data["words"]
    w2i: Dict[str, int] = {w: i for i, w in enumerate(words)}
    n = len(words)
    sem_dims = int(vocab_data.get("semanticDims", 128))

    pos_flags = np.fromfile(data_dir / "pos.bin", dtype=np.uint8)
    sem_raw = np.fromfile(data_dir / "vec_semantic.bin", dtype=np.int8).reshape(n, sem_dims).astype(np.float32)
    norms = np.linalg.norm(sem_raw, axis=1, keepdims=True)
    sem_unit = sem_raw / np.where(norms > 1e-8, norms, 1.0)

    wn_data = json.loads((data_dir / "wordnet.json").read_text(encoding="utf-8"))

    syn_out: Dict[str, List[int]] = {}
    ant_out: Dict[str, List[int]] = {}
    syn_edges = 0
    ant_edges = 0

    for idx, word in enumerate(words):
        f = int(pos_flags[idx])
        if not (f & POS_NOUN) or (f & POS_PROPER_NOUN) or (f & POS_PLURAL_DUP):
            continue

        cand_syns: Set[int] = set()
        cand_ants: Set[int] = set()

        for s in pwn.synsets(word, pos=pwn.NOUN):
            if not any(l.name().lower() == word for l in s.lemmas()):
                continue
            # Same-synset true synonyms + antonyms
            for l in s.lemmas():
                lw = l.name().lower()
                lidx = w2i.get(lw)
                if lidx is not None and lidx != idx:
                    cand_syns.add(lidx)
                for a in l.antonyms():
                    aidx = w2i.get(a.name().lower())
                    if aidx is not None and aidx != idx:
                        cand_ants.add(aidx)

            # Direct 1-hop hypernyms & hyponyms (close substitutable near-synonyms)
            for rel_s in list(s.hypernyms()[:2]) + list(s.hyponyms()[:6]):
                for l in rel_s.lemmas():
                    ridx = w2i.get(l.name().lower())
                    if ridx is not None and ridx != idx:
                        cand_syns.add(ridx)

        # Also include ConceptNet Synonym edges (code 0) from existing wordnet.json
        cn_flat = wn_data.get("cn", {}).get(str(idx), [])
        for k in range(0, len(cn_flat), 2):
            if cn_flat[k + 1] == 0:
                cand_syns.add(cn_flat[k])

        cand_syns -= cand_ants

        # Keep clean noun antonyms
        clean_ants = sorted(
            aidx
            for aidx in cand_ants
            if (pos_flags[aidx] & POS_NOUN) and not (pos_flags[aidx] & (POS_PROPER_NOUN | POS_PLURAL_DUP))
        )
        if clean_ants:
            ant_out[str(idx)] = clean_ants[:6]
            ant_edges += len(clean_ants[:6])

        # Filter synonyms by independent semantic cosine >= MIN_SYN_SEMANTIC_COS to reject polysemy noise
        scored_syns = []
        v_a = sem_unit[idx]
        for sidx in cand_syns:
            sf = int(pos_flags[sidx])
            if not (sf & POS_NOUN) or (sf & (POS_PROPER_NOUN | POS_PLURAL_DUP)):
                continue
            cos_val = float(np.dot(v_a, sem_unit[sidx]))
            if cos_val >= MIN_SYN_SEMANTIC_COS:
                scored_syns.append((cos_val, sidx))

        if scored_syns:
            scored_syns.sort(key=lambda t: (-t[0], t[1]))
            top_ids = [sidx for _, sidx in scored_syns[:MAX_SYNS_PER_WORD]]
            syn_out[str(idx)] = top_ids
            syn_edges += len(top_ids)

    wn_data["version"] = "3.6.1"
    wn_data["syn"] = syn_out
    wn_data["ant"] = ant_out

    out_path = data_dir / "wordnet.json"
    out_path.write_text(json.dumps(wn_data, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Enriched wordnet.json ({size_kb:.1f} KB) with lexical syn/ant (0 similarity changes!): "
        f"{len(syn_out):,} words ({syn_edges:,} syn links), {len(ant_out):,} words ({ant_edges:,} ant links)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
