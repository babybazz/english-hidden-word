#!/usr/bin/env python3
"""Build v3.0 Browser-Native 3-Axis English Semantic Similarity Engine.

Combines 4 complementary linguistic sources into compact Int8 binary + WordNet graph files
for 100% static, zero-API-key, offline-capable classroom execution:

  Axis 1 — Semantic Meaning (`data/vec_semantic.bin`, N x 128 Int8):
    ConceptNet Numberbatch 19.08 (300d) + all-MiniLM-L6-v2 WordNet Dictionary Definitions (384d)
    fused via weighted concatenation & centered PCA.
  Axis 2 — Contextual Co-occurrence (`data/vec_context.bin`, N x 96 Int8):
    GloVe 6B Wikipedia+Gigaword Co-occurrence (300d, ABTT-3) + snowflake-arctic-embed-xs (384d, ABTT-2)
    fused via weighted concatenation & centered PCA.
  Axis 3 — Relational Structure (`data/wordnet.json`):
    Princeton WordNet 3.0 domains (26 lexnames), hypernym taxonomy chains (2,400 concepts),
    and direct synonym / meronym-holonym (part-whole) / antonym links.

Vocabulary hygiene (Devil's Plan "고유명사가 아닌 명사" rule):
  - Deduplicates regular English plurals (e.g., nurses -> nurse, freedoms -> freedom) while
    preserving genuine pluralia-tantum nouns (headphones, sneakers, fireworks, glasses, news...).
  - Tags proper-only nouns (POS_PROPER_NOUN) so countries/mythological names (vulcan, iceland,
    chile) never pollute common-noun Top-10 neighbors, calibration anchors, or auto-reveals.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from fastembed import TextEmbedding
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

NUMBERBATCH_URL: str = (
    "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
    "numberbatch-en-19.08.txt.gz"
)
GLOVE_HF_URL: str = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"

VOCAB_SIZE: int = 20000
SEMANTIC_DIMS: int = 128
CONTEXT_DIMS: int = 96
MIN_ZIPF_SCORE: float = 1.75
INT8_MAX: float = 127.0
VALID_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Web/markup/slang junk tokens excluded from classroom vocabulary
EXCLUDED_JUNK_WORDS: Set[str] = {
    "www", "http", "https", "com", "org", "net", "html", "htm", "php", "css",
    "sql", "xml", "json", "pdf", "jpg", "jpeg", "png", "gif", "svg", "url",
    "etc", "vs", "img", "src", "href", "nbsp", "utf", "ascii", "faq", "lol",
    "omg", "wtf", "idk", "tbh", "imo", "fyi", "asap", "aka", "diy", "btw",
    "lmao", "rofl", "nsfw", "tldr", "stfu", "smh", "ikr",
}

# Genuine English words ending in -s that should NOT be collapsed by plural deduplication
PLURALIA_TANTUM_OR_S_STEM: Set[str] = {
    "headphones", "sneakers", "fireworks", "glasses", "sunglasses", "jeans", "pants",
    "trousers", "shorts", "pajamas", "scissors", "clothes", "stairs", "savings",
    "news", "physics", "politics", "economics", "ethics", "mathematics", "species",
    "series", "headquarters", "binoculars", "fries", "earbuds", "goods", "customs",
    "woods", "thanks", "odds", "outskirts", "belongings", "earnings", "surroundings",
    "groceries", "lyrics", "statistics", "athletics", "gymnastics", "linguistics",
    "tactics", "electronics", "mechanics", "optics", "robotics", "diabetes",
    "measles", "billiards", "darts", "dominoes", "chess", "glass", "grass", "class",
    "brass", "mass", "pass", "bass", "moss", "loss", "boss", "cross", "toss",
    "dress", "press", "stress", "mess", "canvas", "atlas", "chaos", "cosmos",
    "ethos", "pathos", "logos", "status", "campus", "cactus", "radius", "focus",
    "bonus", "virus", "sinus", "genius", "census", "chorus", "circus", "citrus",
    "fungus", "mucus", "octopus", "platypus", "syllabus", "walrus", "crisis",
    "basis", "thesis", "oasis", "axis", "analysis", "diagnosis", "hypothesis",
    "metamorphosis", "photosynthesis", "lens", "gas", "bus", "plus", "bias",
    "alias", "christmas", "compass", "mattress", "fortress", "mistress", "actress",
    "waitress", "princess", "empress", "goddess", "harness", "witness", "business",
    "fitness", "illness", "darkness", "kindness", "happiness", "sadness", "weakness",
    "awareness", "consciousness", "wilderness", "homesickness", "loneliness",
    "forgiveness", "effectiveness", "tennis", "pelvis", "iris", "ibis", "mantis",
    "cannabis", "arthritis", "bronchitis", "hepatitis", "meningitis", "appendix",
    "pajamas", "pliers", "tweezers", "goggles", "leggings", "tights", "earphones",
    "gloves", "boots", "shoes", "socks", "sandals", "slippers", "mittens",
    "quarters", "grounds", "arms", "means", "works", "manners", "morals",
    "premises", "riches", "spoils", "valuables", "refreshments", "credentials",
    "aerobics", "acoustics", "ceramics", "classics", "comics", "cosmetics",
    "genetics", "graphics", "logistics", "metaphysics", "olympics", "phonetics",
    "plastics", "semantics", "therapeutics", "tropics",
}

# POS bitmask flags (must match js/similarity-engine.js)
POS_NOUN: int = 1 << 0
POS_VERB: int = 1 << 1
POS_ADJ: int = 1 << 2
POS_ADV: int = 1 << 3
POS_PRIMARY_NOUN: int = 1 << 4
POS_PROPER_NOUN: int = 1 << 5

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

# v3.0 9-Point Monotonic Calibration (crisp unrelated floor + natural mid-range + >=5 reachable >=95%)
CALIBRATION_CONFIG: Dict[str, object] = {
    "version": "3.0.0",
    "semanticWeight": 0.72,
    "contextWeight": 0.28,
    "wordnetDirectBoost": 0.040,
    "wordnetHypernymBoost": 0.024,
    "wordnetDomainBoost": 0.008,
    "anchorLabels": [
        "p10", "p50", "p85", "p93", "top450", "top140", "top25", "top5_distinct", "top1"
    ],
    "anchorTargets": [0.5, 2.0, 6.5, 11.5, 34.0, 64.0, 87.5, 95.4, 98.6],
    "exactMatchScore": 100.0,
    "minScore": 0.1,
    "maxDistinctScore": 99.4,
    "triggerThreshold": 95.0,
}

# Essential high-school, everyday, food, tech, school, and benchmark nouns (ensures 0 OOV surprises)
MUST_INCLUDE_WORDS: Set[str] = {
    # Raincoat / Weather / Clothing
    "raincoat", "umbrella", "poncho", "mackintosh", "waterproof", "rain", "storm",
    "drizzle", "downpour", "overcoat", "parka", "jacket", "coat", "boot", "puddle",
    "cloud", "thunder", "lightning", "wind", "weather", "forecast", "flood", "monsoon",
    "cardigan", "hoodie", "sweater", "scarf", "mitten", "glove", "sandal", "slipper",
    "sneaker", "sneakers", "jeans", "trousers", "pajamas", "apron", "uniform",
    # Medical / Health
    "doctor", "hospital", "nurse", "medicine", "patient", "clinic", "surgery",
    "physician", "stethoscope", "surgeon", "ambulance", "pharmacy", "syringe",
    "bandage", "thermometer", "vaccine", "immunity", "virus", "injection", "antibody",
    "pandemic", "antibiotic", "vitamin", "allergy", "asthma", "migraine", "insomnia",
    "quarantine", "diagnosis", "prescription", "therapy", "dentist", "pharmacist",
    # School / Library / Study
    "library", "bookshelf", "librarian", "book", "reading", "archive", "bookstore",
    "silence", "quiet", "study", "novel", "magazine", "newspaper", "dictionary",
    "encyclopedia", "textbook", "notebook", "highlighter", "eraser", "stapler",
    "backpack", "binder", "clipboard", "whiteboard", "projector", "auditorium",
    "gymnasium", "locker", "diploma", "syllabus", "essay", "quiz", "homework",
    "scholarship", "tuition", "classmate", "principal", "counselor", "dormitory",
    "cafeteria", "timetable", "curfew", "graduation", "lecture", "semester", "exam",
    # Tech / Modern Daily Life
    "smartphone", "cellphone", "phone", "battery", "screen", "camera", "app",
    "charger", "call", "text", "internet", "laptop", "tablet", "desktop", "keyboard",
    "monitor", "printer", "router", "wifi", "bluetooth", "password", "browser",
    "website", "screenshot", "hashtag", "avatar", "playlist", "podcast", "emoji",
    "earphone", "earbud", "earbuds", "headphone", "headphones", "algorithm",
    "software", "computer", "code", "programming", "data", "drone", "robot", "sensor",
    # Food / Cafe / Kitchen
    "pizza", "cheese", "oven", "slice", "pepperoni", "pasta", "delivery", "dough",
    "tomato", "burger", "sandwich", "fries", "coffee", "cafe", "espresso", "latte",
    "cappuccino", "caffeine", "mug", "bean", "tea", "morning", "barista", "sugar",
    "bakery", "bread", "pastry", "flour", "croissant", "cake", "tiramisu", "muffin",
    "cookie", "donut", "chocolate", "vanilla", "cinnamon", "avocado", "broccoli",
    "cucumber", "strawberry", "watermelon", "pineapple", "mushroom", "banana",
    "smoothie", "milkshake", "ramen", "sushi", "dumpling", "noodle", "ketchup",
    "mustard", "mayonnaise", "spatula", "chopstick", "napkin", "kettle", "teapot",
    "toaster", "blender", "microwave", "refrigerator",
    # Travel / Transport / Places
    "airport", "airplane", "flight", "runway", "pilot", "luggage", "suitcase",
    "passport", "terminal", "customs", "souvenir", "itinerary", "hostel", "resort",
    "subway", "train", "station", "bicycle", "motorcycle", "helmet", "highway",
    "crosswalk", "sidewalk", "bridge", "tunnel", "lighthouse", "beacon", "coast",
    "ship", "harbor", "ocean", "sailor", "museum", "gallery", "statue", "monument",
    "cathedral", "pyramid", "castle", "fortress", "palace", "windmill", "skyscraper",
    # Nature / Earth / Space / Science
    "volcano", "lava", "magma", "eruption", "crater", "ash", "earthquake", "tsunami",
    "glacier", "iceberg", "snow", "frost", "arctic", "typhoon", "hurricane", "tornado",
    "blizzard", "drought", "landslide", "avalanche", "wildfire", "geyser", "canyon",
    "plateau", "peninsula", "archipelago", "savanna", "tundra", "oasis", "lagoon",
    "coral", "reef", "mountain", "valley", "forest", "desert", "waterfall", "island",
    "telescope", "astronomy", "galaxy", "star", "planet", "observatory", "lens",
    "microscope", "bacteria", "cell", "laboratory", "satellite", "orbit", "gravity",
    "mass", "attraction", "ecosystem", "habitat", "biodiversity", "environment",
    "species", "fossil", "ozone", "turbine", "compass", "north", "magnet",
    "navigation", "map", "laser", "radar", "sonar",
    # Music / Art / Animals
    "violin", "cello", "bow", "orchestra", "symphony", "conductor", "melody",
    "concert", "piano", "guitar", "drum", "flute", "trumpet", "choir", "opera",
    "dolphin", "penguin", "octopus", "jellyfish", "butterfly", "dragonfly",
    "mosquito", "squirrel", "hedgehog", "chameleon", "flamingo", "peacock",
    "cheetah", "leopard", "giraffe", "elephant", "kangaroo", "koala", "panda",
    "gorilla", "chimpanzee", "dinosaur",
    # Politics / Abstract / Polysemy / Society
    "democracy", "election", "vote", "voting", "parliament", "constitution",
    "freedom", "liberty", "justice", "fairness", "law", "court", "judge", "lawyer",
    "citizen", "government", "president", "republic", "dictatorship", "inflation",
    "economy", "recession", "currency", "price", "tax", "budget", "bank", "river",
    "deposit", "loan", "vault", "spring", "season", "coil", "fountain", "crane",
    "bird", "hoist", "construction", "pupil", "student", "iris", "eye", "cornea",
    "nostalgia", "memory", "homesickness", "longing", "reminiscence", "empathy",
    "compassion", "sympathy", "kindness", "prejudice", "bias", "stereotype",
    "discrimination", "paradox", "contradiction", "irony", "riddle", "dilemma",
    "predicament", "quandary", "choice", "fireworks", "stadium", "trophy", "medal",
    "marathon", "referee", "skateboard", "snowboard", "surfboard", "parachute",
    "kayak", "lantern", "hammock", "campfire",
}


def load_pack_words(packs_path: Path) -> Set[str]:
    if not packs_path.exists():
        raise FileNotFoundError(f"Packs file not found: {packs_path}")
    data = json.loads(packs_path.read_text(encoding="utf-8"))
    words: Set[str] = set()
    for pack in data.get("packs", []):
        for entry in pack.get("words", []):
            w = str(entry.get("word", "")).strip().lower()
            if w:
                words.add(w)
    return words


def is_redundant_regular_plural(token: str, nb_vocab: Set[str], forced_words: Set[str]) -> bool:
    """Return True if token is a pure regular plural whose singular base exists in Numberbatch."""
    if token in forced_words or token in PLURALIA_TANTUM_OR_S_STEM:
        return False
    if len(token) <= 3 or not token.endswith("s") or token.endswith("ss"):
        return False

    # Check if WordNet has an exact singular-only sense for `token` itself (e.g., "arms", "goods", "lens")
    exact_n = [
        s for s in wn.synsets(token, pos=wn.NOUN)
        if any(l.name().lower() == token for l in s.lemmas())
    ]
    if exact_n:
        return False

    lemma = wn.morphy(token, wn.NOUN)
    if lemma and lemma != token and lemma in nb_vocab:
        # Also verify `token` is not primarily an exact non-noun base word (e.g. "always", "focus")
        exact_other = [
            s for s in wn.synsets(token)
            if s.pos() != wn.NOUN and any(l.name().lower() == token for l in s.lemmas())
        ]
        if not exact_other:
            return True
    return False


def select_clean_vocab_and_load_nb(
    nb_gz_path: Path,
    forced_words: Set[str],
    vocab_size: int,
) -> Tuple[List[str], np.ndarray]:
    """Scan Numberbatch, deduplicate regular plurals, select clean top-N words + load 300d vectors."""
    print(f"[1/6] Scanning & deduplicating vocabulary from {nb_gz_path.name}...")
    all_valid_tokens: Set[str] = set()
    with gzip.open(nb_gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        raw_dims = int(header[1]) if len(header) >= 2 else 300
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            tok = line[:sp]
            if VALID_WORD_RE.match(tok) and tok not in EXCLUDED_JUNK_WORDS:
                all_valid_tokens.add(tok)

    scored_candidates: List[Tuple[float, str]] = []
    forced_found: Set[str] = set()
    skipped_plurals = 0

    for tok in all_valid_tokens:
        if tok in forced_words:
            forced_found.add(tok)
            continue
        z = zipf_frequency(tok, "en")
        if z < MIN_ZIPF_SCORE:
            continue
        if is_redundant_regular_plural(tok, all_valid_tokens, forced_words):
            skipped_plurals += 1
            continue
        scored_candidates.append((z, tok))

    missing_forced = sorted(forced_words - forced_found)
    if missing_forced:
        print(f"      WARNING: {len(missing_forced)} forced words absent from Numberbatch: {missing_forced}")

    scored_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    remaining = max(0, vocab_size - len(forced_found))
    selected_set: Set[str] = set(forced_found)
    for _, tok in scored_candidates[:remaining]:
        selected_set.add(tok)

    print(
        f"      Selected {len(selected_set):,} clean base words "
        f"({len(forced_found)} forced + {len(selected_set) - len(forced_found):,} top freq; "
        f"removed {skipped_plurals:,} redundant regular plurals)"
    )

    print("[2/6] Loading ConceptNet Numberbatch 300d vectors...")
    nb_map: Dict[str, np.ndarray] = {}
    with gzip.open(nb_gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            tok = line[:sp]
            if tok not in selected_set:
                continue
            vec = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
            if vec.shape[0] == raw_dims:
                nb_map[tok] = vec

    ordered_words = sorted(nb_map.keys(), key=lambda w: (-zipf_frequency(w, "en"), w))
    nb_mat = np.vstack([nb_map[w] for w in ordered_words]).astype(np.float32)
    return ordered_words, nb_mat


def load_glove_300d(glove_txt_path: Path, words: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Load GloVe 6B 300d co-occurrence vectors aligned with `words`."""
    print(f"[3/6] Loading GloVe 6B 300d co-occurrence vectors from {glove_txt_path.name}...")
    w2i = {w: i for i, w in enumerate(words)}
    mat = np.zeros((len(words), 300), dtype=np.float32)
    mask = np.zeros(len(words), dtype=bool)
    with open(glove_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            tok = line[:sp]
            idx = w2i.get(tok)
            if idx is None:
                continue
            vec = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
            if vec.shape[0] == 300:
                mat[idx] = vec
                mask[idx] = True
    print(f"      GloVe coverage: {int(mask.sum()):,}/{len(words):,} ({mask.mean() * 100:.1f}%)")
    return mat, mask


def build_wordnet_definition_text(word: str) -> str:
    """Build concise dictionary definition text for neural semantic encoding."""
    syns = wn.synsets(word, pos=wn.NOUN) or wn.synsets(word)
    if not syns:
        return word
    defs: List[str] = []
    for s in syns[:2]:
        g = s.definition()
        if g:
            defs.append(g)
    return f"{word}: {'; '.join(defs)}" if defs else word


def encode_neural_spaces(words: List[str], threads: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Encode WordNet definitions (MiniLM-L6) and contextual word concepts (Arctic-XS)."""
    print(f"[4/6] Encoding {len(words):,} words with MiniLM-L6 (WordNet definitions) + Arctic-XS (contextual)...")
    t0 = time.time()
    def_texts = [build_wordnet_definition_text(w) for w in words]

    mini_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=threads)
    mini_vecs = np.vstack(list(mini_model.embed(def_texts, batch_size=256))).astype(np.float32)
    t1 = time.time()
    print(f"      MiniLM-L6 definitions encoded in {t1 - t0:.1f}s (shape={mini_vecs.shape})")

    arc_model = TextEmbedding(model_name="snowflake/snowflake-arctic-embed-xs", threads=threads)
    arc_vecs = np.vstack(list(arc_model.embed(words, batch_size=256))).astype(np.float32)
    t2 = time.time()
    print(f"      Arctic-XS contextual concepts encoded in {t2 - t1:.1f}s (shape={arc_vecs.shape})")
    return mini_vecs, arc_vecs


def unit_norm(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms > 1e-8, norms, 1.0)


def abtt_postprocess(M: np.ndarray, remove_top: int = 2) -> np.ndarray:
    """All-but-the-Top anisotropy removal (Mu & Viswanath, ICLR 2018)."""
    X = unit_norm(M).copy()
    valid = np.linalg.norm(X, axis=1) > 1e-6
    if not np.any(valid):
        return X
    X[valid] -= X[valid].mean(axis=0, keepdims=True)
    if remove_top > 0:
        cov = (X[valid].T @ X[valid]) / float(valid.sum())
        _, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        top_u = eigvecs[:, -remove_top:].astype(np.float32)
        X[valid] -= (X[valid] @ top_u) @ top_u.T
    return unit_norm(X)


def fuse_pca_quantize(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    weight_a: float,
    weight_b: float,
    target_dims: int,
    label: str,
    mask_b: np.ndarray | None = None,
) -> Tuple[np.ndarray, float, float]:
    """Weighted concatenation of two unit spaces -> centered PCA -> per-row Int8 quantization."""
    ua = unit_norm(mat_a)
    ub = unit_norm(mat_b)

    wa = np.sqrt(weight_a)
    wb = np.sqrt(weight_b)

    # For rows missing mat_b (e.g., rare words absent from GloVe), rescale mat_a to unit norm
    if mask_b is not None:
        a_scale = np.where(mask_b[:, None], wa, 1.0).astype(np.float32)
        b_scale = np.where(mask_b[:, None], wb, 0.0).astype(np.float32)
        fused = np.hstack([ua * a_scale, ub * b_scale]).astype(np.float32)
    else:
        fused = np.hstack([ua * wa, ub * wb]).astype(np.float32)

    fused = unit_norm(fused)
    mean_v = fused.mean(axis=0, keepdims=True)
    centered = fused - mean_v
    cov = (centered.T @ centered) / float(centered.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    proj = eigvecs[:, order[:target_dims]].astype(np.float32)

    explained = float(eigvals[:target_dims].sum() / eigvals.sum())
    reduced = unit_norm(centered @ proj)

    row_max = np.max(np.abs(reduced), axis=1, keepdims=True)
    row_max = np.where(row_max > 1e-8, row_max, 1.0)
    quantized = np.clip(np.rint(reduced / row_max * INT8_MAX), -INT8_MAX, INT8_MAX).astype(np.int8)

    # Measure cosine fidelity vs full pre-PCA fused space
    rng = np.random.default_rng(seed=42)
    n = fused.shape[0]
    ia = rng.integers(0, n, size=6000)
    ib = rng.integers(0, n, size=6000)
    cos_full = np.sum(fused[ia] * fused[ib], axis=1)
    q_unit = unit_norm(quantized.astype(np.float32))
    cos_q = np.sum(q_unit[ia] * q_unit[ib], axis=1)
    corr = float(np.corrcoef(cos_full, cos_q)[0, 1])

    print(
        f"      [{label}] {fused.shape[1]}d -> {target_dims}d Int8 | "
        f"PCA variance={explained * 100:.2f}% | cosine fidelity r={corr:.4f}"
    )
    return quantized, explained, corr


def _lemma_freq(synset, word: str) -> int:
    total = 0
    for lem in synset.lemmas():
        if lem.name().lower() == word:
            total += lem.count()
    return total


def _is_proper_only_noun(word: str, exact_n_syns: list) -> bool:
    """Detect proper-only nouns (countries, mythological figures, cities, persons)."""
    if not exact_n_syns:
        return False
    for syn in exact_n_syns:
        # If any synset is a common noun (no instance_hypernyms AND lowercase lemma exists), NOT proper-only
        has_lower = any(lem.name() == word for lem in syn.lemmas())
        if has_lower and not syn.instance_hypernyms():
            return False
    return True


def build_wordnet_graph(
    words: List[str],
    pack_words: Set[str],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build POS bitmask (including POS_PROPER_NOUN), domains, hypernym chains, and direct relation links."""
    print("[5/6] Building Princeton WordNet 3.0 POS tags, proper-noun filter, taxonomy & relation graph...")

    n = len(words)
    w2i = {w: i for i, w in enumerate(words)}
    pos_flags = np.zeros(n, dtype=np.uint8)
    lex_list = sorted(LEXNAME_KO.keys())
    lex_to_id = {name: i + 1 for i, name in enumerate(lex_list)}

    word_domains: List[int] = [0] * n
    raw_chains: Dict[int, List[str]] = {}
    concept_counter: Counter[str] = Counter()
    direct_links: Dict[int, Set[int]] = defaultdict(set)

    noun_count = 0
    primary_noun_count = 0
    proper_noun_count = 0

    for idx, w in enumerate(words):
        n_syns = wn.synsets(w, pos=wn.NOUN)
        v_syns = wn.synsets(w, pos=wn.VERB)
        a_syns = wn.synsets(w, pos=wn.ADJ)
        r_syns = wn.synsets(w, pos=wn.ADV)

        exact_n = [s for s in n_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_v = [s for s in v_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_a = [s for s in a_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_r = [s for s in r_syns if any(lem.name().lower() == w for lem in s.lemmas())]

        use_n = exact_n if exact_n else n_syns
        use_v = exact_v if exact_v else v_syns
        use_a = exact_a if exact_a else a_syns
        use_r = exact_r if exact_r else r_syns

        is_participle_only = not exact_n and (w.endswith("ed") or w.endswith("ing") or w.endswith("ly"))
        is_proper_only = (w not in pack_words) and _is_proper_only_noun(w, exact_n)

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
        if is_proper_only:
            flags |= POS_PROPER_NOUN
            proper_noun_count += 1

        if w in pack_words:
            flags |= POS_NOUN | POS_PRIMARY_NOUN
            primary_noun_count += 1
        elif (flags & POS_NOUN) and not is_proper_only:
            n_freq = sum(_lemma_freq(s, w) for s in exact_n[:3])
            other_freq = (
                sum(_lemma_freq(s, w) for s in exact_v[:3])
                + sum(_lemma_freq(s, w) for s in exact_a[:3])
                + sum(_lemma_freq(s, w) for s in exact_r[:3])
            )
            only_noun = not (flags & (POS_VERB | POS_ADJ | POS_ADV))
            strong_noun = (
                only_noun
                or (
                    len(exact_n) > 0
                    and n_freq >= other_freq * 0.35
                    and (n_freq > 0 or len(exact_n) >= len(exact_a) + len(exact_r))
                )
                or (not exact_v and not exact_a and not exact_r and len(use_n) > 0)
            )
            if strong_noun:
                flags |= POS_PRIMARY_NOUN
                primary_noun_count += 1

        pos_flags[idx] = flags

        # Extract domain, hypernym chain, and direct WordNet relation links (synonym / meronym / holonym / antonym)
        target_syns = exact_n[:2] if exact_n else (use_n[:1] if (flags & POS_NOUN) else [])
        if target_syns:
            word_domains[idx] = lex_to_id.get(target_syns[0].lexname(), 0)

            chain: List[str] = []
            seen_c: Set[str] = set()
            for syn in target_syns:
                paths = syn.hypernym_paths()
                if paths:
                    for node in list(reversed(paths[0][:-1]))[:6]:
                        cname = node.name().split(".")[0]
                        if cname in GENERIC_HYPERNYMS or cname in seen_c:
                            continue
                        seen_c.add(cname)
                        chain.append(cname)
                        concept_counter[cname] += 1
                        if len(chain) >= 5:
                            break

                # Direct lexical / structural neighbors: synonyms, part/member/substance meronyms & holonyms, antonyms
                rel_syns = [syn]
                rel_syns.extend(syn.part_meronyms()[:4])
                rel_syns.extend(syn.part_holonyms()[:4])
                rel_syns.extend(syn.member_meronyms()[:2])
                rel_syns.extend(syn.member_holonyms()[:2])
                rel_syns.extend(syn.substance_meronyms()[:2])
                rel_syns.extend(syn.substance_holonyms()[:2])

                for rs in rel_syns:
                    for lem in rs.lemmas():
                        rw = lem.name().lower()
                        ridx = w2i.get(rw)
                        if ridx is not None and ridx != idx:
                            direct_links[idx].add(ridx)
                            direct_links[ridx].add(idx)

                for lem in syn.lemmas():
                    for ant in lem.antonyms():
                        aw = ant.name().lower()
                        aidx = w2i.get(aw)
                        if aidx is not None and aidx != idx:
                            direct_links[idx].add(aidx)
                            direct_links[aidx].add(idx)

                if len(chain) >= 5:
                    break

            if chain:
                raw_chains[idx] = chain

    shared_concepts = [c for c, cnt in concept_counter.most_common(2400) if cnt >= 2]
    concept_to_id = {c: i for i, c in enumerate(shared_concepts)}

    compact_chains: Dict[str, List[int]] = {}
    for idx, chain in raw_chains.items():
        ids = [concept_to_id[c] for c in chain if c in concept_to_id][:4]
        if ids:
            compact_chains[str(idx)] = ids

    # Keep up to 12 cleanest direct relation links per word (prioritize common/high-freq nouns)
    compact_links: Dict[str, List[int]] = {}
    total_edges = 0
    for idx, neighs in direct_links.items():
        if not neighs:
            continue
        sorted_n = sorted(neighs)[:12]
        compact_links[str(idx)] = sorted_n
        total_edges += len(sorted_n)

    print(
        f"      WordNet tagged: {noun_count:,} nouns ({primary_noun_count:,} common primary nouns, "
        f"{proper_noun_count:,} proper nouns filtered), {len(shared_concepts):,} hypernyms, "
        f"{total_edges:,} direct syn/meronym/antonym links"
    )

    wordnet_payload: Dict[str, object] = {
        "version": "3.0.0",
        "lexnames": [""] + lex_list,
        "lexnamesKo": [""] + [LEXNAME_KO[k] for k in lex_list],
        "domains": word_domains,
        "concepts": shared_concepts,
        "chains": compact_chains,
        "links": compact_links,
    }
    return pos_flags, wordnet_payload


def save_outputs(
    repo_root: Path,
    words: List[str],
    sem_q: np.ndarray,
    ctx_q: np.ndarray,
    pos_flags: np.ndarray,
    wordnet_payload: Dict[str, object],
    stats: Dict[str, float],
) -> None:
    """Write v3.0 browser assets into data/."""
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sem_path = data_dir / "vec_semantic.bin"
    ctx_path = data_dir / "vec_context.bin"
    pos_path = data_dir / "pos.bin"
    vocab_path = data_dir / "vocab.json"
    wordnet_path = data_dir / "wordnet.json"

    print(f"[6/6] Writing v3.0 outputs into {data_dir}...")
    sem_q.tofile(sem_path)
    ctx_q.tofile(ctx_path)
    pos_flags.tofile(pos_path)

    meta = {
        "version": "3.0.0",
        "source": (
            "3-Axis Hybrid: ConceptNet Numberbatch 19.08 + MiniLM-L6 WordNet Definitions "
            "(Semantic 128d) + Arctic-XS & GloVe 6B Co-occurrence (Context 96d) + Princeton WordNet 3.0 Graph"
        ),
        "count": len(words),
        "dims": int(sem_q.shape[1]),
        "semanticDims": int(sem_q.shape[1]),
        "contextDims": int(ctx_q.shape[1]),
        "semanticPcaVariance": round(stats["sem_var"], 4),
        "semanticFidelityR": round(stats["sem_r"], 4),
        "contextPcaVariance": round(stats["ctx_var"], 4),
        "contextFidelityR": round(stats["ctx_r"], 4),
        "calibration": CALIBRATION_CONFIG,
        "words": words,
    }
    vocab_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    wordnet_path.write_text(json.dumps(wordnet_payload, separators=(",", ":")), encoding="utf-8")

    # Remove legacy v2.0 vectors.bin if present so repo stays lean
    legacy_vec = data_dir / "vectors.bin"
    if legacy_vec.exists():
        legacy_vec.unlink()

    total_mb = (
        sem_path.stat().st_size
        + ctx_path.stat().st_size
        + pos_path.stat().st_size
        + vocab_path.stat().st_size
        + wordnet_path.stat().st_size
    ) / (1024 * 1024)
    print(
        f"      Done! vec_semantic.bin={sem_path.stat().st_size / (1024*1024):.2f} MB | "
        f"vec_context.bin={ctx_path.stat().st_size / (1024*1024):.2f} MB | "
        f"vocab.json={vocab_path.stat().st_size / 1024:.1f} KB | "
        f"pos.bin={pos_path.stat().st_size / 1024:.1f} KB | "
        f"wordnet.json={wordnet_path.stat().st_size / 1024:.1f} KB | "
        f"TOTAL={total_mb:.2f} MB"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build v3.0 3-Axis English Similarity Engine.")
    parser.add_argument("--numberbatch", type=Path, required=True, help="Path to numberbatch-en-19.08.txt.gz")
    parser.add_argument("--glove", type=Path, required=True, help="Path to glove.6B.300d.txt")
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--semantic-dims", type=int, default=SEMANTIC_DIMS)
    parser.add_argument("--context-dims", type=int, default=CONTEXT_DIMS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    packs_path = repo_root / "data" / "packs.json"

    for label, p in [("Numberbatch", args.numberbatch), ("GloVe", args.glove)]:
        if not p.exists():
            print(f"Error: {label} file not found: {p}", file=sys.stderr)
            return 1

    pack_words = load_pack_words(packs_path)
    forced_words = pack_words | MUST_INCLUDE_WORDS

    words, nb_300 = select_clean_vocab_and_load_nb(args.numberbatch, forced_words, args.vocab_size)
    glove_300, glove_mask = load_glove_300d(args.glove, words)
    mini_def_384, arc_ctx_384 = encode_neural_spaces(words, threads=args.threads)

    # Apply All-but-the-Top anisotropy removal to contextual/neural embeddings
    nb_unit = unit_norm(nb_300)
    mini_abtt = abtt_postprocess(mini_def_384, remove_top=2)
    arc_abtt = abtt_postprocess(arc_ctx_384, remove_top=2)
    glove_abtt = abtt_postprocess(glove_300, remove_top=3)

    # Axis 1: Semantic Meaning = 72% Numberbatch + 28% MiniLM WordNet Definitions -> 128d Int8
    sem_q, sem_var, sem_r = fuse_pca_quantize(
        nb_unit, mini_abtt, 0.72, 0.28, args.semantic_dims, "Axis 1: Semantic Meaning"
    )
    # Axis 2: Contextual Co-occurrence = 55% Arctic-XS Contextual + 45% GloVe 6B -> 96d Int8
    ctx_q, ctx_var, ctx_r = fuse_pca_quantize(
        arc_abtt, glove_abtt, 0.55, 0.45, args.context_dims, "Axis 2: Contextual Co-occurrence", mask_b=glove_mask
    )

    pos_flags, wordnet_payload = build_wordnet_graph(words, pack_words)
    save_outputs(
        repo_root,
        words,
        sem_q,
        ctx_q,
        pos_flags,
        wordnet_payload,
        {"sem_var": sem_var, "sem_r": sem_r, "ctx_var": ctx_var, "ctx_r": ctx_r},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
