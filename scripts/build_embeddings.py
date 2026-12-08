#!/usr/bin/env python3
"""Build v3.5 Browser-Native 3-Axis English Similarity & Human Common-Sense Knowledge Engine.

Major upgrades over v3.0:
  1. Expanded Noun-First Vocabulary (28,000 clean base words -> ~17,000+ common English nouns,
     more than 2x v3.0's 8,242 nouns!) by prioritizing common nouns and removing redundant plurals.
  2. 3-Authority Modern POS Tagging (Open English WordNet 2024 + Princeton WordNet 3.0 +
     ConceptNet 5.7 Wiktionary /c/en/*/n) so modern post-2006 nouns (smartphone, barista, hoodie,
     ramen, kimchi, podcast, emoji, whiteboard, bluetooth, malware, selfie, etc.) are 100% valid
     in Nouns-Only mode with accurate definitions.
  3. ConceptNet 5.7 Human Common-Sense Graph (`AtLocation`, `UsedFor`, `PartOf`, `HasA`, `MadeOf`,
     `Causes`, `Synonym`, `IsA`, `RelatedTo`) fused into BOTH:
       - Offline OEWN-2024 + ConceptNet enriched MiniLM-L6 semantic embeddings (`vec_semantic.bin`)
       - Runtime typed knowledge graph inside `data/wordnet.json` (`cn` typed links) for both
         similarity calibration and exact Korean relationship explanations!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import wn as oewn_lib
from fastembed import TextEmbedding
from nltk.corpus import wordnet as pwn
from wordfreq import zipf_frequency

VOCAB_SIZE: int = 28000
TARGET_COMMON_NOUNS: int = 18500
SEMANTIC_DIMS: int = 128
CONTEXT_DIMS: int = 96
MIN_NOUN_ZIPF: float = 1.25
MIN_OTHER_ZIPF: float = 2.05
INT8_MAX: float = 127.0
VALID_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Web/markup/slang junk tokens excluded from classroom vocabulary
EXCLUDED_JUNK_WORDS: Set[str] = {
    "www", "http", "https", "com", "org", "net", "html", "htm", "php", "css",
    "sql", "xml", "json", "pdf", "jpg", "jpeg", "png", "gif", "svg", "url",
    "etc", "vs", "img", "src", "href", "nbsp", "utf", "ascii", "faq", "lol",
    "omg", "wtf", "idk", "tbh", "imo", "fyi", "asap", "aka", "diy", "btw",
    "lmao", "rofl", "nsfw", "tldr", "stfu", "smh", "ikr", "idk", "wtf",
    "xxx", "porn", "nsfl", "lmao", "haha", "hehe", "uhh", "umm", "hmm",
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
    "pliers", "tweezers", "goggles", "leggings", "tights", "earphones", "nachos",
    "gloves", "boots", "shoes", "socks", "sandals", "slippers", "mittens",
    "quarters", "grounds", "arms", "means", "works", "manners", "morals",
    "premises", "riches", "spoils", "valuables", "refreshments", "credentials",
    "aerobics", "acoustics", "ceramics", "classics", "comics", "cosmetics",
    "genetics", "graphics", "logistics", "metaphysics", "olympics", "phonetics",
    "plastics", "semantics", "therapeutics", "tropics", "esports", "chopsticks",
    "cornflakes", "braces", "overalls", "suspenders", "headset", "earbud",
}

# POS bitmask flags (must match js/similarity-engine.js)
POS_NOUN: int = 1 << 0
POS_VERB: int = 1 << 1
POS_ADJ: int = 1 << 2
POS_ADV: int = 1 << 3
POS_PRIMARY_NOUN: int = 1 << 4
POS_PROPER_NOUN: int = 1 << 5

# Typed ConceptNet / Common-Sense Relation Codes (must match js/similarity-engine.js)
REL_SYNONYM_ISA: int = 0   # 유의·상위 개념 (Synonym, IsA)
REL_PART_WHOLE: int = 1    # 부분·구성 관계 (PartOf, HasA, MadeOf, Meronym/Holonym)
REL_USED_FOR: int = 2      # 용도·기능 관계 (UsedFor, CapableOf)
REL_LOCATION: int = 3      # 장소·장면 공생 (AtLocation)
REL_CAUSE: int = 4         # 원인·결과 관계 (Causes, MotivatedByGoal)
REL_ASSOCIATION: int = 5   # 인간 핵심 연상 (High-weight RelatedTo)

CN_REL_MAP: Dict[str, Tuple[int, float]] = {
    "Synonym": (REL_SYNONYM_ISA, 1.5),
    "IsA": (REL_SYNONYM_ISA, 2.0),
    "PartOf": (REL_PART_WHOLE, 1.5),
    "HasA": (REL_PART_WHOLE, 1.5),
    "MadeOf": (REL_PART_WHOLE, 1.5),
    "UsedFor": (REL_USED_FOR, 1.5),
    "CapableOf": (REL_USED_FOR, 2.0),
    "AtLocation": (REL_LOCATION, 1.5),
    "Causes": (REL_CAUSE, 1.5),
    "MotivatedByGoal": (REL_CAUSE, 2.0),
    "RelatedTo": (REL_ASSOCIATION, 2.4),
}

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
    "version": "3.5.0",
    "semanticWeight": 0.72,
    "contextWeight": 0.28,
    "wordnetDirectBoost": 0.042,
    "wordnetHypernymBoost": 0.024,
    "wordnetDomainBoost": 0.008,
    "cnRelationBoosts": [0.042, 0.048, 0.046, 0.044, 0.042, 0.034],
    "anchorLabels": [
        "p10", "p50", "p85", "p93", "top450", "top140", "top25", "top5_distinct", "top1"
    ],
    "anchorTargets": [0.5, 2.0, 6.5, 11.5, 34.0, 64.0, 87.5, 95.4, 98.6],
    "exactMatchScore": 100.0,
    "minScore": 0.1,
    "maxDistinctScore": 99.4,
    "triggerThreshold": 95.0,
}

# Modern trademarks, tech brands, and proper nouns not in 2006 WordNet 3.0
MODERN_BRAND_PROPER_NOUNS: Set[str] = {
    "iphone", "ipad", "ipod", "macbook", "imac", "airpods", "ios", "macos",
    "starbucks", "mcdonalds", "kfc", "walmart", "costco", "ikea",
    "google", "youtube", "facebook", "instagram", "tiktok", "whatsapp", "snapchat",
    "netflix", "spotify", "microsoft", "samsung", "sony",
    "nintendo", "playstation", "xbox", "intel", "nvidia", "tesla", "uber", "airbnb",
    "wikipedia", "reddit", "linkedin", "pinterest", "disney", "nike", "adidas",
    "gucci", "rolex", "ferrari", "porsche", "toyota", "honda", "hyundai", "bmw",
    "mercedes", "volkswagen", "pepsi", "coca", "moya",
}

# Verified modern common nouns guaranteed to be tagged as common primary nouns even if post-2006
MODERN_COMMON_NOUNS: Set[str] = {
    "smartphone", "smartwatch", "podcast", "emoji", "selfie", "hashtag", "avatar",
    "earbud", "earbuds", "bluetooth", "screenshot", "webcam", "charger", "drone",
    "meme", "blog", "vlog", "streaming", "cybersecurity", "firewall", "malware",
    "phishing", "algorithm", "software", "hardware", "app", "laptop", "tablet",
    "desktop", "browser", "website", "wifi", "playlist", "barista", "pepperoni",
    "tiramisu", "croissant", "cappuccino", "espresso", "latte", "smoothie",
    "milkshake", "ramen", "sushi", "kimchi", "bibimbap", "dumpling", "noodle",
    "burrito", "taco", "nachos", "guacamole", "avocado", "matcha", "waffle",
    "pancake", "cupcake", "cheesecake", "popcorn", "pretzel", "bagel", "scone",
    "macaron", "gelato", "highlighter", "textbook", "workbook", "flashcard",
    "whiteboard", "blackboard", "lunchbox", "backpack", "dormitory", "cafeteria",
    "timetable", "curfew", "homeroom", "valedictorian", "yearbook", "hoodie",
    "sneaker", "sneakers", "sunscreen", "rollercoaster", "treadmill", "dumbbell",
    "taekwondo", "badminton", "archery", "origami", "calligraphy", "graffiti",
    "ukulele", "harmonica", "saxophone", "xylophone", "heatwave", "raindrop",
    "snowflake", "sunflower", "dandelion", "firefly", "ladybug", "hedgehog",
    "chameleon", "flamingo", "platypus", "narwhal", "capybara", "alpaca", "sloth",
    "otter", "meerkat", "kaleidoscope", "photosynthesis", "microplastic",
    "sustainability", "biodiversity", "tsunami", "wildfire", "avalanche",
    "blizzard", "puddle", "crosswalk", "subway", "headphones", "fireworks",
}

# High-value classroom common-sense scene bridges (supplements static corpora blind spots!)
CURATED_SCENE_RELATIONS: List[Tuple[str, str, int]] = [
    # Library / Reading / School
    ("library", "silence", REL_LOCATION),
    ("library", "quiet", REL_LOCATION),
    ("library", "study", REL_USED_FOR),
    ("library", "book", REL_PART_WHOLE),
    ("library", "novel", REL_LOCATION),
    ("library", "librarian", REL_LOCATION),
    ("library", "reading", REL_USED_FOR),
    ("library", "bookshelf", REL_PART_WHOLE),
    ("classroom", "teacher", REL_LOCATION),
    ("classroom", "student", REL_LOCATION),
    ("classroom", "whiteboard", REL_PART_WHOLE),
    ("classroom", "blackboard", REL_PART_WHOLE),
    ("classroom", "desk", REL_PART_WHOLE),
    ("classroom", "homework", REL_ASSOCIATION),
    ("exam", "study", REL_CAUSE),
    ("exam", "grade", REL_CAUSE),
    ("exam", "score", REL_CAUSE),
    ("exam", "stress", REL_CAUSE),
    ("exam", "pencil", REL_USED_FOR),
    ("exam", "classroom", REL_LOCATION),
    ("backpack", "textbook", REL_LOCATION),
    ("backpack", "notebook", REL_LOCATION),
    ("backpack", "lunchbox", REL_LOCATION),
    # Smartphone / Tech
    ("smartphone", "call", REL_USED_FOR),
    ("smartphone", "text", REL_USED_FOR),
    ("smartphone", "message", REL_USED_FOR),
    ("smartphone", "charger", REL_USED_FOR),
    ("smartphone", "battery", REL_PART_WHOLE),
    ("smartphone", "screen", REL_PART_WHOLE),
    ("smartphone", "camera", REL_PART_WHOLE),
    ("smartphone", "app", REL_PART_WHOLE),
    ("smartphone", "wifi", REL_USED_FOR),
    ("smartphone", "selfie", REL_USED_FOR),
    ("smartphone", "emoji", REL_ASSOCIATION),
    ("smartphone", "earbud", REL_ASSOCIATION),
    ("smartphone", "screenshot", REL_USED_FOR),
    ("laptop", "keyboard", REL_PART_WHOLE),
    ("laptop", "screen", REL_PART_WHOLE),
    ("laptop", "charger", REL_USED_FOR),
    ("laptop", "wifi", REL_USED_FOR),
    ("podcast", "microphone", REL_USED_FOR),
    ("podcast", "headphones", REL_USED_FOR),
    ("podcast", "radio", REL_SYNONYM_ISA),
    # Weather / Raincoat
    ("raincoat", "umbrella", REL_USED_FOR),
    ("raincoat", "storm", REL_ASSOCIATION),
    ("raincoat", "puddle", REL_LOCATION),
    ("raincoat", "drizzle", REL_ASSOCIATION),
    ("raincoat", "boot", REL_ASSOCIATION),
    ("raincoat", "poncho", REL_SYNONYM_ISA),
    ("raincoat", "overcoat", REL_SYNONYM_ISA),
    ("raincoat", "hoodie", REL_SYNONYM_ISA),
    ("umbrella", "storm", REL_USED_FOR),
    ("umbrella", "puddle", REL_LOCATION),
    ("umbrella", "sunscreen", REL_ASSOCIATION),
    ("sunscreen", "beach", REL_LOCATION),
    ("sunscreen", "summer", REL_ASSOCIATION),
    ("sunscreen", "sunburn", REL_CAUSE),
    # Food / Cafe
    ("pizza", "delivery", REL_ASSOCIATION),
    ("pizza", "cheese", REL_PART_WHOLE),
    ("pizza", "pepperoni", REL_PART_WHOLE),
    ("pizza", "oven", REL_LOCATION),
    ("pizza", "slice", REL_PART_WHOLE),
    ("pizza", "dough", REL_PART_WHOLE),
    ("coffee", "morning", REL_ASSOCIATION),
    ("coffee", "barista", REL_ASSOCIATION),
    ("coffee", "cafe", REL_LOCATION),
    ("coffee", "caffeine", REL_PART_WHOLE),
    ("coffee", "mug", REL_USED_FOR),
    ("coffee", "espresso", REL_SYNONYM_ISA),
    ("coffee", "latte", REL_SYNONYM_ISA),
    ("barista", "cafe", REL_LOCATION),
    ("barista", "espresso", REL_USED_FOR),
    ("barista", "latte", REL_USED_FOR),
    ("barista", "cappuccino", REL_USED_FOR),
    ("bakery", "bread", REL_LOCATION),
    ("bakery", "croissant", REL_LOCATION),
    ("bakery", "oven", REL_PART_WHOLE),
    ("bakery", "flour", REL_PART_WHOLE),
    ("bakery", "pastry", REL_LOCATION),
    ("ramen", "noodle", REL_PART_WHOLE),
    ("ramen", "broth", REL_PART_WHOLE),
    ("ramen", "chopstick", REL_USED_FOR),
    ("kimchi", "cabbage", REL_PART_WHOLE),
    ("kimchi", "fermentation", REL_CAUSE),
    ("kimchi", "rice", REL_ASSOCIATION),
    # Medical / Health
    ("doctor", "hospital", REL_LOCATION),
    ("doctor", "nurse", REL_LOCATION),
    ("doctor", "patient", REL_LOCATION),
    ("doctor", "stethoscope", REL_USED_FOR),
    ("doctor", "surgery", REL_USED_FOR),
    ("doctor", "medicine", REL_USED_FOR),
    ("doctor", "clinic", REL_LOCATION),
    ("doctor", "prescription", REL_USED_FOR),
    ("hospital", "ambulance", REL_LOCATION),
    ("hospital", "nurse", REL_LOCATION),
    ("hospital", "surgery", REL_LOCATION),
    ("hospital", "emergency", REL_LOCATION),
    ("vaccine", "immunity", REL_CAUSE),
    ("vaccine", "syringe", REL_USED_FOR),
    ("vaccine", "virus", REL_CAUSE),
    ("vaccine", "injection", REL_USED_FOR),
    # Travel / Transport / Nature / Science
    ("airport", "passport", REL_LOCATION),
    ("airport", "luggage", REL_LOCATION),
    ("airport", "runway", REL_PART_WHOLE),
    ("airport", "airplane", REL_LOCATION),
    ("airport", "pilot", REL_LOCATION),
    ("airport", "flight", REL_LOCATION),
    ("airport", "suitcase", REL_LOCATION),
    ("airport", "customs", REL_PART_WHOLE),
    ("subway", "commute", REL_USED_FOR),
    ("subway", "station", REL_PART_WHOLE),
    ("subway", "tunnel", REL_LOCATION),
    ("subway", "platform", REL_PART_WHOLE),
    ("volcano", "lava", REL_PART_WHOLE),
    ("volcano", "magma", REL_PART_WHOLE),
    ("volcano", "ash", REL_CAUSE),
    ("volcano", "eruption", REL_CAUSE),
    ("volcano", "crater", REL_PART_WHOLE),
    ("volcano", "earthquake", REL_CAUSE),
    ("volcano", "smoke", REL_CAUSE),
    ("glacier", "iceberg", REL_CAUSE),
    ("glacier", "arctic", REL_LOCATION),
    ("glacier", "snow", REL_PART_WHOLE),
    ("lighthouse", "coast", REL_LOCATION),
    ("lighthouse", "beacon", REL_PART_WHOLE),
    ("lighthouse", "ship", REL_USED_FOR),
    ("lighthouse", "harbor", REL_LOCATION),
    ("telescope", "star", REL_USED_FOR),
    ("telescope", "galaxy", REL_USED_FOR),
    ("telescope", "observatory", REL_LOCATION),
    ("telescope", "lens", REL_PART_WHOLE),
    ("telescope", "astronomy", REL_USED_FOR),
    ("microscope", "cell", REL_USED_FOR),
    ("microscope", "bacteria", REL_USED_FOR),
    ("microscope", "laboratory", REL_LOCATION),
    ("microscope", "lens", REL_PART_WHOLE),
    ("photosynthesis", "sunlight", REL_CAUSE),
    ("photosynthesis", "leaf", REL_LOCATION),
    ("photosynthesis", "oxygen", REL_CAUSE),
    ("photosynthesis", "plant", REL_LOCATION),
    ("photosynthesis", "chlorophyll", REL_PART_WHOLE),
    # Politics / Society / Music
    ("democracy", "vote", REL_PART_WHOLE),
    ("democracy", "election", REL_PART_WHOLE),
    ("democracy", "citizen", REL_PART_WHOLE),
    ("democracy", "parliament", REL_PART_WHOLE),
    ("democracy", "constitution", REL_PART_WHOLE),
    ("democracy", "freedom", REL_CAUSE),
    ("democracy", "law", REL_PART_WHOLE),
    ("orchestra", "conductor", REL_PART_WHOLE),
    ("orchestra", "violin", REL_PART_WHOLE),
    ("orchestra", "cello", REL_PART_WHOLE),
    ("orchestra", "symphony", REL_USED_FOR),
    ("orchestra", "concert", REL_LOCATION),
    ("alarm", "morning", REL_ASSOCIATION),
    ("alarm", "sleep", REL_CAUSE),
    ("alarm", "clock", REL_SYNONYM_ISA),
    ("alarm", "siren", REL_SYNONYM_ISA),
    ("firefly", "glow", REL_USED_FOR),
    ("firefly", "summer", REL_LOCATION),
    ("firefly", "night", REL_LOCATION),
    ("chameleon", "camouflage", REL_USED_FOR),
    ("chameleon", "lizard", REL_SYNONYM_ISA),
    ("origami", "paper", REL_PART_WHOLE),
    ("origami", "crane", REL_ASSOCIATION),
    ("ukulele", "guitar", REL_SYNONYM_ISA),
    ("ukulele", "string", REL_PART_WHOLE),
    ("taekwondo", "kick", REL_PART_WHOLE),
    ("taekwondo", "karate", REL_SYNONYM_ISA),
    ("taekwondo", "belt", REL_PART_WHOLE),
]

MUST_INCLUDE_WORDS: Set[str] = MODERN_COMMON_NOUNS | {
    "raincoat", "umbrella", "poncho", "mackintosh", "waterproof", "rain", "storm",
    "drizzle", "downpour", "overcoat", "parka", "jacket", "coat", "boot", "puddle",
    "cloud", "thunder", "lightning", "wind", "weather", "forecast", "flood", "monsoon",
    "cardigan", "sweater", "scarf", "mitten", "glove", "sandal", "slipper", "jeans",
    "trousers", "pajamas", "apron", "uniform", "doctor", "hospital", "nurse",
    "medicine", "patient", "clinic", "surgery", "physician", "stethoscope", "surgeon",
    "ambulance", "pharmacy", "syringe", "bandage", "thermometer", "vaccine", "immunity",
    "virus", "injection", "antibody", "pandemic", "antibiotic", "vitamin", "allergy",
    "asthma", "migraine", "insomnia", "quarantine", "diagnosis", "prescription",
    "therapy", "dentist", "pharmacist", "library", "bookshelf", "librarian", "book",
    "reading", "archive", "bookstore", "silence", "quiet", "study", "novel",
    "magazine", "newspaper", "dictionary", "encyclopedia", "notebook", "eraser",
    "stapler", "binder", "clipboard", "projector", "auditorium", "gymnasium", "locker",
    "diploma", "syllabus", "essay", "quiz", "homework", "scholarship", "tuition",
    "classmate", "principal", "counselor", "graduation", "lecture", "semester", "exam",
    "cellphone", "phone", "battery", "screen", "camera", "call", "text", "internet",
    "keyboard", "monitor", "printer", "router", "password", "computer", "code",
    "programming", "data", "robot", "sensor", "pizza", "cheese", "oven", "slice",
    "pasta", "delivery", "dough", "tomato", "burger", "sandwich", "fries", "coffee",
    "cafe", "caffeine", "mug", "bean", "tea", "morning", "sugar", "bakery", "bread",
    "pastry", "flour", "cake", "muffin", "cookie", "donut", "chocolate", "vanilla",
    "cinnamon", "broccoli", "cucumber", "strawberry", "watermelon", "pineapple",
    "mushroom", "banana", "ketchup", "mustard", "mayonnaise", "spatula", "chopstick",
    "napkin", "kettle", "teapot", "toaster", "blender", "microwave", "refrigerator",
    "airport", "airplane", "flight", "runway", "pilot", "luggage", "suitcase",
    "passport", "terminal", "customs", "souvenir", "itinerary", "hostel", "resort",
    "train", "station", "bicycle", "motorcycle", "helmet", "highway", "sidewalk",
    "bridge", "tunnel", "lighthouse", "beacon", "coast", "ship", "harbor", "ocean",
    "sailor", "museum", "gallery", "statue", "monument", "cathedral", "pyramid",
    "castle", "fortress", "palace", "windmill", "skyscraper", "volcano", "lava",
    "magma", "eruption", "crater", "ash", "earthquake", "glacier", "iceberg", "snow",
    "frost", "arctic", "typhoon", "hurricane", "tornado", "drought", "landslide",
    "geyser", "canyon", "plateau", "peninsula", "archipelago", "savanna", "tundra",
    "oasis", "lagoon", "coral", "reef", "mountain", "valley", "forest", "desert",
    "waterfall", "island", "telescope", "astronomy", "galaxy", "star", "planet",
    "observatory", "lens", "microscope", "bacteria", "cell", "laboratory", "satellite",
    "orbit", "gravity", "mass", "attraction", "ecosystem", "habitat", "environment",
    "species", "fossil", "ozone", "turbine", "compass", "north", "magnet", "navigation",
    "map", "laser", "radar", "sonar", "violin", "cello", "bow", "orchestra", "symphony",
    "conductor", "melody", "concert", "piano", "guitar", "drum", "flute", "trumpet",
    "choir", "opera", "dolphin", "penguin", "octopus", "jellyfish", "butterfly",
    "dragonfly", "mosquito", "squirrel", "peacock", "cheetah", "leopard", "giraffe",
    "elephant", "kangaroo", "koala", "panda", "gorilla", "chimpanzee", "dinosaur",
    "democracy", "election", "vote", "voting", "parliament", "constitution", "freedom",
    "liberty", "justice", "fairness", "law", "court", "judge", "lawyer", "citizen",
    "government", "president", "republic", "dictatorship", "inflation", "economy",
    "recession", "currency", "price", "tax", "budget", "bank", "river", "deposit",
    "loan", "vault", "spring", "season", "coil", "fountain", "crane", "bird", "hoist",
    "construction", "pupil", "student", "iris", "eye", "cornea", "nostalgia", "memory",
    "homesickness", "longing", "reminiscence", "empathy", "compassion", "sympathy",
    "kindness", "prejudice", "bias", "stereotype", "discrimination", "paradox",
    "contradiction", "irony", "riddle", "dilemma", "predicament", "quandary", "choice",
    "stadium", "trophy", "medal", "marathon", "referee", "skateboard", "snowboard",
    "surfboard", "parachute", "kayak", "lantern", "hammock", "campfire", "chlorophyll",
    "sunlight", "oxygen", "cabbage", "fermentation", "broth", "camouflage", "lizard",
    "karate", "sunburn", "commute", "platform", "glow", "alarm", "clock", "siren",
    "chalkboard", "sunflower", "earphone", "cram", "freshman", "sophomore", "junior",
    "senior", "fencing", "surfing", "carousel", "ferris", "broccoli", "eggplant",
    "zucchini", "cauliflower", "asparagus", "pistachio", "hazelnut", "walnut",
    "almond", "peanut", "chestnut", "pomegranate", "persimmon", "tangerine",
    "blueberry", "raspberry", "blackberry", "grapefruit", "lavender", "hibiscus",
    "bamboo", "cactus", "porcupine", "armadillo", "anteater", "llama", "walrus",
    "manatee", "stingray", "seahorse", "starfish", "lobster", "oyster", "pelican",
    "woodpecker", "hummingbird", "toucan", "ostrich", "grasshopper", "caterpillar",
    "scorpion", "tarantula", "iguana", "gecko", "salamander", "tortoise", "crocodile",
    "alligator", "barometer", "speedometer", "metronome", "megaphone", "microphone",
    "accordion", "tambourine", "mandolin", "banjo", "bagpipe", "clarinet", "oboe",
    "trombone", "tuba", "synthesizer", "watercolor", "charcoal", "easel", "palette",
    "sculpture", "mosaic", "mural", "tapestry", "embroidery", "pottery", "porcelain",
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


def scan_conceptnet_pos_and_raw_edges(
    cn_tsv_path: Path,
) -> Tuple[Set[str], Set[str]]:
    """Fast first pass over ConceptNet EN TSV to gather Wiktionary /n nouns and non-nouns."""
    print(f"[1/7] Scanning ConceptNet 5.7 Wiktionary POS tags from {cn_tsv_path.name}...")
    cn_nouns: Set[str] = set()
    cn_non_nouns: Set[str] = set()
    with open(cn_tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split("\t", 3)
            if len(parts) < 3:
                continue
            for uri in (parts[1], parts[2]):
                segs = uri.split("/")
                if len(segs) >= 5:
                    w = segs[3]
                    pos_c = segs[4]
                    if pos_c == "n":
                        cn_nouns.add(w)
                    elif pos_c in ("v", "a", "r", "s"):
                        cn_non_nouns.add(w)
    print(f"      ConceptNet Wiktionary nouns: {len(cn_nouns):,}")
    return cn_nouns, cn_non_nouns


def is_redundant_regular_plural(token: str, nb_vocab: Set[str], forced_words: Set[str]) -> bool:
    if token in forced_words or token in PLURALIA_TANTUM_OR_S_STEM:
        return False
    if len(token) <= 3 or not token.endswith("s") or token.endswith("ss"):
        return False

    exact_n = [
        s for s in pwn.synsets(token, pos=pwn.NOUN)
        if any(l.name().lower() == token for l in s.lemmas())
    ]
    if exact_n:
        return False

    lemma = pwn.morphy(token, pwn.NOUN)
    if lemma and lemma != token and lemma in nb_vocab:
        exact_other = [
            s for s in pwn.synsets(token)
            if s.pos() != pwn.NOUN and any(l.name().lower() == token for l in s.lemmas())
        ]
        if not exact_other:
            return True
    return False


def _is_proper_only_pwn(word: str, exact_n_syns: list) -> bool:
    if not exact_n_syns:
        return False
    for syn in exact_n_syns:
        has_lower = any(lem.name() == word for lem in syn.lemmas())
        if has_lower and not syn.instance_hypernyms():
            return False
    return True


def select_noun_first_vocab_and_load_nb(
    nb_gz_path: Path,
    forced_words: Set[str],
    oewn_nouns: Set[str],
    cn_nouns: Set[str],
    vocab_size: int,
) -> Tuple[List[str], np.ndarray]:
    """Select 28,000 clean base words prioritizing common English nouns + load Numberbatch 300d."""
    print(f"[2/7] Selecting {vocab_size:,} clean noun-first words from {nb_gz_path.name}...")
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

    forced_found: Set[str] = set()
    common_noun_cands: List[Tuple[float, str]] = []
    other_cands: List[Tuple[float, str]] = []
    skipped_plurals = 0

    for tok in all_valid_tokens:
        if tok in forced_words:
            forced_found.add(tok)
            continue
        z = zipf_frequency(tok, "en")
        if z < MIN_NOUN_ZIPF:
            continue
        if is_redundant_regular_plural(tok, all_valid_tokens, forced_words):
            skipped_plurals += 1
            continue

        # Check if `tok` is a common noun in OEWN 2024, Princeton WordNet 3.0, or ConceptNet Wiktionary
        pwn_exact_n = [
            s for s in pwn.synsets(tok, pos=pwn.NOUN)
            if any(l.name().lower() == tok for l in s.lemmas())
        ]
        is_proper = _is_proper_only_pwn(tok, pwn_exact_n)
        is_noun_any = (bool(pwn_exact_n) or (tok in oewn_nouns) or (tok in cn_nouns)) and not is_proper
        is_participle_only = not pwn_exact_n and (tok not in oewn_nouns) and (
            tok.endswith("ed") or tok.endswith("ing") or tok.endswith("ly")
        )

        if is_noun_any and not is_participle_only:
            common_noun_cands.append((z, tok))
        elif z >= MIN_OTHER_ZIPF:
            other_cands.append((z, tok))

    missing_forced = sorted(forced_words - forced_found)
    if missing_forced:
        print(f"      Note: {len(missing_forced)} forced words absent from Numberbatch: {missing_forced}")

    common_noun_cands.sort(key=lambda pair: (-pair[0], pair[1]))
    other_cands.sort(key=lambda pair: (-pair[0], pair[1]))

    selected_set: Set[str] = set(forced_found)
    noun_budget = max(0, min(TARGET_COMMON_NOUNS, vocab_size - len(selected_set)))
    for _, tok in common_noun_cands[:noun_budget]:
        selected_set.add(tok)

    remaining = max(0, vocab_size - len(selected_set))
    for _, tok in other_cands[:remaining]:
        selected_set.add(tok)

    # Fill any leftover slots with next highest-frequency common nouns
    if len(selected_set) < vocab_size:
        for _, tok in common_noun_cands[noun_budget:]:
            selected_set.add(tok)
            if len(selected_set) >= vocab_size:
                break

    print(
        f"      Selected {len(selected_set):,} clean words "
        f"({len(forced_found)} forced, up to {noun_budget:,} prioritized common nouns; "
        f"skipped {skipped_plurals:,} redundant plurals)"
    )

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
    print(f"[3/7] Loading GloVe 6B 300d co-occurrence vectors from {glove_txt_path.name}...")
    w2i = {w: i for i, w in enumerate(words)}
    mat = np.zeros((len(words), 300), dtype=np.float32)
    mask = np.zeros(len(words), dtype=bool)
    with open(glove_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            idx = w2i.get(line[:sp])
            if idx is None:
                continue
            vec = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
            if vec.shape[0] == 300:
                mat[idx] = vec
                mask[idx] = True
    print(f"      GloVe coverage: {int(mask.sum()):,}/{len(words):,} ({mask.mean() * 100:.1f}%)")
    return mat, mask


def extract_conceptnet_edges_for_vocab(
    cn_tsv_path: Path,
    words: List[str],
) -> Dict[int, Dict[int, Tuple[float, int]]]:
    """Extract high-confidence ConceptNet 5.7 common-sense edges between words in `words`."""
    print(f"[4/7] Extracting ConceptNet 5.7 common-sense edges for {len(words):,} words...")
    w2i = {w: i for i, w in enumerate(words)}
    wt_re = re.compile(r'"weight":\s*([0-9.]+)')

    # Cache morphy singularization so plural endpoints like "books" -> "book" still connect!
    lemma_cache: Dict[str, int | None] = {}

    def map_word(tok: str) -> int | None:
        if tok in w2i:
            return w2i[tok]
        if tok in lemma_cache:
            return lemma_cache[tok]
        res = None
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            lem = pwn.morphy(tok, pwn.NOUN)
            if lem and lem in w2i:
                res = w2i[lem]
        lemma_cache[tok] = res
        return res

    # adj[idxA][idxB] = (best_weight, rel_code)
    adj: Dict[int, Dict[int, Tuple[float, int]]] = defaultdict(dict)
    raw_hits = 0

    with open(cn_tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split("\t", 3)
            if len(parts) < 4:
                continue
            rel_name = parts[0][3:]
            spec = CN_REL_MAP.get(rel_name)
            if spec is None:
                continue
            rel_code, min_wt = spec

            s_segs = parts[1].split("/")
            e_segs = parts[2].split("/")
            if len(s_segs) < 4 or len(e_segs) < 4:
                continue

            i1 = map_word(s_segs[3])
            if i1 is None:
                continue
            i2 = map_word(e_segs[3])
            if i2 is None or i1 == i2:
                continue

            m = wt_re.search(parts[3])
            wt = float(m.group(1)) if m else 1.0
            if wt < min_wt:
                continue

            # Prefer specific semantic relations (AtLocation/UsedFor/PartOf/Causes/Synonym) over generic RelatedTo
            priority_wt = wt + (1.5 if rel_code != REL_ASSOCIATION else 0.0)
            prev1 = adj[i1].get(i2)
            if prev1 is None or priority_wt > prev1[0]:
                adj[i1][i2] = (priority_wt, rel_code)
            prev2 = adj[i2].get(i1)
            if prev2 is None or priority_wt > prev2[0]:
                adj[i2][i1] = (priority_wt, rel_code)
            raw_hits += 1

    # Add curated classroom scene relations (high priority, ensures zero blind spots on key classroom pairs)
    curated_added = 0
    for w1, w2, rel_code in CURATED_SCENE_RELATIONS:
        i1 = w2i.get(w1)
        i2 = w2i.get(w2)
        if i1 is not None and i2 is not None and i1 != i2:
            adj[i1][i2] = (9.9, rel_code)
            adj[i2][i1] = (9.9, rel_code)
            curated_added += 1

    print(
        f"      Extracted {raw_hits:,} ConceptNet edges across {len(adj):,} words "
        f"(+ {curated_added} curated classroom scene bridges)"
    )
    return adj


def build_rich_definition_text(
    word: str,
    idx: int,
    words: List[str],
    oewn_en,
    cn_adj: Dict[int, Dict[int, Tuple[float, int]]],
) -> str:
    """Build crisp OEWN-2024 + ConceptNet common-sense text for MiniLM-L6 encoding."""
    def_str = ""
    # Prefer OEWN 2024 (modern definitions including smartphone, podcast, emoji, malware, ukulele...)
    o_syns = oewn_en.synsets(word, pos="n") or oewn_en.synsets(word)
    if o_syns:
        d = o_syns[0].definition()
        if d:
            def_str = d[:140].strip()

    if not def_str:
        p_syns = pwn.synsets(word, pos=pwn.NOUN) or pwn.synsets(word)
        if p_syns:
            d = p_syns[0].definition()
            if d:
                def_str = d[:140].strip()

    # Append top 4 verified ConceptNet common-sense concepts (AtLocation, UsedFor, PartOf, Causes, etc.)
    rel_words: List[str] = []
    neighs = cn_adj.get(idx)
    if neighs:
        top_n = sorted(neighs.items(), key=lambda kv: -kv[1][0])[:4]
        rel_words = [words[nidx] for nidx, _ in top_n]

    rel_part = f" ({', '.join(rel_words)})" if rel_words else ""
    if def_str:
        return f"{word}: {def_str}{rel_part}"
    if rel_part:
        return f"{word}{rel_part}"
    return word


def _embed_length_sorted(
    model: TextEmbedding,
    texts: List[str],
    batch_size: int = 64,
) -> np.ndarray:
    """Sort texts by character length before ONNX batching to eliminate padding waste (3-5x speedup)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    sorted_vecs = np.vstack(list(model.embed(sorted_texts, batch_size=batch_size))).astype(np.float32)
    out = np.empty_like(sorted_vecs)
    for pos, orig_idx in enumerate(order):
        out[orig_idx] = sorted_vecs[pos]
    return out


def encode_neural_spaces(
    words: List[str],
    oewn_en,
    cn_adj: Dict[int, Dict[int, Tuple[float, int]]],
    threads: int = 2,
    cache_dir: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode OEWN-2024 + ConceptNet enriched definitions (MiniLM-L6) & bare words (Arctic-XS)."""
    print(f"[5/7] Encoding {len(words):,} words with MiniLM-L6 (OEWN-2024 + ConceptNet defs) + Arctic-XS...")
    t0 = time.time()
    def_texts = [build_rich_definition_text(w, i, words, oewn_en, cn_adj) for i, w in enumerate(words)]

    mini_cache: Path | None = None
    arc_cache: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        def_hash = hashlib.sha256("\n".join(def_texts).encode("utf-8")).hexdigest()[:16]
        w_hash = hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest()[:16]
        mini_cache = cache_dir / f"mini_l6_{len(words)}_{def_hash}.npy"
        arc_cache = cache_dir / f"arctic_xs_{len(words)}_{w_hash}.npy"

    if mini_cache is not None and mini_cache.exists():
        mini_vecs = np.load(mini_cache)
        print(f"      Loaded cached MiniLM-L6 vectors from {mini_cache.name} (shape={mini_vecs.shape})")
    else:
        mini_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=threads)
        mini_vecs = _embed_length_sorted(mini_model, def_texts, batch_size=64)
        del mini_model
        gc.collect()
        if mini_cache is not None:
            np.save(mini_cache, mini_vecs)
        print(f"      MiniLM-L6 enriched definitions encoded in {time.time() - t0:.1f}s (shape={mini_vecs.shape})")

    t1 = time.time()
    if arc_cache is not None and arc_cache.exists():
        arc_vecs = np.load(arc_cache)
        print(f"      Loaded cached Arctic-XS vectors from {arc_cache.name} (shape={arc_vecs.shape})")
    else:
        arc_model = TextEmbedding(model_name="snowflake/snowflake-arctic-embed-xs", threads=threads)
        arc_vecs = _embed_length_sorted(arc_model, words, batch_size=128)
        del arc_model
        gc.collect()
        if arc_cache is not None:
            np.save(arc_cache, arc_vecs)
        print(f"      Arctic-XS contextual concepts encoded in {time.time() - t1:.1f}s (shape={arc_vecs.shape})")

    return mini_vecs, arc_vecs


def unit_norm(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms > 1e-8, norms, 1.0)


def abtt_postprocess(M: np.ndarray, remove_top: int = 2) -> np.ndarray:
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
    ua = unit_norm(mat_a)
    ub = unit_norm(mat_b)
    wa = np.sqrt(weight_a)
    wb = np.sqrt(weight_b)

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


def build_pos_and_knowledge_graph(
    words: List[str],
    pack_words: Set[str],
    oewn_nouns: Set[str],
    oewn_proper_only: Set[str],
    cn_nouns: Set[str],
    cn_non_nouns: Set[str],
    cn_adj: Dict[int, Dict[int, Tuple[float, int]]],
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build 3-authority POS bitmask + WordNet taxonomy + typed ConceptNet 5.7 relation graph."""
    print("[6/7] Building 3-authority POS tags (OEWN-2024 + PWN-3.0 + ConceptNet) & Typed Knowledge Graph...")

    n = len(words)
    w2i = {w: i for i, w in enumerate(words)}
    pos_flags = np.zeros(n, dtype=np.uint8)
    lex_list = sorted(LEXNAME_KO.keys())
    lex_to_id = {name: i + 1 for i, name in enumerate(lex_list)}

    word_domains: List[int] = [0] * n
    raw_chains: Dict[int, List[str]] = {}
    concept_counter: Counter[str] = Counter()
    wn_direct_links: Dict[int, Set[int]] = defaultdict(set)

    guaranteed_nouns = pack_words | MODERN_COMMON_NOUNS
    noun_count = 0
    primary_noun_count = 0
    proper_noun_count = 0

    for idx, w in enumerate(words):
        n_syns = pwn.synsets(w, pos=pwn.NOUN)
        v_syns = pwn.synsets(w, pos=pwn.VERB)
        a_syns = pwn.synsets(w, pos=pwn.ADJ)
        r_syns = pwn.synsets(w, pos=pwn.ADV)

        exact_n = [s for s in n_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_v = [s for s in v_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_a = [s for s in a_syns if any(lem.name().lower() == w for lem in s.lemmas())]
        exact_r = [s for s in r_syns if any(lem.name().lower() == w for lem in s.lemmas())]

        use_n = exact_n if exact_n else n_syns
        use_v = exact_v if exact_v else v_syns
        use_a = exact_a if exact_a else a_syns
        use_r = exact_r if exact_r else r_syns

        in_oewn_n = w in oewn_nouns
        in_cn_n = w in cn_nouns
        in_cn_other = w in cn_non_nouns

        is_participle_only = (
            not exact_n
            and not in_oewn_n
            and (w not in guaranteed_nouns)
            and (w.endswith("ed") or w.endswith("ing") or w.endswith("ly"))
        )
        is_pwn_proper = _is_proper_only_pwn(w, exact_n)
        is_oewn_proper = (w in oewn_proper_only) and (not exact_n or is_pwn_proper)
        is_proper_only = (w not in guaranteed_nouns) and (
            is_pwn_proper or is_oewn_proper or (w in MODERN_BRAND_PROPER_NOUNS)
        )

        flags = 0
        if (use_n or in_oewn_n or in_cn_n or w in guaranteed_nouns) and not is_participle_only:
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

        if w in guaranteed_nouns:
            flags |= POS_NOUN | POS_PRIMARY_NOUN
            flags &= ~POS_PROPER_NOUN
            primary_noun_count += 1
        elif (flags & POS_NOUN) and not is_proper_only:
            n_freq = sum(_lemma_freq(s, w) for s in exact_n[:3])
            other_freq = (
                sum(_lemma_freq(s, w) for s in exact_v[:3])
                + sum(_lemma_freq(s, w) for s in exact_a[:3])
                + sum(_lemma_freq(s, w) for s in exact_r[:3])
            )
            only_noun = not (flags & (POS_VERB | POS_ADJ | POS_ADV))
            modern_noun = (in_oewn_n or (in_cn_n and not in_cn_other)) and not (flags & (POS_VERB | POS_ADJ | POS_ADV))
            strong_noun = (
                only_noun
                or modern_noun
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

        # WordNet domain, hypernym chain, and direct syn/meronym/antonym links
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

                rel_syns = [syn]
                rel_syns.extend(syn.part_meronyms()[:4])
                rel_syns.extend(syn.part_holonyms()[:4])
                rel_syns.extend(syn.member_meronyms()[:2])
                rel_syns.extend(syn.member_holonyms()[:2])
                rel_syns.extend(syn.substance_meronyms()[:2])
                rel_syns.extend(syn.substance_holonyms()[:2])
                for rs in rel_syns:
                    for lem in rs.lemmas():
                        ridx = w2i.get(lem.name().lower())
                        if ridx is not None and ridx != idx:
                            wn_direct_links[idx].add(ridx)
                            wn_direct_links[ridx].add(idx)

                for lem in syn.lemmas():
                    for ant in lem.antonyms():
                        aidx = w2i.get(ant.name().lower())
                        if aidx is not None and aidx != idx:
                            wn_direct_links[idx].add(aidx)
                            wn_direct_links[aidx].add(idx)

                if len(chain) >= 5:
                    break

            if chain:
                raw_chains[idx] = chain

    shared_concepts = [c for c, cnt in concept_counter.most_common(2600) if cnt >= 2]
    concept_to_id = {c: i for i, c in enumerate(shared_concepts)}

    compact_chains: Dict[str, List[int]] = {}
    for idx, chain in raw_chains.items():
        ids = [concept_to_id[c] for c in chain if c in concept_to_id][:4]
        if ids:
            compact_chains[str(idx)] = ids

    compact_wn_links: Dict[str, List[int]] = {}
    wn_edge_total = 0
    for idx, neighs in wn_direct_links.items():
        if neighs:
            s_n = sorted(neighs)[:10]
            compact_wn_links[str(idx)] = s_n
            wn_edge_total += len(s_n)

    # Compact typed ConceptNet 5.7 common-sense links: flat pairs [neighborIdx, relCode, ...]
    # Keep top 8 strongest common-noun / noun edges per word so JSON stays super lean & fast!
    compact_cn_links: Dict[str, List[int]] = {}
    cn_edge_total = 0
    for idx, neigh_map in cn_adj.items():
        if not (pos_flags[idx] & POS_NOUN):
            continue
        filtered = [
            (wt, nidx, rcode)
            for nidx, (wt, rcode) in neigh_map.items()
            if (pos_flags[nidx] & POS_NOUN) and not (pos_flags[nidx] & POS_PROPER_NOUN)
        ]
        if not filtered:
            continue
        filtered.sort(key=lambda t: (-t[0], t[1]))
        flat: List[int] = []
        for _, nidx, rcode in filtered[:10]:
            flat.append(nidx)
            flat.append(rcode)
        compact_cn_links[str(idx)] = flat
        cn_edge_total += len(flat) // 2

    print(
        f"      Tagged: {noun_count:,} nouns ({primary_noun_count:,} common primary nouns, "
        f"{proper_noun_count:,} proper nouns filtered)"
    )
    print(
        f"      Graph : {len(shared_concepts):,} hypernyms | {wn_edge_total:,} WordNet links | "
        f"{cn_edge_total:,} typed ConceptNet 5.7 common-sense links"
    )

    wordnet_payload: Dict[str, object] = {
        "version": "3.5.0",
        "lexnames": [""] + lex_list,
        "lexnamesKo": [""] + [LEXNAME_KO[k] for k in lex_list],
        "domains": word_domains,
        "concepts": shared_concepts,
        "chains": compact_chains,
        "links": compact_wn_links,
        "cn": compact_cn_links,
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
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sem_path = data_dir / "vec_semantic.bin"
    ctx_path = data_dir / "vec_context.bin"
    pos_path = data_dir / "pos.bin"
    vocab_path = data_dir / "vocab.json"
    wordnet_path = data_dir / "wordnet.json"

    print(f"[7/7] Writing v3.5 outputs into {data_dir}...")
    sem_q.tofile(sem_path)
    ctx_q.tofile(ctx_path)
    pos_flags.tofile(pos_path)

    meta = {
        "version": "3.5.0",
        "source": (
            "3-Axis + Common-Sense Graph: Numberbatch 19.08 + MiniLM-L6 (OEWN-2024 + ConceptNet 5.7 Defs) "
            "+ Arctic-XS & GloVe 6B Co-occurrence + Princeton WordNet 3.0 & ConceptNet 5.7 Typed Graph"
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
    parser = argparse.ArgumentParser(description="Build v3.5 Expanded 3-Axis + ConceptNet Common-Sense Engine.")
    parser.add_argument("--numberbatch", type=Path, required=True)
    parser.add_argument("--glove", type=Path, required=True)
    parser.add_argument("--conceptnet-en", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--semantic-dims", type=int, default=SEMANTIC_DIMS)
    parser.add_argument("--context-dims", type=int, default=CONTEXT_DIMS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    packs_path = repo_root / "data" / "packs.json"

    for label, p in [
        ("Numberbatch", args.numberbatch),
        ("GloVe", args.glove),
        ("ConceptNet EN", args.conceptnet_en),
    ]:
        if not p.exists():
            print(f"Error: {label} file not found: {p}", file=sys.stderr)
            return 1

    oewn_en = oewn_lib.Wordnet("oewn:2024")
    oewn_nouns: Set[str] = set()
    oewn_lower_nouns: Set[str] = set()
    for w_obj in oewn_en.words(pos="n"):
        raw_lem = w_obj.lemma()
        low_lem = raw_lem.lower()
        if VALID_WORD_RE.match(low_lem):
            oewn_nouns.add(low_lem)
            if raw_lem == low_lem:
                oewn_lower_nouns.add(low_lem)
    oewn_proper_only: Set[str] = oewn_nouns - oewn_lower_nouns
    print(
        f"Loaded Open English WordNet 2024 ({len(oewn_nouns):,} single-word nouns, "
        f"{len(oewn_proper_only):,} capitalized proper-only)"
    )

    pack_words = load_pack_words(packs_path)
    forced_words = pack_words | MUST_INCLUDE_WORDS

    cn_nouns, cn_non_nouns = scan_conceptnet_pos_and_raw_edges(args.conceptnet_en)
    words, nb_300 = select_noun_first_vocab_and_load_nb(
        args.numberbatch, forced_words, oewn_nouns, cn_nouns, args.vocab_size
    )
    glove_300, glove_mask = load_glove_300d(args.glove, words)
    cn_adj = extract_conceptnet_edges_for_vocab(args.conceptnet_en, words)
    mini_def_384, arc_ctx_384 = encode_neural_spaces(
        words, oewn_en, cn_adj, threads=args.threads, cache_dir=args.cache_dir
    )

    nb_unit = unit_norm(nb_300)
    mini_abtt = abtt_postprocess(mini_def_384, remove_top=2)
    arc_abtt = abtt_postprocess(arc_ctx_384, remove_top=2)
    glove_abtt = abtt_postprocess(glove_300, remove_top=3)

    sem_q, sem_var, sem_r = fuse_pca_quantize(
        nb_unit, mini_abtt, 0.72, 0.28, args.semantic_dims, "Axis 1: Semantic Meaning"
    )
    ctx_q, ctx_var, ctx_r = fuse_pca_quantize(
        arc_abtt, glove_abtt, 0.55, 0.45, args.context_dims, "Axis 2: Contextual Co-occurrence", mask_b=glove_mask
    )

    pos_flags, wordnet_payload = build_pos_and_knowledge_graph(
        words, pack_words, oewn_nouns, oewn_proper_only, cn_nouns, cn_non_nouns, cn_adj
    )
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
