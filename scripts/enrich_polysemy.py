#!/usr/bin/env python3
"""Enrich wordnet.json with verified multi-sense polysemy links so secondary senses score naturally."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

# (polysemy_word, related_word, cn_relation_code, add_direct_link)
# cn_relation_code:
#   0: 유의·상위 개념, 1: 부분·구성 관계, 2: 용도·기능 관계, 3: 장소·장면 공생, 4: 원인·결과 관계
POLYSEMY_SENSE_LINKS: List[Tuple[str, str, int, bool]] = [
    # jam (잼 / 교통 체증 / 즉흥 연주)
    ("jam", "traffic", 0, True),
    ("jam", "congestion", 0, True),
    ("jam", "highway", 3, True),
    ("jam", "commute", 3, False),
    ("jam", "car", 3, False),
    ("jam", "road", 3, False),
    ("jam", "delay", 4, False),
    ("jam", "guitar", 3, False),
    ("jam", "band", 3, False),
    ("jam", "concert", 3, False),

    # scale (저울 / 규모 / 물고기 비늘 / 음계)
    ("scale", "music", 3, True),
    ("scale", "note", 1, True),
    ("scale", "melody", 1, True),
    ("scale", "chord", 0, True),
    ("scale", "piano", 3, True),
    ("scale", "octave", 0, True),
    ("scale", "pitch", 0, True),
    ("scale", "harmony", 3, False),
    ("scale", "fish", 1, True),
    ("scale", "reptile", 1, True),
    ("scale", "lizard", 1, False),
    ("scale", "snake", 1, False),

    # draft (초안 / 외풍 / 징병·드래프트)
    ("draft", "wind", 0, True),
    ("draft", "breeze", 0, True),
    ("draft", "air", 1, True),
    ("draft", "window", 3, True),
    ("draft", "chill", 4, True),
    ("draft", "ventilation", 2, False),
    ("draft", "cold", 4, False),
    ("draft", "outline", 0, True),
    ("draft", "sketch", 0, True),
    ("draft", "essay", 3, False),

    # wave (파도 / 손짓 / 전파)
    ("wave", "gesture", 0, True),
    ("wave", "greeting", 2, True),
    ("wave", "hand", 1, True),
    ("wave", "farewell", 3, True),
    ("wave", "goodbye", 3, True),
    ("wave", "salute", 0, True),
    ("wave", "signal", 0, True),
    ("wave", "radio", 3, True),

    # bond (유대감 / 채권 / 화학 결합)
    ("bond", "molecule", 1, True),
    ("bond", "atom", 1, True),
    ("bond", "chemistry", 3, True),
    ("bond", "electron", 1, True),
    ("bond", "compound", 1, True),
    ("bond", "element", 1, False),
    ("bond", "friendship", 0, True),
    ("bond", "trust", 3, False),

    # match (성냥 / 경기 / 어울리는 짝)
    ("match", "fire", 4, True),
    ("match", "flame", 4, True),
    ("match", "lighter", 0, True),
    ("match", "candle", 3, True),
    ("match", "spark", 4, True),
    ("match", "smoke", 4, False),
    ("match", "pair", 0, True),
    ("match", "couple", 0, True),

    # spring (봄 / 용수철 / 샘)
    ("spring", "coil", 0, True),
    ("spring", "wire", 1, True),
    ("spring", "bounce", 2, True),
    ("spring", "mattress", 3, True),
    ("spring", "elastic", 2, False),
    ("spring", "fountain", 0, True),
    ("spring", "well", 0, True),
    ("spring", "stream", 0, True),
    ("spring", "water", 1, True),

    # seal (물개 / 도장(봉인))
    ("seal", "stamp", 0, True),
    ("seal", "wax", 1, True),
    ("seal", "envelope", 3, True),
    ("seal", "letter", 3, True),
    ("seal", "signature", 0, True),
    ("seal", "document", 3, False),
    ("seal", "whale", 0, True),
    ("seal", "penguin", 3, False),
    ("seal", "walrus", 0, True),

    # charge (요금 / 전하 / 돌격 / 혐의)
    ("charge", "court", 3, True),
    ("charge", "trial", 3, True),
    ("charge", "crime", 4, True),
    ("charge", "lawsuit", 0, True),
    ("charge", "battery", 3, True),
    ("charge", "electricity", 1, True),
    ("charge", "voltage", 0, True),
    ("charge", "attack", 0, True),

    # iron (철 / 다리미)
    ("iron", "clothes", 2, True),
    ("iron", "shirt", 2, True),
    ("iron", "laundry", 3, True),
    ("iron", "wrinkle", 2, True),
    ("iron", "steam", 1, True),
    ("iron", "fabric", 3, False),

    # table (탁자 / 표(도표))
    ("table", "chart", 0, True),
    ("table", "graph", 0, True),
    ("table", "data", 3, True),
    ("table", "column", 1, True),
    ("table", "row", 1, True),
    ("table", "spreadsheet", 0, True),
    ("table", "diagram", 0, False),

    # trunk (나무 줄기 / 코끼리 코 / 트렁크)
    ("trunk", "elephant", 1, True),
    ("trunk", "nose", 0, True),
    ("trunk", "ivory", 3, False),
    ("trunk", "tusk", 3, False),
    ("trunk", "branch", 1, True),
    ("trunk", "bark", 1, True),

    # mint (민트(박하) / 조폐국)
    ("mint", "herb", 0, True),
    ("mint", "tea", 3, True),
    ("mint", "leaf", 1, True),
    ("mint", "gum", 3, True),
    ("mint", "toothpaste", 3, False),
    ("mint", "candy", 3, False),

    # pupil (학생 / 눈동자(동공))
    ("pupil", "eye", 1, True),
    ("pupil", "iris", 1, True),
    ("pupil", "retina", 1, True),
    ("pupil", "vision", 2, True),
    ("pupil", "light", 3, False),

    # bat (박쥐 / 야구 방망이)
    ("bat", "cave", 3, True),
    ("bat", "vampire", 3, True),
    ("bat", "wing", 1, True),
    ("bat", "night", 3, True),
    ("bat", "echo", 2, False),

    # bank (은행 / 강둑)
    ("bank", "river", 3, True),
    ("bank", "shore", 0, True),
    ("bank", "stream", 3, True),
    ("bank", "coast", 0, False),

    # crane (두루미(학) / 기중기)
    ("crane", "bird", 0, True),
    ("crane", "wing", 1, True),
    ("crane", "feather", 1, True),
    ("crane", "construction", 3, True),
    ("crane", "building", 3, True),

    # court (법정 / 테니스 코트 / 궁정)
    ("court", "tennis", 3, True),
    ("court", "basketball", 3, True),
    ("court", "net", 1, True),
    ("court", "palace", 3, True),
    ("court", "king", 3, True),
    ("court", "queen", 3, False),

    # ring (반지 / 권투 링 / 종소리)
    ("ring", "boxing", 3, True),
    ("ring", "arena", 0, True),
    ("ring", "wrestling", 3, True),
    ("ring", "bell", 4, True),
    ("ring", "alarm", 4, False),

    # vessel (선박 / 혈관 / 그릇)
    ("vessel", "blood", 3, True),
    ("vessel", "artery", 0, True),
    ("vessel", "vein", 0, True),
    ("vessel", "heart", 3, True),
    ("vessel", "bowl", 0, True),
    ("vessel", "container", 0, True),
    ("vessel", "jar", 0, True),

    # palm (손바닥 / 야자수)
    ("palm", "coconut", 1, True),
    ("palm", "tree", 0, True),
    ("palm", "tropical", 3, False),

    # organ (신체 장기 / 파이프 오르간)
    ("organ", "music", 3, True),
    ("organ", "church", 3, True),
    ("organ", "piano", 0, True),
    ("organ", "keyboard", 1, True),

    # board (널빤지 / 칠판 / 이사회)
    ("board", "chalk", 3, True),
    ("board", "classroom", 3, True),
    ("board", "wood", 1, True),

    # frame (액자 / 뼈대 / 장면)
    ("frame", "skeleton", 0, True),
    ("frame", "structure", 0, True),
    ("frame", "film", 3, True),
    ("frame", "movie", 3, False),

    # mercury (수은 / 수성)
    ("mercury", "thermometer", 3, True),
    ("mercury", "liquid", 1, True),

    # change (변화 / 잔돈)
    ("change", "coin", 0, True),
    ("change", "cash", 0, True),
    ("change", "money", 0, True),
    ("change", "wallet", 3, True),
    ("change", "pocket", 3, False),

    # date (날짜 / 데이트)
    ("date", "romance", 0, True),
    ("date", "couple", 3, True),
    ("date", "dinner", 3, True),
    ("date", "lover", 3, True),
    ("date", "movie", 3, False),

    # sign (표지판 / 징후 / 서명)
    ("sign", "traffic", 3, True),
    ("sign", "road", 3, True),
    ("sign", "street", 3, True),
    ("sign", "crosswalk", 3, True),
    ("sign", "board", 0, True),

    # story (이야기 / 층)
    ("story", "floor", 0, True),
    ("story", "building", 1, True),
    ("story", "elevator", 3, True),
    ("story", "staircase", 3, True),
    ("story", "tower", 1, True),
    ("story", "apartment", 1, False),
]


def add_cn_link(cn_dict: Dict[str, List[int]], a: int, b: int, code: int) -> bool:
    key = str(a)
    arr = cn_dict.setdefault(key, [])
    for k in range(0, len(arr), 2):
        if arr[k] == b:
            if arr[k + 1] > code:
                arr[k + 1] = code
                return True
            return False
    arr.extend([b, code])
    return True


def add_direct(links_dict: Dict[str, List[int]], a: int, b: int) -> bool:
    key = str(a)
    arr = links_dict.setdefault(key, [])
    if b in arr:
        return False
    arr.append(b)
    return True


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    vocab_data = json.loads((repo / "data" / "vocab.json").read_text(encoding="utf-8"))
    word_to_idx = {w: i for i, w in enumerate(vocab_data["words"])}

    wn_path = repo / "data" / "wordnet.json"
    wn = json.loads(wn_path.read_text(encoding="utf-8"))
    cn = wn.setdefault("cn", {})
    links = wn.setdefault("links", {})

    cn_added = 0
    dir_added = 0
    missing = []

    for w1, w2, code, want_dir in POLYSEMY_SENSE_LINKS:
        i1 = word_to_idx.get(w1)
        i2 = word_to_idx.get(w2)
        if i1 is None or i2 is None:
            missing.append((w1, w2))
            continue
        if add_cn_link(cn, i1, i2, code):
            cn_added += 1
        if add_cn_link(cn, i2, i1, code):
            cn_added += 1
        if want_dir:
            if add_direct(links, i1, i2):
                dir_added += 1
            if add_direct(links, i2, i1):
                dir_added += 1

    wn_path.write_text(json.dumps(wn, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Enriched wordnet.json: +{cn_added} CN links, +{dir_added} direct links. Missing: {missing}")


if __name__ == "__main__":
    main()
