# HIDDEN WORD v3.0 — Devil's Plan Rules · High School English 3-Axis Semantic Deduction Game

넷플릭스 《데블스 플랜: 데드 어게인》 5일차 메인매치 **〈히든 워드(Hidden Word)〉** 규칙과 3축 유사도 개념을 고등학교 영어 수업에 그대로 구현한 **100% 정적·무료·API 키 불필요·오프라인 PWA** 웹게임입니다.

- **라이브 접속 (GitHub Pages)**: https://babybazz.github.io/english-hidden-word/
- **비용 / API 키**: **0원 / 불필요** (브라우저 로컬 3축 멀티모델 엔진 + Princeton WordNet 3.0)
- **지원 환경**: 교실 TV·빔프로젝터 PC (16:9), 노트북, 태블릿, 스마트폰 (PWA 오프라인 캐시)

---

## v3.0 핵심 업그레이드 — "진짜 납득되는 3축 유사도 & 방송 원작 룰 100% 구현"

### 1. 진짜 3축 독립 멀티모델 유사도 엔진 (Zero API · 100% 브라우저 로컬)
방송에서 정의한 유사도의 3가지 요소를 **서로 다른 4개 오픈소스 NLP 모델 + 지식 그래프**의 오프라인 융합으로 구축하고, 브라우저에서 각 축을 독립 계산합니다.
- **축 ① 의미적 거리 (`data/vec_semantic.bin`, 128d Int8, 2.44 MB)**:
  - `ConceptNet Numberbatch 19.08 (300d)` + `all-MiniLM-L6-v2` WordNet 사전 정의 임베딩 `(384d)` 융합.
- **축 ② 문맥적 공생 (`data/vec_context.bin`, 96d Int8, 1.83 MB)**:
  - `GloVe 6B (위키피디아·뉴스 60억 토큰 공출현, 300d ABTT-3)` + `Snowflake Arctic-XS (384d ABTT-2)` 융합.
- **축 ③ 관계적 구조 (`data/wordnet.json`, 485 KB)**:
  - `Princeton WordNet 3.0` 26개 의미 영역, 2,400개 상위 계층 개념, **19,740개 직접 유의어·부분/전체(Meronym/Holonym)·반의어 링크**를 실제 유사도 계산 및 3축 해설에 반영.
- **어휘 위생 & 방송 룰 "고유명사가 아닌 명사" 완성 (`data/pos.bin`)**:
  - **10,521개 중복 복수형 제거**: `nurses → nurse`, `freedoms → freedom`, `volcanoes → volcano`, `children → child` 등 모든 복수 입력이 단수 표제어와 100% 동일한 점수로 채점.
  - **1,945개 고유명사 필터링 (`POS_PROPER_NOUN`)**: `vulcan`, `iceland`, `chile` 같은 고유명사를 일반 명사 힌트·TOP 10·1위 자동 공개에서 자동 제외.
  - **240개 기본 커리큘럼 명사 100% 도달성 검증**: 전수 최소 5개 이상의 정당한 일반 명사 힌트로 `≥ 95.0%` 도달.

### 2. 데블스 플랜 방송 원작 규칙 100% 구현
- **원클릭 규칙 프리셋**: `50분 영어수업 프리셋(4모둠·6힌트·2분30초)` ↔ **`데블스 플랜 방송 원작 프리셋(6모둠·10힌트·15분/5분·생활동/감옥동/탈락)`** 즉시 전환.
- **한 워드당 피스 1개 제한 엄격 적용**: 1·2·3차 전체를 통틀어 한 히든 워드에는 모둠당 피스를 최대 1개까지만 사용 가능.
- **출제 순서 무작위 추첨 & QR 비밀 봉투**: 오프라인 순수 JS QR 코드 스캔 + 가려진 번호(1~5) 선택으로 고개 숙임 없이 비밀 출제.
- **교실 안전장치**: 직전 힌트 취소(`↩ 마지막 힌트 취소`), 새로고침 시 자동 복구(`이전 수업 이어하기`), 2D 의미 레이더 맵, 원어민 발음 TTS, A4 복습지 인쇄.

---

## 로컬 개발 및 재현/검증 방법

```bash
# 1. v3.0 3축 임베딩 + WordNet 그래프 재빌드
python3 scripts/build_embeddings.py \
  --numberbatch /path/to/numberbatch-en-19.08.txt.gz \
  --glove /path/to/glove.6B.300d.txt

# 2. 30쌍 정량 벤치마크 & 240개 전수 >=95% 도달 검증
python3 scripts/benchmark_similarity.py

# 3. JavaScript 엔진·3축 분석·고유명사 차단·1워드 1피스·스냅샷 복구·QR·AI 단위 테스트
node --test tests/engine.test.mjs

# 4. 로컬 정적 웹 서버 실행
python3 -m http.server 8000
```

## 저작권 및 출처 안내
- 본 프로젝트는 교육 목적의 비공식 오픈소스 웹앱이며, 넷플릭스 및 《데블스 플랜》 제작사와 무관합니다.
- 영어 임베딩은 [ConceptNet Numberbatch 19.08](https://github.com/commonsense/conceptnet-numberbatch) (CC-BY-SA 4.0), [Stanford GloVe 6B](https://nlp.stanford.edu/projects/glove/) (PDDL), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0), [Snowflake Arctic-Embed-XS](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) (Apache 2.0), [Princeton WordNet 3.0](https://wordnet.princeton.edu/)을 기반으로 오프라인 전처리되었습니다.
