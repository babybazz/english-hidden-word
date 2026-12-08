# HIDDEN WORD v3.5 — Devil's Plan Rules · High School English 3-Axis & ConceptNet 5.7 Deduction Game

넷플릭스 《데블스 플랜: 데드 어게인》 5일차 메인매치 **〈히든 워드(Hidden Word)〉** 규칙과 3축 유사도 개념을 고등학교 영어 수업에 그대로 구현한 **100% 정적·무료·API 키 불필요·오프라인 PWA** 웹게임입니다.

- **라이브 접속 (GitHub Pages)**: https://babybazz.github.io/english-hidden-word/
- **비용 / API 키**: **0원 / 불필요** (브라우저 로컬 3축 멀티모델 엔진 + OEWN 2024 + Princeton WordNet 3.0 + ConceptNet 5.7 지식 그래프)
- **지원 환경**: 교실 TV·빔프로젝터 PC (16:9), 노트북, 태블릿, 스마트폰 (PWA 오프라인 캐시)

---

## v3.5 핵심 업그레이드 — "28,000 어휘 확장 · 현대 명사 완벽 보강 · ConceptNet 5.7 상식 관계 그래프 융합"

### 1. 어휘 대폭 확장 & 3중 권위 현대 명사 품사 판별 (`28,000` 단수 표제어 · `16,612` 일반 명사)
- **일반 명사 우선 28,000 단수 표제어 구축**: 기존 v3.0 대비 플레이 가능한 일반 명사를 **2배 이상(`8,242 → 16,612개`)** 대폭 확충하고, **11,931개 중복 복수형**을 단수 표제어로 정규화했습니다.
- **2006년 이전 사전 한계 완전 해소 (3중 품사 권위 통합)**:
  - `Open English WordNet 2024 (56,417 명사)` + `Princeton WordNet 3.0` + `ConceptNet 5.7 Wiktionary (/c/en/*/n)` 통합으로 `smartphone`, `barista`, `hoodie`, `ramen`, `kimchi`, `podcast`, `emoji`, `whiteboard`, `photosynthesis`, `origami`, `ukulele`, `capybara`, `flashcard`, `lunchbox` 등 현대·고교 필수 명사가 명사 전용 모드에서 **100% 통과**합니다(139종 검증 차단 `0건`).
- **최신 브랜드·고유명사 정밀 필터링 (`2,099개` 차단)**: OEWN 2024 대소문자 분석 + 브랜드 필터로 `iceland`, `iphone`, `starbucks` 같은 고유명사·상표가 일반 명사 힌트나 TOP 10·1위 자동 공개에 섞이지 않도록 차단합니다.
- **기본 커리큘럼 단어팩 8종 300개 일반 명사 확장**: 신규 **〈현대·디지털·트렌드 명사〉(30단어)** 팩 및 기존 7개 팩 보강으로 총 **300개 고유 일반 명사** 전수 `≥ 95.0%` 도달성 100% 검증 완료.

### 2. 진짜 3축 멀티모델 + ConceptNet 5.7 상식 관계 그래프 (`7.08 MB` 오프라인 로컬)
- **축 ① 의미적 거리 (`data/vec_semantic.bin`, 128d Int8, 3.42 MB)**:
  - `ConceptNet Numberbatch 19.08 (300d)` + `all-MiniLM-L6-v2` (OEWN 2024 사전 정의 + ConceptNet 5.7 상식 개념 융합 `384d`).
- **축 ② 문맥적 공생 (`data/vec_context.bin`, 96d Int8, 2.56 MB)**:
  - `GloVe 6B (위키피디아·뉴스 60억 토큰 공출현, 300d ABTT-3)` + `Snowflake Arctic-XS (384d ABTT-2)` 융합.
- **축 ③ 관계적 구조 (`data/wordnet.json`, 821 KB)**:
  - `Princeton WordNet 3.0` 26개 의미 영역 · 2,600개 상위 계층 개념 · **29,008개 직접 링크** + **`ConceptNet 5.7` 12,937개 유형별 상식 관계 링크** (`유의·상위 개념`, `부분·구성 관계`, `용도·기능 관계`, `장소·장면 공생`, `원인·결과 관계`, `핵심 인간 연상`).
  - 단순 벡터 공간에서 놓치던 인간 상식 장면 쌍(`library–silence 50.9%`, `smartphone–call 54.3%`, `pizza–delivery 47.1%`, `coffee–morning 60.0%`, `photosynthesis–sunlight 96.9%`, `kimchi–cabbage 96.3%`)을 관계 유형 한글 해설과 함께 자연스럽게 복원했습니다.

### 3. 정량 벤치마크 진화 (4,352쌍 인간 평가 데이터셋 + 300단어 전수 검증)

| 지표 | v2.0 | v3.0 | **v3.5 (현재)** |
| --- | :---: | :---: | :---: |
| 단수 표제어 / 일반 명사 수 | 25,000 / ~8,200 | 20,000 / 8,242 | **28,000 / 16,612 (+102%)** |
| 기본 내장 커리큘럼 명사 | 4팩 120단어 | 7팩 240단어 | **8팩 300단어 (전수 ≥95% 100%)** |
| 현대·고교 명사 139종 차단 건수 | 다수 | 18건 차단 / 41건 미수록 | **0건 차단 / 138종 수록** |
| **WS-353** (인간 유사도 $\rho$) | 0.8057 | 0.8280 | **0.8381 (커버리지 98.0%)** |
| **MEN-3000** (인간 연상 $\rho$) | 0.8403 | 0.8575 | **0.8689 (커버리지 98.9%)** |
| **SimLex-999** (엄격 유의어 $\rho$) | 0.6065 | 0.6107 | **0.6137 (보정 0.6279 · 99.2%)** |
| 무관 단어 평균 노이즈 (LOW 6쌍) | 9.4% | 3.8% | **4.5% (최대 9.2%)** |

### 4. 데블스 플랜 방송 원작 규칙 100% 구현
- **원클릭 규칙 프리셋**: `50분 영어수업 프리셋(4모둠·6힌트·2분30초)` ↔ **`데블스 플랜 방송 원작 프리셋(6모둠·10힌트·15분/5분·생활동/감옥동/탈락)`** 즉시 전환.
- **한 워드당 피스 1개 제한 엄격 적용**: 1·2·3차 전체를 통틀어 한 히든 워드에는 모둠당 피스를 최대 1개까지만 사용 가능.
- **출제 순서 무작위 추첨 & QR 비밀 봉투**: 오프라인 순수 JS QR 코드 스캔 + 가려진 번호(1~5) 선택으로 고개 숙임 없이 비밀 출제.
- **교실 안전장치**: 직전 힌트 취소(`↩ 마지막 힌트 취소`), 새로고침 시 자동 복구(`이전 수업 이어하기`), 2D 의미 레이더 맵, 원어민 발음 TTS, A4 복습지 인쇄.

---

## 로컬 개발 및 재현/검증 방법

```bash
# 1. v3.5 28K 3축 임베딩 + OEWN-2024 + ConceptNet 5.7 지식 그래프 재빌드
python3 scripts/build_embeddings.py \
  --numberbatch /path/to/numberbatch-en-19.08.txt.gz \
  --glove /path/to/glove.6B.300d.txt \
  --conceptnet-en /path/to/conceptnet-en-edges.tsv \
  --cache-dir /tmp/ehw_embed_cache

# 2. 30쌍 정량 벤치마크 & 300개 전수 >=95% 도달 검증
python3 scripts/benchmark_similarity.py

# 3. JavaScript 엔진·현대명사·ConceptNet 장면보정·브랜드고유명사·1워드 1피스·AI 단위 테스트
node --test tests/engine.test.mjs

# 4. 로컬 정적 웹 서버 실행
python3 -m http.server 8000
```

## 저작권 및 출처 안내
- 본 프로젝트는 교육 목적의 비공식 오픈소스 웹앱이며, 넷플릭스 및 《데블스 플랜》 제작사와 무관합니다.
- 영어 임베딩 및 지식 그래프는 [ConceptNet Numberbatch 19.08 & ConceptNet 5.7](https://github.com/commonsense/conceptnet5) (CC-BY-SA 4.0), [Stanford GloVe 6B](https://nlp.stanford.edu/projects/glove/) (PDDL), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0), [Snowflake Arctic-Embed-XS](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) (Apache 2.0), [Open English WordNet 2024](https://en-word.net/) (CC-BY 4.0), [Princeton WordNet 3.0](https://wordnet.princeton.edu/)을 기반으로 오프라인 전처리되었습니다.
