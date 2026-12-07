# HIDDEN WORD v2.0 — High School English Classroom Semantic Deduction Game

넷플릭스 《데블스 플랜: 데드 어게인》 5일차 메인매치 **〈히든 워드(Hidden Word)〉** 규칙을 고등학교 영어 수업에 최적화한 **100% 정적·무료·API 키 불필요·오프라인 PWA** 웹게임입니다.

- **라이브 접속 (GitHub Pages)**: https://babybazz.github.io/english-hidden-word/
- **비용 / API 키**: **0원 / 불필요** (브라우저 로컬 25,000 영단어 벡터 + Princeton WordNet 3.0)
- **지원 환경**: 교실 TV·빔프로젝터 PC (16:9), 노트북, 태블릿, 스마트폰 (PWA 오프라인 캐시)

---

## v2.0 핵심 업그레이드

### 1. ConceptNet Numberbatch 25,000 영단어 + Princeton WordNet 3.0 하이브리드 엔진
- **어휘 확장**: 고교·수능·일상 필수 영단어 **25,000개** 선별 (웹 잡음 토큰 제거) → 128차원 PCA + Int8 양자화(`data/vectors.bin` 3.05 MB, 원본 300d 대비 코사인 상관계수 $r = 0.9117$).
- **WordNet 3.0 명사 전용(Nouns-Only) 품사 검증 (`data/pos.bin`)**:
  - 15,731개 명사(14,275개 핵심 명사) 품사 비트마스크 탑재.
  - 방송 원작처럼 **명사 힌트만 허용** 스위치 지원(형용사·부사·동사 힌트 자동 차단, 교사 설정으로 해제 가능).
  - 1위 자동 공개, AI 출제 힌트, TOP 10 연관어에서도 형용사(`unreal`, `electoral`)·동사(`lit`)를 제거해 **순수 영어 명사**만 표시.
- **방송 스타일 실시간 3축 분석 (`data/wordnet.json`)**:
  - WordNet 26개 의미 영역(lexnames) + 2,200개 공통 상위 개념(hypernyms) + 벡터 거리를 결합해 모든 힌트마다 **의미적 거리 / 문맥적 공생 / 관계적 구조** 3축 수치와 한국어 1줄 해설을 API 없이 실시간 생성.
- **전수 도달성 자동 검증**: 7개 기본 단어팩 **240개 영어 명사 100%**가 순수 명사 전용 + 어근 꼼수 차단 모드에서도 최소 5개 이상의 정당한 명사 힌트로 `≥ 95.0%` 도달 검증 완료.

### 2. 교실 현장 특화 기능
- **QR 비밀 단어 봉투 + 가려진 번호 선택 (Zero-Server)**:
  - 오프라인 순수 JS ISO/IEC 18004 QR 코드 생성기(`js/qr-svg.js`)로 출제 모둠의 5개 단어를 QR에 담아 표시.
  - 출제 모둠 대표가 스마트폰으로 QR을 스캔해 1~5번 단어를 확인한 뒤 번호만 말하면, 교사가 화면의 `1번 카드 ~ 5번 카드`만 눌러 **다른 모둠이 고개를 숙이지 않아도 완벽히 비밀 출제** 가능!
- **2D 의미 거리 레이더 맵 (`js/radar-map.js`)**:
  - 턴 종료 시 128차원 벡터 방향과 보정 유사도를 2D 원형 레이더(SVG)로 시각화해 학생들에게 단어 간 의미 거리를 직관적으로 제시.
- **원어민 영어 발음 TTS (`js/speech-tts.js`)**:
  - 정답, TOP 10 연관 명사 카드, 비밀 봉투 카드, 스튜디오 단어 클릭 시 브라우저 내장 영어 발음(`en-US`) 재생.
- **7종 240명사 커리큘럼 팩 (`data/packs.json`)**:
  - 고교 필수 명사(35), 학교·생활·감성 명사(35), 수능 빈출 추상·학술 명사(35), 고3 수능·평가원 킬러 명사(40), 과학·기술·문화 테마팩(35), 고난도 다의어 챌린지(30), 직업·인물·사회 팩(30).
- **오프라인 PWA 캐시 (`manifest.json`, `sw.js`)**: 첫 로딩 이후 교실 와이파이가 끊겨도 즉시 동작.

---

## 로컬 개발 및 재현/검증 방법

```bash
# 1. 임베딩 + WordNet 품사/계층 데이터 재빌드
python3 scripts/build_embeddings.py --input /path/to/numberbatch-en-19.08.txt.gz --download

# 2. 25,000단어 명사 전용 벤치마크 & 240개 전수 >=95% 도달 검증
python3 scripts/benchmark_similarity.py

# 3. JavaScript 엔진·WordNet 품사·3축 분석·QR·레이더·AI 솔버 단위 테스트
node --test tests/engine.test.mjs

# 4. 로컬 정적 웹 서버 실행
python3 -m http.server 8000
```

## 저작권 및 출처 안내
- 본 프로젝트는 교육 목적의 비공식 오픈소스 웹앱이며, 넷플릭스 및 《데블스 플랜》 제작사와 무관합니다.
- 영어 어휘 임베딩은 [ConceptNet Numberbatch 19.08](https://github.com/commonsense/conceptnet-numberbatch) (CC-BY-SA 4.0), 품사 및 계층 정보는 [Princeton WordNet 3.0](https://wordnet.princeton.edu/)을 기반으로 전처리되었습니다.
