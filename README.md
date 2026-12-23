# 공공문서 분석 및 RAG 질의응답 시스템 (`gemma-demo`)

로컬 LLM(Gemma)과 웹·문서 RAG(검색 증강 생성), 계산 도구(SymPy·Pint), 다중 계정 로그인을 결합한 Flask 기반 웹 애플리케이션입니다. 외부 클라우드에 문서를 직접 업로드하지 않고도 라즈베리 파이 로컬 환경에서 공공문서·법률 자료를 요약·검증하고, 실시간 웹 근거와 대조하여 할루시네이션을 줄일 수 있도록 설계되었습니다.

---

## 주요 기능

- **하이브리드 RAG (로컬 문서 + 웹 검색)**
  - PDF/TXT 인코딩 자동 판별, 청크 분할·캐싱, 코사인 유사도 기반 문서 검색
  - Gemma 키워드 추출 및 DuckDuckGo(`ddgs`) 병렬 웹 검색, 공식 도메인(`.go.kr`, `.gov`) 우선 랭킹
  - 첨부 문서 요약 시에도 본문 앞부분을 키워드 시드로 활용해 외부 웹 근거와 대조·오류 검증 수행
- **실시간 스트리밍 응답 및 용어 사전 분리**
  - `fetch` 스트리밍으로 답변을 실시간 출력하고, `---` 구분선 아래 핵심 전문 용어 2~4개를 자동 분리·검증하여 표시
- **안전한 계산·단위 변환 도구**
  - AST 기반 안전 수식 파서 + SymPy(사칙연산, 미분, 적분, 방정식 풀이) 및 Pint(단위 변환) 연동
- **다중 계정 인증 및 파일 격리**
  - `manage_users.py` 기반 계정 관리(`users.json` 실시간 자동 리로드, 개수 제한 없음)
  - 해시 비밀번호, IP 기반 로그인 잠금, `{user_id}_{file_id}.{ext}` 경로 격리 적용

---

## 디렉터리 구조

```text
gemma-demo/
├── app.py                  # 메인 Flask 서버 (로컬 LLM, RAG, 계산 도구, 인증)
├── manage_users.py         # 계정 관리 스크립트 (add / del / passwd / list)
├── test.py                 # RAG 유무 할루시네이션 비교 평가 스크립트
├── rag_eval_results.csv    # 평가 결과 (CSV)
├── rag_eval_results.json   # 평가 결과 (JSON)
├── templates/              # 프론트엔드 HTML (index.html, login.html)
├── uploads/                # 사용자별 업로드 문서 (Git 제외)
├── documents/              # 공용 로컬 문서 (Git 제외)
├── knowledge_dir/          # 참고 자료 폴더 (Git 제외)
└── .gitignore              # 비밀 데이터·모델·가상환경 제외 설정
```

> 보안 및 용량 문제로 모델 파일(`*.gguf`), 인증 데이터(`users.json`, `secret_key.bin`), 가상환경(`stepbackport/`)은 저장소에 포함되지 않습니다.

---

## 설치 및 실행 방법

### 1. 패키지 설치
```bash
pip install flask werkzeug llama-cpp-python pypdf ddgs sympy pint
```

### 2. 모델 파일 배치 및 초기 계정 생성
프로젝트 루트(`~/gemma-demo`)에 `gemma-4-E2B-it-Q4_0.gguf` 파일을 배치한 뒤 계정을 생성합니다.

```bash
python manage_users.py add admin
```

### 3. 서버 실행
```bash
python app.py
```

- 세션 자동 로그아웃(유휴 시간 제한)을 끄고 싶을 때는 환경변수를 지정해 실행합니다.
  ```bash
  SESSION_IDLE_MINUTES=0 python app.py
  ```

---

## 계정 관리 (`manage_users.py`)

서버를 재시작하지 않아도 `users.json` 변경 사항이 자동으로 반영됩니다.

```bash
python manage_users.py add <id>       # 계정 추가
python manage_users.py del <id>       # 계정 삭제
python manage_users.py passwd <id>    # 비밀번호 재설정
python manage_users.py list           # 등록된 계정 목록 조회
```

---

## RAG 성능 평가 결과 (15문항 기준)

동일한 15개 공공·법령·최신 수치 문항에 대해 **No-RAG(순수 LLM)**와 **RAG(웹 검색 결합)** 결과를 비교했습니다.

| 지표 | No-RAG (순수 LLM) | RAG (웹 검색 결합) |
| :--- | :---: | :---: |
| **정확한 답변 (정답률)** | 20.0% (3/15) | **86.7% (13/15)** |
| **미응답·확인 필요 (보수적 응답)** | 66.7% (10/15) | **13.3% (2/15)** |
| **오답·할루시네이션** | 13.3% (2/15) | **0.0% (0/15)** |
| **평균 응답 시간** | 26.42초 | 42.35초 (검색 3.69초 + 생성 38.66초) |

- No-RAG 환경에서는 존재하지 않는 조문 생성(`도로교통법 제15조의2`) 및 수치 오류(`부모급여 만 0세 50만 원`)가 발생했으나, 웹 검색 RAG 적용 시 최신 수치와 오류를 교정하고 근거가 부족한 항목은 추측 없이 미명시 안내로 할루시네이션을 억제했습니다.

---

## 기술 스택

- **Backend:** Python 3, Flask, Werkzeug
- **AI / RAG:** `llama-cpp-python` (`gemma-4-E2B-it-Q4_0.gguf`), `pypdf`, `ddgs`
- **Tools:** SymPy, Pint
- **Frontend:** HTML, CSS, JavaScript
