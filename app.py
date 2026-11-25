import ast
import heapq
import logging
import os
import re
import json
import secrets
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4
from urllib.parse import urlparse

from ddgs import DDGS
from flask import Flask, Response, g, jsonify, redirect, render_template, request, session
from werkzeug.security import check_password_hash, generate_password_hash
from llama_cpp import Llama
from pypdf import PdfReader
import sympy as sp
from pint import UnitRegistry

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

MODEL_PATH = "./gemma-4-E2B-it-Q4_0.gguf"
DOCUMENT_DIR = "./documents"
UPLOAD_DIR = "./uploads"

# ---------------- 성능 관련 설정 (환경변수로 조정 가능) ----------------
N_CTX = int(os.getenv("N_CTX", "4096"))                      # 컨텍스트가 작을수록 프롬프트 처리가 빠름
N_THREADS = int(os.getenv("N_THREADS", str(os.cpu_count() or 4)))
N_BATCH = int(os.getenv("N_BATCH", "512"))
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "0"))           # GPU가 있으면 -1 로 설정
USE_LLM_VERIFY = os.getenv("LLM_VERIFY", "0") == "1"         # 검색 결과 LLM 검증(느림). 기본은 휴리스틱
ANSWER_MAX_TOKENS = int(os.getenv("ANSWER_MAX_TOKENS", "950"))   # 본문 맥락 강화 + 용어 사전 약 160
KEYWORD_BY_LLM = os.getenv("KEYWORD_BY_LLM", "1") == "1"   # Gemma가 검색 키워드를 직접 생성

MAX_SEARCH_QUERIES = 3
MAX_RESULTS_PER_QUERY = 4
MAX_EVIDENCE = 6                 # LLM 검증 모드에서 쓰는 웹 근거 상한
MAX_EVIDENCE_PER_TERM = 2        # 키워드 하나당 웹 근거 개수
MAX_EVIDENCE_BODY = 350
MAX_CONTEXT_CHARS = 4200         # 문서 맥락 확보를 위해 확대
MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_CHARS = 400
MAX_LOCAL_RESULTS = 2
UPLOAD_TTL_HOURS = float(os.getenv("UPLOAD_TTL_HOURS", "24"))   # 업로드 파일 보관 시간 (0 이하면 자동 삭제 안 함)
MAX_ATTACHED_FILES = 3          # 질문 하나에 쓸 수 있는 첨부 문서 수 (프런트엔드 MAX_ATTACHED_FILES와 같게)
MAX_ATTACHED_CHUNKS = 5         # 첨부 문서에서 프롬프트에 넣을 조각 수 (앞-중간-끝 흐름 확보)
LOCAL_BUDGET_RATIO = 0.6        # 참고 자료 글자 예산(MAX_CONTEXT_CHARS) 중 문서에 배정하는 비율
ATTACH_MIN_SCORE = 0.05         # 질문과 문서의 유사도가 이보다 낮으면 문서 전체를 훑어보는 방식으로 전환
MAX_EXPRESSION_LENGTH = 200
MAX_POWER = 100
SEARCH_TIMEOUT = 6               # 초
SEARCH_CACHE_TTL = 600           # 초
SEARCH_CACHE_SIZE = 128

OFFICIAL_DOMAIN_SUFFIXES = (".go.kr", ".gov", ".gov.kr")
ALLOWED_EXTENSIONS = {"pdf", "txt"}

# ---- 로그인 (계정 개수 제한 없음) ----
USERS_FILE = os.getenv("USERS_FILE", "./users.json")             # manage_users.py 로 만듭니다
SECRET_KEY_FILE = os.getenv("SECRET_KEY_FILE", "./secret_key.bin")   # 세션 서명 키 (없으면 자동 생성)
SESSION_IDLE_MINUTES = float(os.getenv("SESSION_IDLE_MINUTES", "60"))   # 이 시간 동안 아무 요청이 없으면 로그아웃 (0이면 끔)
LOGIN_MAX_FAILS = int(os.getenv("LOGIN_MAX_FAILS", "5"))          # 같은 IP에서 연속 실패 허용 횟수
LOGIN_LOCK_SECONDS = int(os.getenv("LOGIN_LOCK_SECONDS", "300"))  # 초과 시 잠그는 시간
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "0") == "1"           # HTTPS로 접속할 때만 1 (http에서 1이면 로그인 유지가 안 됨)

os.makedirs(DOCUMENT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    n_threads_batch=N_THREADS,
    n_batch=N_BATCH,
    n_gpu_layers=N_GPU_LAYERS,
    use_mmap=True,
    verbose=False
)
LLM_LOCK = Lock()

# 첫 요청 지연을 없애기 위한 워밍업
try:
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "안녕"}], max_tokens=1
    )
except Exception:
    logger.warning("워밍업 실패 (무시)")

ureg = UnitRegistry(autoconvert_offset_to_baseunit=True)

SEARCH_POOL = ThreadPoolExecutor(max_workers=6)    # 검색어별 병렬 검색
REQUEST_POOL = ThreadPoolExecutor(max_workers=4)   # 웹 근거 수집 전체를 백그라운드로

# 자주 쓰는 한국어/영어 단위 별칭
UNIT_ALIASES = {
    "밀리미터": "millimeter", "mm": "millimeter",
    "센티미터": "centimeter", "cm": "centimeter",
    "미터": "meter", "m": "meter",
    "킬로미터": "kilometer", "km": "kilometer",
    "인치": "inch", "inch": "inch", "in": "inch",
    "피트": "foot", "ft": "foot",
    "그램": "gram", "g": "gram",
    "킬로그램": "kilogram", "kg": "kilogram",
    "밀리그램": "milligram", "mg": "milligram",
    "파운드": "pound", "lb": "pound",
    "온스": "ounce", "oz": "ounce",
    "밀리초": "millisecond", "ms": "millisecond",
    "초": "second", "s": "second", "sec": "second",
    "분": "minute", "min": "minute",
    "시간": "hour", "h": "hour", "hr": "hour",
    "밀리리터": "milliliter", "ml": "milliliter",
    "리터": "liter", "l": "liter",
    "섭씨": "degC", "°C": "degC", "celsius": "degC",
    "화씨": "degF", "°F": "degF", "fahrenheit": "degF",
    "켈빈": "kelvin", "K": "kelvin",
    "제곱미터": "meter**2", "m2": "meter**2", "m²": "meter**2",
    "제곱킬로미터": "kilometer**2", "km2": "kilometer**2", "km²": "kilometer**2",
    "헥타르": "hectare", "ha": "hectare",
    "제곱센티미터": "centimeter**2", "cm2": "centimeter**2", "cm²": "centimeter**2",
    "세제곱미터": "meter**3", "m3": "meter**3", "m³": "meter**3",
    "km/h": "kilometer/hour", "m/s": "meter/second",
}
# 대소문자 무시 조회용 사전 (먼저 나온 키 우선: 기존 동작과 동일)
UNIT_ALIASES_LOWER = {}
for _k, _v in UNIT_ALIASES.items():
    UNIT_ALIASES_LOWER.setdefault(_k.lower(), _v)

# ---------------- 미리 컴파일한 정규식 ----------------
_TOKEN_RE = re.compile(r"[가-힣]+|[a-zA-Z]+|\d+")
_TERM_SPLIT_RE = re.compile(r"[?？\n,，;；/]+")
_LAW_RE = re.compile(r"[가-힣A-Za-z]+법\s*제\s*\d+\s*조(?:\s*제\s*\d+\s*호)?")
_TERM_SUFFIX_RE = re.compile(
    r"\s*(?:이란|란|이라는\s*것은|이라는|"
    r"(?:이|가|은|는)\s*(?:무엇인가요|무엇인가|무엇이야|무엇입니까|뭐야|뭔가요|뭐예요)|"
    r"(?:에\s*대해|을|를)\s*(?:알려\s*줘|알려주세요|설명해\s*줘|설명해주세요)|"
    r"(?:의\s*)?(?:뜻|의미|정의)(?:이?\s*(?:뭐야|뭔가요|무엇인가요))?|"
    r"알려\s*줘|알려주세요|설명해\s*줘|설명해주세요|무엇인가요|무엇인가|뭐야|뭔가요)\s*$"
)
_SPACE_RE = re.compile(r"\s+")
_UNIT_PATTERN = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(" + "|".join(
        re.escape(a) for a in sorted(UNIT_ALIASES, key=len, reverse=True)
    ) + r")\s*(?:를|을|에서)?\s*(?:에서\s*)?(?:를\s*)?"
    r"(?:to|→|로|으로|로\s*변환|으로\s*변환)?\s*(" + "|".join(
        re.escape(a) for a in sorted(UNIT_ALIASES, key=len, reverse=True)
    ) + r")",
    re.IGNORECASE
)
_EXPLAIN_RE = re.compile(
    r"설명|풀이 과정|과정도|왜|유도|근거|출처|자료|문서|법령|법률|최근|최신|검색"
)
_WEB_NEEDED_RE = re.compile(r"법령|법률|최근|최신|검색|출처|자료|문서|사회보장")
_FILE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SUMMARY_RE = re.compile(r"요약|정리|핵심|분석|개요|전체|주요\s*내용|무슨\s*내용|어떤\s*내용|번역")
# 프런트엔드가 본문을 붙여넣었을 때 만드는 질문 형식
SOURCE_MARK = "[원본 문서 본문]\n"
REQUEST_MARK = "\n\n[사용자 요청사항]\n"
DEFAULT_FILE_REQUEST = "첨부한 문서를 분석하고 요약해주세요."


# ---------------- 유사도 (질문 벡터를 한 번만 계산) ----------------
def tokenize(text):
    return _TOKEN_RE.findall(str(text).lower())

def make_vector(text):
    vec = Counter(tokenize(text))
    norm = sum(v * v for v in vec.values()) ** 0.5
    return vec, norm

def cosine_vec(vec_a, norm_a, vec_b, norm_b):
    if not norm_a or not norm_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(c * vec_b[t] for t, c in vec_a.items() if t in vec_b)
    return dot / (norm_a * norm_b)

def cosine_similarity(text_a, text_b):
    va, na = make_vector(text_a)
    vb, nb = make_vector(text_b)
    return cosine_vec(va, na, vb, nb)


# ---------------- LLM ----------------
def call_llm(messages, max_tokens=512, temperature=0.1):
    with LLM_LOCK:
        result = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
    return result["choices"][0]["message"]["content"].strip()

def extract_json(text):
    text = re.sub(r"^\s*```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


# ---------------- 웹 검색 ----------------
def extract_search_terms(question):
    """질문에서 설명할 키워드를 뽑아 (용어, 검색어) 목록으로 반환합니다.
    예: "딥러닝이란? 양자화란? YOLO란?" -> 딥러닝 / 양자화 / YOLO"""
    terms = []
    law_match = _LAW_RE.search(question)
    if law_match:
        law = _SPACE_RE.sub(" ", law_match.group(0)).strip()
        terms.append((law, law))
    for segment in _TERM_SPLIT_RE.split(question):
        segment = segment.strip()
        if not segment:
            continue
        term = segment
        for _ in range(3):  # "~이란 무엇인가요"처럼 어미가 겹친 경우를 위해 반복 제거
            stripped = _TERM_SUFFIX_RE.sub("", term).strip()
            if not stripped or stripped == term:
                break
            term = stripped
        term = _SPACE_RE.sub(" ", term.strip(" .,'\"“”‘’()[]"))[:80]
        if not term:
            continue
        query = f"{term} 정의" if len(term) <= 20 else term
        terms.append((term, query))
    unique, seen = [], set()
    for term, query in terms:
        if term not in seen:
            seen.add(term)
            unique.append((term, query))
    return unique[:MAX_SEARCH_QUERIES]

def normalize_url(url):
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return ""
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    except Exception:
        return ""

def get_domain(url):
    try:
        return (urlparse(url).hostname or "").lower().rstrip(".")
    except Exception:
        return ""

def is_official_domain(url):
    domain = get_domain(url)
    return any(domain == suffix.lstrip(".") or domain.endswith(suffix)
               for suffix in OFFICIAL_DOMAIN_SUFFIXES)

# 검색어별 TTL 캐시 (같은 질문 반복 시 네트워크 호출 생략)
_SEARCH_CACHE = {}
_SEARCH_CACHE_LOCK = Lock()

def _cache_get(query):
    with _SEARCH_CACHE_LOCK:
        entry = _SEARCH_CACHE.get(query)
    if entry and time.time() - entry[0] < SEARCH_CACHE_TTL:
        return entry[1]
    return None

def _cache_put(query, items):
    with _SEARCH_CACHE_LOCK:
        if len(_SEARCH_CACHE) >= SEARCH_CACHE_SIZE:
            _SEARCH_CACHE.pop(next(iter(_SEARCH_CACHE)), None)
        _SEARCH_CACHE[query] = (time.time(), items)

def _search_one(query):
    cached = _cache_get(query)
    if cached is not None:
        return cached
    try:
        logger.info("웹 검색: %s", query)
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            items = list(ddgs.text(query, max_results=MAX_RESULTS_PER_QUERY) or [])
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = normalize_url(str(item.get("href", "")))
            if not url:
                continue
            normalized.append({
                "title": str(item.get("title", "")),
                "url": url,
                "body": str(item.get("body", "")),
            })
        _cache_put(query, normalized)
        return normalized
    except Exception as exc:
        logger.warning("웹 검색 실패: query=%r, error=%s", query, exc)
        return []

def search_web(queries):
    # 검색어를 병렬로 실행 (순서는 유지)
    batches = list(SEARCH_POOL.map(_search_one, queries))
    results, seen = [], set()
    for batch in batches:
        for item in batch:
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            results.append(item)
    results.sort(key=lambda item: is_official_domain(item["url"]), reverse=True)
    return results[:12]

def rank_search_results(question, candidates):
    """LLM 호출 없이 공식 도메인 + 유사도로 근거를 선별합니다."""
    qv, qn = make_vector(question)
    scored = []
    for item in candidates:
        dv, dn = make_vector(item["title"] + " " + item["body"])
        similarity = cosine_vec(qv, qn, dv, dn)
        official = is_official_domain(item["url"])
        if similarity >= 0.08 or (official and similarity >= 0.04):
            scored.append((similarity + (0.15 if official else 0.0), {
                **item,
                "official_domain": official,
                "reason": "유사도·도메인 기반 선별",
            }))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:MAX_EVIDENCE]]

def verify_search_results_llm(question, candidates):
    """(선택) LLM으로 검색 결과를 검증합니다. LLM_VERIFY=1 일 때만 사용."""
    compact_candidates = [{
        "id": index,
        "title": item["title"][:200],
        "url": item["url"],
        "official_domain": is_official_domain(item["url"]),
        "body": item["body"][:500]
    } for index, item in enumerate(candidates)]
    messages = [
        {
            "role": "system",
            "content": (
                "한국 공공문서 검색 결과 검증기입니다. 질문과 각 결과를 개별 평가하세요. "
                "공식 도메인이라는 이유만으로 관련성이나 신뢰성을 무조건 인정하지 마세요. "
                "법령 원문과 공공기관 자료는 우선적으로 평가하세요. "
                "반드시 JSON 객체 하나만 출력하세요. "
                '{"results":[{"id":0,"relevant":true,"reliable":true,"reason":"짧은 근거"}]}'
            )
        },
        {
            "role": "user",
            "content": (
                f"질문:\n{question}\n\n검색 결과:\n"
                + json.dumps(compact_candidates, ensure_ascii=False)
            )
        }
    ]
    parsed = extract_json(call_llm(messages, max_tokens=500))
    verdicts = parsed.get("results", [])
    if not isinstance(verdicts, list):
        raise ValueError("검증 결과 형식이 올바르지 않습니다.")
    verdict_map = {
        v.get("id"): v for v in verdicts
        if isinstance(v, dict) and isinstance(v.get("id"), int)
    }
    accepted = []
    for index, item in enumerate(candidates):
        verdict = verdict_map.get(index, {})
        if verdict.get("relevant") is True and verdict.get("reliable") is True:
            accepted.append({
                **item,
                "official_domain": is_official_domain(item["url"]),
                "reason": str(verdict.get("reason", ""))
            })
    return accepted[:MAX_EVIDENCE]

def verify_search_results(question, candidates):
    if not candidates:
        return []
    if USE_LLM_VERIFY:
        try:
            accepted = verify_search_results_llm(question, candidates)
            logger.info("LLM 검증 완료: 후보 %d개, 채택 %d개",
                        len(candidates), len(accepted))
            return accepted
        except Exception:
            logger.exception("LLM 검증 실패, 휴리스틱으로 대체")
    return rank_search_results(question, candidates)

_KEYWORD_CACHE = {}
_KEYWORD_CACHE_LOCK = Lock()

def generate_keywords_llm(question):
    """Gemma가 질문을 읽고 웹 검색용 핵심 키워드를 직접 만듭니다."""
    messages = [
        {"role": "system", "content": (
            "당신은 웹 검색어 생성기입니다. 사용자의 질문을 읽고 검색에 사용할 핵심 키워드(용어)를 "
            f"최대 {MAX_SEARCH_QUERIES}개 뽑으세요. "
            "키워드는 조사와 어미를 뺀 짧은 명사구여야 합니다. "
            "설명을 요구하는 용어가 여러 개면 각각 별도 키워드로 나누세요. "
            "법령명과 조문 번호가 있으면 하나의 키워드로 유지하세요. "
            "반드시 JSON 객체 하나만 출력하세요. "
            '예: {"keywords":["딥러닝","양자화"]}'
        )},
        {"role": "user", "content": question[:500]},
    ]
    parsed = extract_json(call_llm(messages, max_tokens=80, temperature=0.0))
    raw = parsed.get("keywords", []) if isinstance(parsed, dict) else []
    keywords, seen = [], set()
    if isinstance(raw, list):
        for keyword in raw:
            if not isinstance(keyword, str):
                continue
            keyword = _SPACE_RE.sub(" ", keyword.strip(" .,'\"“”‘’()[]"))[:40]
            if keyword and keyword not in seen:
                seen.add(keyword)
                keywords.append(keyword)
    return keywords[:MAX_SEARCH_QUERIES]

def get_search_terms(question):
    """(용어, 검색어) 목록. Gemma 키워드 생성 -> 실패/빈 결과면 규칙 기반으로 대체."""
    key = question.strip()
    with _KEYWORD_CACHE_LOCK:
        cached = _KEYWORD_CACHE.get(key)
    if cached is not None:
        return cached
    terms = []
    if KEYWORD_BY_LLM:
        try:
            keywords = generate_keywords_llm(question)
            logger.info("Gemma 키워드: %s", keywords)
            terms = [(kw, f"{kw} 정의" if len(kw) <= 20 else kw) for kw in keywords]
        except Exception:
            logger.exception("Gemma 키워드 생성 실패, 규칙 기반으로 대체")
    if not terms:
        terms = extract_search_terms(question)
    with _KEYWORD_CACHE_LOCK:
        if len(_KEYWORD_CACHE) >= 128:
            _KEYWORD_CACHE.pop(next(iter(_KEYWORD_CACHE)), None)
        _KEYWORD_CACHE[key] = terms
    return terms

def rank_for_term(term, candidates):
    """키워드 하나에 대해 검색 결과를 선별합니다(LLM 호출 없음)."""
    tv, tn = make_vector(term)
    tokens = [tok for tok in tokenize(term) if len(tok) >= 2] or tokenize(term)
    scored = []
    for item in candidates:
        text = (item["title"] + " " + item["body"]).lower()
        if tokens and not any(tok in text for tok in tokens):
            continue
        dv, dn = make_vector(text)
        official = is_official_domain(item["url"])
        score = cosine_vec(tv, tn, dv, dn) + (0.15 if official else 0.0)
        scored.append((score, {**item, "official_domain": official, "term": term}))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:MAX_EVIDENCE_PER_TERM]]

def retrieve_web_evidence(question):
    terms = get_search_terms(question)
    if not terms:
        return []
    logger.info("검색 키워드: %s", [term for term, _ in terms])
    queries = [query for _, query in terms]
    if USE_LLM_VERIFY:
        return verify_search_results(question, search_web(queries))
    batches = list(SEARCH_POOL.map(_search_one, queries))   # 키워드별 병렬 검색
    evidence, seen = [], set()
    for (term, _), batch in zip(terms, batches):
        for item in rank_for_term(term, batch):
            if item["url"] not in seen:
                seen.add(item["url"])
                evidence.append(item)
    logger.info("웹 근거: %d개", len(evidence))
    return evidence


# ---------------- 로컬 문서 (파싱·토큰화 결과를 캐시) ----------------
def extract_pdf_text(path):
    try:
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        logger.exception("PDF 읽기 실패: %s", path)
        return ""

def read_document(path):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".pdf":
        return extract_pdf_text(path)
    if extension == ".txt":
        try:
            with open(path, "rb") as file:
                data = file.read()
        except OSError:
            logger.exception("TXT 읽기 실패: %s", path)
            return ""
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):             # 윈도우 메모장 '유니코드' 저장(UTF-16)
            try:
                return data.decode("utf-16")
            except UnicodeDecodeError:
                pass
        for encoding in ("utf-8-sig", "cp949", "euc-kr"):           # utf-8-sig: BOM 문자를 자동으로 제거
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace")               # 알 수 없는 인코딩도 빈 문서로 만들지 않음
    return ""

def split_into_chunks(text, chunk_size=1000, overlap=150):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

_DOC_CACHE = {}   # path -> ((mtime_ns, size), [(index, chunk, vec, norm), ...])
_DOC_CACHE_LOCK = Lock()

def _load_doc_chunks(path):
    try:
        stat = os.stat(path)
    except OSError:
        return []
    signature = (stat.st_mtime_ns, stat.st_size)
    with _DOC_CACHE_LOCK:
        cached = _DOC_CACHE.get(path)
    if cached and cached[0] == signature:
        return cached[1]
    chunks = []
    for index, chunk in enumerate(split_into_chunks(read_document(path))):
        vec, norm = make_vector(chunk)
        chunks.append((index, chunk, vec, norm))
    with _DOC_CACHE_LOCK:
        _DOC_CACHE[path] = (signature, chunks)
    return chunks

UPLOAD_NAMES = {}   # file_id -> 사용자가 올린 원래 파일명 (표시용. 서버를 재시작해도 동작에는 영향 없음)

def clean_display_name(filename):
    name = os.path.basename(str(filename).replace("\\", "/"))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:120] or "업로드 문서"

def cleanup_uploads():
    """보관 기간(UPLOAD_TTL_HOURS)이 지난 업로드 파일을 삭제합니다."""
    if UPLOAD_TTL_HOURS <= 0:
        return
    cutoff = time.time() - UPLOAD_TTL_HOURS * 3600
    try:
        entries = list(os.scandir(UPLOAD_DIR))
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                os.remove(entry.path)
                with _DOC_CACHE_LOCK:
                    _DOC_CACHE.pop(entry.path, None)
                UPLOAD_NAMES.pop(os.path.splitext(entry.name)[0].split("_", 1)[-1], None)
                logger.info("보관 기간이 지난 업로드 삭제: %s", entry.name)
        except OSError:
            logger.warning("업로드 정리 실패: %s", entry.name)

cleanup_uploads()

def resolve_upload_path(file_id, user_id):
    """file_id(32자리 16진수)에 해당하는 '이 계정의' 업로드 파일 경로. 형식이 틀렸거나 없으면 None.
    파일은 '<계정ID>_<ID>.<확장자>'로 저장되므로 다른 계정의 파일은 찾을 수 없고,
    형식을 엄격히 검사하므로 '../' 같은 경로 조작도 통하지 않습니다."""
    if (not isinstance(user_id, str) or not _USER_ID_RE.match(user_id)
            or not isinstance(file_id, str) or not _FILE_ID_RE.match(file_id)):
        return None
    for extension in (".pdf", ".txt"):
        path = os.path.join(UPLOAD_DIR, f"{user_id}_{file_id}{extension}")
        if os.path.isfile(path):
            return path
    return None

def normalize_file_ids(raw):
    """요청의 file_ids를 검증해 최근 MAX_ATTACHED_FILES개만 남깁니다."""
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",")]
    if not isinstance(raw, list):
        return []
    ids = []
    for item in raw:
        if isinstance(item, str) and _FILE_ID_RE.match(item) and item not in ids:
            ids.append(item)
    return ids[-MAX_ATTACHED_FILES:]

def split_question(question):
    """프런트엔드가 만든 '[원본 문서 본문] … [사용자 요청사항] …' 형식에서 요청 부분만 분리합니다.
    키워드 생성·검색·계산 도구 판단은 긴 본문이 아니라 요청 문장으로 해야 정확합니다.
    형식이 아니면 (빈 본문, 질문 전체)를 돌려줍니다."""
    if question.startswith(SOURCE_MARK):
        body, separator, request_text = question[len(SOURCE_MARK):].rpartition(REQUEST_MARK)
        if separator and request_text.strip():
            return body.strip(), request_text.strip()
    return "", question

def is_summary_request(text):
    return bool(_SUMMARY_RE.search(text))

def search_local_documents(question, directories=None):
    """공용 문서 폴더(documents/)에서 질문과 비슷한 조각을 찾습니다.
    업로드 파일(uploads/)은 업로드한 사람이 보낸 file_ids로만 찾으므로 여기서는 검색하지 않습니다."""
    qv, qn = make_vector(question)
    if not qn:
        return []
    matches = []
    for directory in (directories or (DOCUMENT_DIR,)):
        if not os.path.isdir(directory):
            continue
        try:
            filenames = os.listdir(directory)
        except OSError:
            logger.exception("디렉터리 읽기 실패: %s", directory)
            continue
        for filename in filenames:
            path = os.path.join(directory, filename)
            if os.path.splitext(filename)[1].lower() not in (".pdf", ".txt"):
                continue
            if not os.path.isfile(path):
                continue
            for index, chunk, vec, norm in _load_doc_chunks(path):
                score = cosine_vec(qv, qn, vec, norm)
                if score >= 0.05:
                    matches.append({
                        "title": filename,
                        "chunk_index": index,
                        "text": chunk,
                        "score": score,
                        "kind": "local",
                    })
    return heapq.nlargest(MAX_LOCAL_RESULTS, matches, key=lambda item: item["score"])

def _spread_indices(total, count):
    """0..total-1 에서 고르게 퍼진 count개의 위치 (앞·중간·뒤)."""
    if total <= count:
        return list(range(total))
    if count == 1:
        return [0]
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})

def search_attached_documents(request_text, file_ids, user_id):
    """사용자가 올린 문서(file_ids)에서 근거 조각을 고릅니다. (결과 목록, 안내 문구 목록)을 돌려줍니다.
    - 요약·정리·분석 요청이거나 질문 단어가 문서에 거의 없으면: 앞·중간·뒤에서 고르게 뽑아 전체를 훑어봅니다.
    - 그 외에는 질문과 가장 비슷한 조각을 뽑습니다."""
    qv, qn = make_vector(request_text)
    notes, files = [], []
    for file_id in file_ids:
        title = UPLOAD_NAMES.get(file_id, "업로드 문서")
        path = resolve_upload_path(file_id, user_id)
        if path is None:
            notes.append(f"[첨부 문서 안내] '{title}' 파일을 찾을 수 없습니다(보관 기간이 지났을 수 있습니다). "
                         "이 문서의 내용은 알 수 없다고 답하고, 다시 업로드해 달라고 안내하세요.")
            continue
        chunks = _load_doc_chunks(path)
        if not chunks:
            notes.append(f"[첨부 문서 안내] '{title}'에서 글자를 읽어내지 못했습니다(스캔한 이미지 PDF일 수 있습니다). "
                         "이 문서의 내용은 알 수 없다고 답하세요.")
            continue
        files.append((title, chunks))
    if not files:
        return [], notes

    scored = []
    for title, chunks in files:
        for index, chunk, vec, norm in chunks:
            scored.append({
                "title": title, "chunk_index": index, "text": chunk,
                "score": cosine_vec(qv, qn, vec, norm), "total": len(chunks), "kind": "upload",
            })
    overview = is_summary_request(request_text) or max(s["score"] for s in scored) < ATTACH_MIN_SCORE
    if overview:
        quota = max(1, MAX_ATTACHED_CHUNKS // len(files))
        results = []
        for title, chunks in files:
            for position in _spread_indices(len(chunks), quota):
                index, chunk, _vec, _norm = chunks[position]
                is_last = len(chunks) > 1 and position == len(chunks) - 1
                results.append({
                    "title": title, "chunk_index": index, "text": chunk, "score": 0.0, "kind": "upload",
                    "tail": is_last,    # 문서 끝 조각은 글자 수를 줄일 때 앞이 아니라 뒤(맺음말)를 남김
                    "extra": f"문서 위치: {index + 1}/{len(chunks)}" + (" (문서 끝부분)" if is_last else ""),
                })
        if any(len(chunks) > quota for _, chunks in files):
            notes.append("[첨부 문서 안내] 문서가 길어 앞·중간·뒤의 일부 구간만 제공됩니다. "
                         "제공되지 않은 부분은 알 수 없다고 하고 추측하지 마세요.")
        return results, notes

    top = heapq.nlargest(MAX_ATTACHED_CHUNKS, scored, key=lambda item: item["score"])
    top.sort(key=lambda item: (item["title"], item["chunk_index"]))
    for item in top:
        item["extra"] = f"유사도: {item['score']:.3f} | 문서 위치: {item['chunk_index'] + 1}/{item['total']}"
    return top, notes

def format_web_evidence(results, budget=None):
    sections, used = [], 0
    for index, item in enumerate(results, start=1):
        section = (
            f"[웹 자료 {index}]\n용어: {item.get('term', '')}\n제목: {item['title']}\nURL: {item['url']}\n"
            f"공식 도메인: {item['official_domain']}\n"
            f"내용: {item['body'][:MAX_EVIDENCE_BODY]}"
        )
        if budget is not None and used + len(section) > budget:
            if not sections and budget > 200:
                sections.append(section[:budget])
            break                       # 중간에 잘린 자료 대신 온전한 자료만 넣음
        sections.append(section)
        used += len(section) + 2
    return "\n\n".join(sections)

def format_local_evidence(results, budget=None):
    if not results:
        return ""
    per_item = None if budget is None else max(300, budget // len(results))
    sections = []
    for index, item in enumerate(results, start=1):
        label = "업로드 문서" if item.get("kind") == "upload" else "로컬 문서"
        extra = item.get("extra") or f"유사도: {item['score']:.3f}"
        text = item["text"]
        if per_item is not None and len(text) > per_item:
            text = text[-per_item:] if item.get("tail") else text[:per_item]
        sections.append(f"[{label} {index}]\n파일: {item['title']}\n{extra}\n내용:\n{text}")
    return "\n\n".join(sections)


# -------- 안전한 수식 파서: 임의 Python 코드 실행 금지 --------
_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: sp.Mod(a, b),
}
_ALLOWED_UNARYOPS = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}

def _ast_to_sympy(node):
    if isinstance(node, ast.Expression):
        return _ast_to_sympy(node.body)
    if (isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
    if isinstance(node, ast.Name):
        if not re.fullmatch(r"[A-Za-z]", node.id):
            raise ValueError("변수는 한 글자 영문자만 사용할 수 있습니다.")
        return sp.Symbol(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left, right = _ast_to_sympy(node.left), _ast_to_sympy(node.right)
        if isinstance(node.op, ast.Pow) and right.is_number and abs(float(right)) > MAX_POWER:
            raise ValueError(f"지수의 절댓값은 {MAX_POWER} 이하여야 합니다.")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_ast_to_sympy(node.operand))
    raise ValueError("지원하지 않는 수식 요소가 있습니다.")

def parse_math_expression(expression):
    expression = expression.strip()
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("수식이 비어 있거나 너무 깁니다.")
    expression = (expression.replace("×", "*").replace("÷", "/")
                  .replace("−", "-").replace("^", "**").replace("π", "pi"))
    expression = re.sub(r"(?<=[0-9])(?=[A-Za-z(])", "*", expression)
    expression = re.sub(r"(?<=\))(?=[A-Za-z0-9(])", "*", expression)
    expression = re.sub(r"(?<=[A-Za-z])(?=[(])", "*", expression)
    expression = re.sub(r"\bpi\b", "3.141592653589793", expression)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("수식을 해석할 수 없습니다. 예: 2*(3+4), x^2+2*x+1") from exc
    return _ast_to_sympy(tree)

def _find_expression(question):
    text = question.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    text = re.sub(
        r"(미분해\s*줘|미분해줘|미분해|미분|도함수|적분해\s*줘|적분해줘|적분|"
        r"방정식을?\s*풀어줘|풀어줘|풀어|해를\s*구해줘|해를\s*구해|"
        r"계산해줘|계산해|계산|얼마야|얼마인가요|값을\s*구해줘|"
        r"간단히\s*해줘|간단히|정리해줘|정리|수식|방정식|구해줘|구해|"
        r"의|를|을|은|는|값|해줘)",
        " ", text, flags=re.IGNORECASE
    )
    candidates = re.findall(r"[0-9A-Za-z_π().+\-*/^= %]+", text)
    candidates = [c.strip() for c in candidates if c.strip()]
    candidates = [
        c for c in candidates
        if re.search(r"[0-9A-Za-zπ]", c)
        and re.search(r"[+\-*/^=()]|[0-9]\s*[A-Za-z]", c)
    ]
    if not candidates:
        candidates = re.findall(r"[0-9A-Za-z_π().+\-*/^=%\s]+", question)
        candidates = [
            c.strip() for c in candidates
            if c.strip() and re.search(r"[+\-*/^=]", c)
        ]
    if not candidates:
        raise ValueError("계산할 수식을 찾지 못했습니다. 수식을 함께 입력해 주세요.")
    return max(candidates, key=len).replace(" ", "")

def _convert_units(question):
    # 예: 5 km를 m로 변환, 32 화씨를 섭씨로 변환, 10 kg to lb
    match = _UNIT_PATTERN.search(question)
    if not match:
        raise ValueError("단위 변환 형식을 인식하지 못했습니다. 예: 5 km를 m로 변환")
    value, source_alias, target_alias = match.groups()
    source_unit = UNIT_ALIASES_LOWER[source_alias.lower()]
    target_unit = UNIT_ALIASES_LOWER[target_alias.lower()]
    quantity = float(value) * ureg(source_unit)
    converted = quantity.to(target_unit)
    magnitude = converted.magnitude
    # 온도 변환(오프셋 단위)은 내부 계산 때문에 0이 5.68e-14 같은 값으로 나올 수 있어 보정
    if "deg" in source_unit or "deg" in target_unit or "kelvin" in source_unit:
        magnitude = round(magnitude, 10) + 0.0   # +0.0 은 -0.0 을 0.0 으로 바꿈
    return (
        f"{value} {source_alias} = {magnitude:.12g} {target_alias}\n"
        f"변환 도구: Pint\n정규 단위: {source_unit} -> {target_unit}"
    )

def detect_calculation_request(question):
    q = question.lower()
    if re.search(
        r"단위\s*변환|변환해|변환|로 바꾸|으로 바꾸|\bconvert\b|"
        r"\d+(?:\.\d+)?\s*[a-z°²³/]+\s+to\s+[a-z°²³/]+",
        q
    ):
        return "unit"
    if re.search(r"미분|도함수", q):
        return "differentiate"
    if re.search(r"적분", q):
        return "integrate"
    if re.search(r"방정식|해를 구|풀어|solve", q) and "=" in q:
        return "solve"
    if re.search(r"간단히|정리해|식 정리|simplify", q):
        return "simplify"
    if re.search(r"계산|얼마야|얼마인가|값을 구|곱하기|나누기|더하기|빼기", q):
        return "arithmetic"
    if re.fullmatch(r"[\d\s.+\-*/^×÷()%]+", question.strip()):
        return "arithmetic"
    if re.fullmatch(r"[A-Za-z0-9\s.+\-*/^=()%×÷]+", question.strip()) and re.search(r"[=+*/^]", question):
        return "arithmetic"
    return None

def run_calculation_tool(question):
    operation = detect_calculation_request(question)
    if not operation:
        return None
    try:
        if operation == "unit":
            return {"tool": "Pint 단위 변환", "result": _convert_units(question)}
        expression = _find_expression(question)
        if "=" in expression and operation == "solve":
            left_text, right_text = expression.split("=", 1)
            left, right = parse_math_expression(left_text), parse_math_expression(right_text)
            equation = sp.Eq(left, right)
            symbols = sorted(equation.free_symbols, key=lambda symbol: symbol.name)
            if not symbols:
                return {"tool": "SymPy 방정식 풀이",
                        "result": f"식의 참/거짓: {sp.simplify(left - right) == 0}"}
            variable = sp.Symbol("x") if sp.Symbol("x") in symbols else symbols[0]
            answer = sp.solve(equation, variable)
            return {"tool": "SymPy 방정식 풀이",
                    "result": f"{variable}에 대한 해: {sp.sstr(answer)}"}
        expr = parse_math_expression(expression)
        if operation == "differentiate":
            symbols = sorted(expr.free_symbols, key=lambda symbol: symbol.name)
            variable = sp.Symbol("x") if sp.Symbol("x") in symbols else (symbols[0] if symbols else sp.Symbol("x"))
            return {"tool": "SymPy 미분",
                    "result": f"d/d{variable} ({sp.sstr(expr)}) = {sp.sstr(sp.diff(expr, variable))}"}
        if operation == "integrate":
            symbols = sorted(expr.free_symbols, key=lambda symbol: symbol.name)
            variable = sp.Symbol("x") if sp.Symbol("x") in symbols else (symbols[0] if symbols else sp.Symbol("x"))
            return {"tool": "SymPy 적분",
                    "result": f"∫ {sp.sstr(expr)} d{variable} = {sp.sstr(sp.integrate(expr, variable))} + C"}
        if operation == "simplify":
            return {"tool": "SymPy 식 정리",
                    "result": f"{sp.sstr(expr)} -> {sp.sstr(sp.simplify(expr))}"}
        answer = sp.simplify(expr)
        return {"tool": "Python/SymPy 계산기",
                "result": f"{expression} = {sp.sstr(answer)}"}
    except Exception as exc:
        logger.info("계산 도구 처리 실패: %s", exc)
        return {"tool": "계산 도구", "error": str(exc)}

def format_calculation_response(calculator_result):
    """성공한 계산은 LLM이 재작성하지 않도록 일정한 형식으로 반환합니다."""
    if not calculator_result or "error" in calculator_result:
        return None
    result = str(calculator_result.get("result", "")).strip()
    if not result:
        return None
    if calculator_result.get("tool") == "Pint 단위 변환":
        result = result.splitlines()[0].strip()
    return f"[계산 결과]\n{result}"


# ---------------- 프롬프트 / 답변 생성 ----------------
def build_answer_messages(question, level, web_results, local_results, history, calculator_result=None, notes=None):
    calc_text = ""
    if calculator_result:
        if "error" in calculator_result:
            calc_text = ("[계산 도구 처리 실패]\n" + calculator_result["error"] +
                         "\n수식을 해석하지 못했으므로 계산 결과를 추측하지 마세요.")
        else:
            calc_text = (f"[계산 도구 결과]\n도구: {calculator_result['tool']}\n"
                         f"결과: {calculator_result['result']}\n"
                         "이 결과의 숫자와 기호를 임의로 바꾸지 마세요.")
    notes_text = "\n".join(notes or [])
    local_text = format_local_evidence(local_results, budget=int(MAX_CONTEXT_CHARS * LOCAL_BUDGET_RATIO))
    web_budget = MAX_CONTEXT_CHARS - len(calc_text) - len(notes_text) - len(local_text) - 12
    web_text = format_web_evidence(web_results, budget=max(0, web_budget))
    # 순서: 계산 결과 → 안내 → 문서 → 웹 자료. 프롬프트가 길면 뒤쪽(웹 자료)부터 줄어듭니다.
    context = "\n\n".join(part for part in (calc_text, notes_text, local_text, web_text) if part).strip()
    system_prompt = (
        "당신은 한국 공공문서와 법률을 설명하는 AI이며 계산 도구도 사용할 수 있습니다.\n"
        f"답변 대상: {level}\n\n"
        "[기본 원칙]\n"
        "1. 제공된 참고 자료에 근거하여 답하세요. 자료에 없는 사실이나 출처를 만들지 마세요.\n"
        "2. 근거가 부족하면 불확실하다고 밝히세요.\n"
        "3. 법률 원문과 일반적인 해석을 구분하세요.\n"
        "4. 계산 도구 결과가 제공되면 숫자와 기호를 정확히 보존하세요.\n"
        "5. 계산 도구 처리 실패가 제공되면 성공한 것처럼 답하지 말고 수식을 다시 요청하세요.\n"
        "6. 한국어로 답하세요.\n"
        "7. [업로드 문서]나 사용자가 붙여넣은 본문이 있으면 그 내용을 주된 분석 대상으로 삼되, [웹 자료]·[로컬 문서]와 대조하여 사실 오류, 수치·법령 불일치, 왜곡된 내용이 있는지 검증하세요.\n"
        "8. 문서 내용 중 [웹 자료]·[로컬 문서]의 공식 근거와 다른 부분(오류 의심 사항)이 발견되면 해당 부분을 명확히 짚어 수정·보완 설명을 덧붙이세요.\n"
        "9. 요약이나 정리를 요청받으면 핵심 단어만 단편적으로 나열하지 말고, '배경·목적 → 핵심 기준·절차 → 결론·영향'이 자연스럽게 연결되도록 전체 맥락 중심으로 서술하세요.\n\n"
        "[용어 설명 규칙]\n"
        "질문에 설명할 용어(키워드)가 여러 개면 용어마다 소제목으로 나누어 '정의 → 핵심 설명' 순서로 간결하게 답하세요. "
        "용어에 해당하는 참고 자료가 없으면 그 용어는 근거가 부족하다고 밝히세요. "
        "법령 관련 용어는 질문의 법령명과 조문 번호를 참고 자료와 대조하세요.\n\n"
        "[참고 자료 및 도구 결과]\n"
        f"{context if context else '검색된 근거 자료와 계산 도구 결과가 없습니다.'}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    if isinstance(history, list):
        for message in history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(message, dict):
                continue
            role, content = message.get("role"), message.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                if role == "assistant":
                    # 용어 사전과 길이 안내문은 대화 기록에서 제외 (모델이 따라 하거나 토큰을 낭비하는 것을 방지)
                    content = strip_glossary(content) or content
                messages.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
    messages.append({"role": "user", "content": question})
    return messages

MIN_ANSWER_TOKENS = 350      # 본문 200 + 용어 사전 150 토큰을 최소한 확보 (모자라면 프롬프트를 줄임)
CONTEXT_MARGIN = 300         # 토큰 계산 오차 + 형식 안내문(용어 사전 지시 포함)용 여유분
CHARS_PER_TOKEN = 1.3        # 한국어 글자/토큰 비율(보수적). 모델에게 알려줄 글자 수 계산용

def count_tokens(messages):
    text = "".join(m["content"] for m in messages)
    try:
        count = len(llm.tokenize(text.encode("utf-8"), add_bos=False))
    except Exception:
        count = int(len(text) / 1.2)   # 토크나이저 실패 시 보수적으로 추정
    return count + 12 * len(messages) + 8

MIN_USER_CHARS = 300

def shrink_user_message(content):
    """사용자 메시지를 약 20% 줄입니다. 본문+요청 형식이면 요청은 그대로 두고 본문 뒷부분을 자릅니다."""
    body, request_text = split_question(content)
    if body:
        keep = max(MIN_USER_CHARS // 2, int(len(body) * 0.8))
        if keep >= len(body):
            return content
        return SOURCE_MARK + body[:keep].rstrip() + "\n(…본문이 길어 뒷부분은 생략됨)" + REQUEST_MARK + request_text
    keep = max(MIN_USER_CHARS, int(len(content) * 0.8))
    if keep >= len(content):
        return content
    head = keep * 2 // 3
    return content[:head].rstrip() + "\n(…중략…)\n" + content[-(keep - head):].lstrip()

def _answer_budget(messages):
    return N_CTX - count_tokens(messages) - CONTEXT_MARGIN

def fit_messages(messages):
    """프롬프트가 컨텍스트를 넘지 않게 줄이고, 답변에 쓸 수 있는 토큰 수를 계산합니다.
    줄이는 순서: 오래된 대화 기록 → 참고 자료(뒤쪽) → 사용자 메시지(본문 뒷부분)."""
    messages = [dict(m) for m in messages]
    for _ in range(60):
        if _answer_budget(messages) >= MIN_ANSWER_TOKENS:
            break
        if len(messages) > 2:
            del messages[1]                              # 가장 오래된 대화 기록부터 제거
            while len(messages) > 2 and messages[1]["role"] != "user":
                del messages[1]                          # user/assistant 순서 유지
            continue
        system = messages[0]["content"]
        if len(system) >= 1200:
            messages[0]["content"] = system[:-500].rstrip()   # 참고 자료(끝부분)를 줄임
            continue
        shrunk = shrink_user_message(messages[-1]["content"])
        if shrunk == messages[-1]["content"]:
            break
        messages[-1]["content"] = shrunk
    return messages, max(64, min(ANSWER_MAX_TOKENS, _answer_budget(messages)))

GLOSSARY_RESERVE_TOKENS = 160   # 용어 사전용으로 남겨 둘 토큰
GLOSSARY_MIN_TOKENS = 350       # 답변 가능 토큰이 이보다 적으면 용어 사전을 생략
MAX_GLOSSARY_TERMS = 4
MAX_GLOSSARY_DEF_CHARS = 150
LENGTH_NOTE = "\n\n(답변 길이 제한으로 여기서 마무리합니다. 더 알고 싶은 내용은 이어서 질문해 주세요.)"

_SEP_LINE_RE = re.compile(r"(?m)^[ \t]*-{3,}[ \t]*\n")    # 스트리밍 중 '---' 구분선 감지
_SEP_ANY_RE = re.compile(r"(?m)^[ \t]*-{3,}[ \t]*$")      # 끝부분/대화 기록 정리용
_GLOSS_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*)?\*\*(.+?)\*\*\s*[:：]\s*(.+?)\s*$")
_LENGTH_NOTE_RE = re.compile(r"\n*\(답변 길이 제한으로[^)]*\)\s*$")
_GLOSS_END_RE = re.compile(r"[.!?。다요음함임)]$")

def strip_glossary(text):
    """답변에서 길이 안내문과 '---' 아래의 용어 사전을 떼어 냅니다."""
    text = _LENGTH_NOTE_RE.sub("", text)
    match = _SEP_ANY_RE.search(text)
    if match:
        text = text[:match.start()]
    return text.rstrip()

def parse_glossary(text, complete):
    """'- **용어**: 정의' 줄만 골라 (용어, 정의) 목록으로 만듭니다.
    complete=False(길이 제한으로 잘림)이면 끝까지 쓰이지 않은 마지막 줄은 버립니다."""
    lines = text.splitlines()
    if (not complete and lines and not text.endswith("\n")
            and not _GLOSS_END_RE.search(lines[-1].rstrip())):
        lines = lines[:-1]
    entries, seen = [], set()
    for line in lines:
        match = _GLOSS_LINE_RE.match(line)
        if not match:
            continue
        term = _SPACE_RE.sub(" ", match.group(1)).strip()
        definition = _SPACE_RE.sub(" ", match.group(2)).strip()[:MAX_GLOSSARY_DEF_CHARS]
        key = term.lower()
        if not term or not definition or len(term) > 30 or key in seen:
            continue
        seen.add(key)
        entries.append((term, definition))
        if len(entries) >= MAX_GLOSSARY_TERMS:
            break
    return entries

def format_glossary(entries, last_nl=0, has_body=True):
    """본문 끝에 이미 있는 줄바꿈(last_nl)을 감안해, '---' 앞에 빈 줄이 한 줄만 오게 합니다."""
    prefix = "\n" * max(0, 2 - last_nl) if has_body else ""
    return prefix + "---\n" + "\n".join(f"- **{term}**: {definition}" for term, definition in entries)

def build_format_note(max_tokens, glossary):
    """답변 분량과 용어 사전 형식을 알려 주는 안내문 (프롬프트 맨 끝에 붙임)."""
    if glossary:
        body_chars = int((max_tokens - GLOSSARY_RESERVE_TOKENS) * CHARS_PER_TOKEN)
        return (
            "\n\n[분량·형식]\n"
            f"1. 본문은 {body_chars}자 이내로 쓰고, 반드시 완결된 문장으로 마무리하세요. "
            "단순 키워드만 나열하지 말고 앞뒤 인과관계와 핵심 맥락이 드러나도록 서술하세요.\n"
            "2. 본문이 끝나면 새 줄에 '---'만 쓰고, 그 아래에 본문에서 다룬 핵심 전문 용어 "
            "2~4개를 한 줄에 하나씩 다음 형식으로 적으세요. 정의는 한 문장(60자 이내)으로 쓰세요.\n"
            "- **용어이름**: 정의 내용\n"
            "3. 용어 사전 뒤에는 아무것도 쓰지 마세요."
        )
    body_chars = int(max_tokens * CHARS_PER_TOKEN)
    return (
        "\n\n[분량 제한]\n"
        f"답변은 {body_chars}자 이내로 작성하고, 반드시 완결된 문장으로 마무리하세요. "
        "내용이 길어질 것 같으면 핵심 위주로 줄여서 끝까지 말하세요."
    )

_PARTIAL_SEP_RE = re.compile(r"[ \t]*-{0,3}[ \t]*")

def split_stream_buffer(pending, at_line_start):
    """스트리밍 버퍼를 (바로 내보낼 부분, 보류할 부분)으로 나눕니다.
    '---' 구분선이 완성되기 전에 본문으로 잘못 내보내지 않도록, 줄 끝의 줄바꿈과
    구분선일 수 있는 줄('-', '--', '---')만 잠시 보류하고 나머지는 즉시 내보냅니다."""
    body = pending.rstrip()
    trailing = pending[len(body):]
    if "\n" in trailing:                      # 줄바꿈 뒤에 구분선이 올 수 있으니 줄바꿈은 보류
        return body, trailing
    idx = pending.rfind("\n")
    line = pending[idx + 1:]
    if (idx >= 0 or at_line_start) and line and _PARTIAL_SEP_RE.fullmatch(line):
        return pending[:idx + 1], line        # 구분선의 앞부분일 수 있는 줄만 보류
    return pending, ""

def _count_trailing_newlines(piece, previous):
    """지금까지 내보낸 본문 끝의 연속 줄바꿈 수."""
    if not piece.strip("\n"):
        return previous + len(piece)
    return len(piece) - len(piece.rstrip("\n"))

def generate_answer(messages):
    """본문은 토큰이 나오는 대로 바로 스트리밍하고, '---' 아래 용어 사전은 모아 두었다가
    검증한 뒤 마지막에 내보냅니다.
    출력 형식: 본문 [+ "\n\n---\n- **용어**: 정의" 줄들]. 길이 안내문은 본문이 잘렸을 때만 붙습니다."""
    messages, max_tokens = fit_messages(messages)
    glossary = max_tokens >= GLOSSARY_MIN_TOKENS
    base = messages[0]["content"]
    messages[0]["content"] = base + build_format_note(max_tokens, glossary)
    # 안내문까지 포함한 실제 프롬프트 크기로 답변 토큰을 다시 맞춤
    max_tokens = max(64, min(max_tokens, N_CTX - count_tokens(messages) - 32))
    glossary = glossary and max_tokens >= GLOSSARY_MIN_TOKENS
    messages[0]["content"] = base + build_format_note(max_tokens, glossary)
    logger.info("프롬프트 약 %d토큰, 답변 최대 %d토큰 (컨텍스트 %d, 용어 사전 %s)",
                count_tokens(messages), max_tokens, N_CTX, "포함" if glossary else "생략")
    with LLM_LOCK:
        stream = llm.create_chat_completion(
            messages=messages, stream=True, temperature=0.1,
            max_tokens=max_tokens
        )
        pending, gloss_buf, in_gloss = "", "", False
        finish, emitted, last_char, trail_nl = None, False, "", 0
        for chunk in stream:
            choices = chunk.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            content = choice.get("delta", {}).get("content", "")
            if content:
                if in_gloss:
                    gloss_buf += content
                else:
                    pending += content
                    sep = _SEP_LINE_RE.search(pending)
                    if sep:                                  # 본문 끝, 용어 사전 시작
                        tail = pending[:sep.start()].rstrip()
                        if tail:
                            yield tail
                            emitted, last_char, trail_nl = True, tail[-1], 0
                        in_gloss, gloss_buf, pending = True, pending[sep.end():], ""
                    else:
                        out, pending = split_stream_buffer(
                            pending, at_line_start=(not emitted or last_char == "\n"))
                        if out:                              # 토큰이 나오는 대로 바로 내보냄
                            yield out
                            emitted, last_char = True, out[-1]
                            trail_nl = _count_trailing_newlines(out, trail_nl)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
        if in_gloss:
            entries = parse_glossary(gloss_buf, complete=(finish != "length"))
            if entries:
                yield format_glossary(entries, trail_nl, emitted)
        else:
            match = _SEP_ANY_RE.search(pending)
            if match:                                        # 구분선만 쓰고 끝남: 본문은 완결
                tail = pending[:match.start()].rstrip()
                if tail:
                    yield tail
            else:
                rest = pending.rstrip()
                if rest:
                    yield rest
                if finish == "length":                       # 본문이 잘림: 안내문만 붙이고 사전은 생략
                    yield LENGTH_NOTE

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------- 로그인: 계정 개수 제한 없음, 계정당 동시 접속 1명 ----------------
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
_USERS_CACHE = {"mtime_ns": None, "users": {}}
_USERS_LOCK = Lock()

def load_users(path):
    """users.json을 읽어 {ID: 비밀번호 해시}를 돌려줍니다.
    계정이 1개도 없거나 형식이 틀리면 예외를 발생시킵니다."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)
    except FileNotFoundError:
        raise RuntimeError(f"{path} 파일이 없습니다. 먼저 'python manage_users.py add'로 계정을 만드세요.")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{path} 파일을 읽을 수 없습니다: {exc}")
    entries = raw.get("users") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or len(entries) < 1:
        raise RuntimeError("users.json에는 최소 1개 이상의 계정이 있어야 합니다.")
    users, lowered = {}, set()
    for entry in entries:
        user_id = entry.get("id") if isinstance(entry, dict) else None
        password_hash = entry.get("password_hash") if isinstance(entry, dict) else None
        if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
            raise RuntimeError("계정 ID 형식이 올바르지 않습니다. (영문·숫자·_ . - / 3~32자)")
        if user_id.lower() in lowered:
            raise RuntimeError("중복된 계정 ID가 있습니다. (대소문자만 다른 ID도 같은 것으로 봅니다)")
        if not isinstance(password_hash, str) or not password_hash.startswith(("scrypt:", "pbkdf2:")):
            raise RuntimeError("비밀번호가 해시 형식이 아닙니다. 'python manage_users.py'로 다시 만드세요.")
        lowered.add(user_id.lower())
        users[user_id] = password_hash
    return users

def get_users():
    """users.json 파일이 갱신되었으면 서버 재시작 없이 자동으로 다시 읽어옵니다."""
    try:
        mtime_ns = os.stat(USERS_FILE).st_mtime_ns
    except OSError:
        return _USERS_CACHE["users"]
    with _USERS_LOCK:
        if _USERS_CACHE["mtime_ns"] != mtime_ns:
            _USERS_CACHE["users"] = load_users(USERS_FILE)
            _USERS_CACHE["mtime_ns"] = mtime_ns
        return _USERS_CACHE["users"]

def load_secret_key():
    """세션 서명 키. SECRET_KEY 환경변수가 있으면 그것을, 없으면 파일에 한 번 만들어 두고 계속 씁니다."""
    env_key = os.getenv("SECRET_KEY")
    if env_key:
        return env_key
    try:
        with open(SECRET_KEY_FILE, "rb") as file:
            key = file.read()
        if len(key) >= 32:
            return key
    except FileNotFoundError:
        pass
    key = secrets.token_bytes(32)
    fd = os.open(SECRET_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(key)
    return key

get_users()  # 서버 시작 시 users.json 초기 검증
DUMMY_HASH = generate_password_hash(secrets.token_hex(8))    # 없는 ID로 시도해도 같은 시간이 걸리게(ID 존재 여부 노출 방지)
try:
    if os.name == "posix" and os.stat(USERS_FILE).st_mode & 0o077:
        logger.warning("%s 파일 권한이 넓습니다. 'chmod 600 %s'를 권장합니다.", USERS_FILE, USERS_FILE)
except OSError:
    pass

app.secret_key = load_secret_key()
app.config.update(
    SESSION_COOKIE_NAME="infoscanner_session",
    SESSION_COOKIE_HTTPONLY=True,       # 자바스크립트에서 쿠키를 읽지 못하게 함
    SESSION_COOKIE_SAMESITE="Lax",      # 다른 사이트에서 보낸 POST에는 쿠키가 실리지 않음
    SESSION_COOKIE_SECURE=COOKIE_SECURE,
)

_AUTH_LOCK = Lock()
ACTIVE_SESSIONS = {}   # ID -> {"token": 현재 유효한 로그인 토큰, "last_seen": 마지막 요청 시각}. ID당 동시 접속 1명 유지
_FAILS = {}            # IP -> {"count", "locked_until", "last"}

def current_user():
    """쿠키의 로그인 정보가 서버에 등록된 '현재' 세션과 같으면 ID를 돌려줍니다."""
    user_id, token = session.get("uid"), session.get("token")
    if not isinstance(user_id, str) or not isinstance(token, str):
        return None
    with _AUTH_LOCK:
        entry = ACTIVE_SESSIONS.get(user_id)
        if not entry or not secrets.compare_digest(entry["token"], token):
            return None          # 로그아웃했거나, 같은 ID로 다른 곳에서 새로 로그인함
        now = time.time()
        if SESSION_IDLE_MINUTES > 0 and now - entry["last_seen"] > SESSION_IDLE_MINUTES * 60:
            del ACTIVE_SESSIONS[user_id]
            return None
        entry["last_seen"] = now
    return user_id

def lockout_remaining(ip):
    with _AUTH_LOCK:
        entry = _FAILS.get(ip)
        now = time.time()
        if not entry:
            return 0
        if entry["locked_until"] > now:
            return int(entry["locked_until"] - now) + 1
        if now - entry["last"] > LOGIN_LOCK_SECONDS:
            _FAILS.pop(ip, None)
        return 0

def register_fail(ip):
    with _AUTH_LOCK:
        now = time.time()
        entry = _FAILS.setdefault(ip, {"count": 0, "locked_until": 0, "last": now})
        if now - entry["last"] > LOGIN_LOCK_SECONDS and entry["locked_until"] <= now:
            entry["count"] = 0                       # 오래된 실패 기록은 지움
        entry["count"] += 1
        entry["last"] = now
        if entry["count"] >= LOGIN_MAX_FAILS:
            entry["locked_until"] = now + LOGIN_LOCK_SECONDS
            entry["count"] = 0
        if len(_FAILS) > 1000:                       # 메모리가 무한히 늘지 않게 오래된 항목 정리
            for key in [k for k, v in _FAILS.items() if now - v["last"] > LOGIN_LOCK_SECONDS][:500]:
                _FAILS.pop(key, None)

PUBLIC_ENDPOINTS = {"login", "static"}

@app.before_request
def require_login():
    if request.endpoint in PUBLIC_ENDPOINTS:
        return None
    user_id = current_user()
    if user_id and user_id in get_users():
        g.user_id = user_id
        return None
    if request.path == "/" and request.method == "GET":
        return redirect("/login")
    return jsonify({"error": "로그인이 필요합니다.", "login_required": True}), 401

@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.path in ("/", "/login", "/me"):
        response.headers["Cache-Control"] = "no-store"
    return response

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if current_user():
            return redirect("/")
        return render_template("login.html")
    data = request.get_json(silent=True)         # JSON만 받음: 다른 사이트의 폼으로는 로그인 요청을 보낼 수 없음
    if not isinstance(data, dict):
        return jsonify({"error": "요청 형식이 올바르지 않습니다."}), 400
    user_id = str(data.get("id", "")).strip()
    password = str(data.get("password", ""))
    ip = request.remote_addr or "?"
    wait = lockout_remaining(ip)
    if wait > 0:
        logger.warning("로그인 잠금 중인 IP의 시도: %s", ip)
        return jsonify({"error": f"로그인 시도가 너무 많습니다. {wait}초 뒤에 다시 시도해 주세요.", "retry_after": wait}), 429
    stored_hash = get_users().get(user_id) if len(user_id) <= 64 and len(password) <= 256 else None
    ok = check_password_hash(stored_hash or DUMMY_HASH, password[:256]) and stored_hash is not None
    if not ok:
        register_fail(ip)
        logger.warning("로그인 실패: id=%r ip=%s", user_id[:32], ip)
        return jsonify({"error": "ID 또는 비밀번호가 올바르지 않습니다."}), 401     # 틀린 쪽을 알려 주지 않음
    with _AUTH_LOCK:
        _FAILS.pop(ip, None)
        replaced = user_id in ACTIVE_SESSIONS
        token = secrets.token_urlsafe(32)
        ACTIVE_SESSIONS[user_id] = {"token": token, "last_seen": time.time()}    # 이전 접속은 이 순간 무효가 됨
    session.clear()
    session["uid"], session["token"] = user_id, token
    logger.info("로그인: id=%s ip=%s (이전 접속 대체: %s)", user_id, ip, replaced)
    return jsonify({"ok": True, "id": user_id, "replaced": replaced})

@app.route("/me", methods=["GET"])
def me():
    return jsonify({"id": g.user_id})

@app.route("/logout", methods=["POST"])
def logout():
    with _AUTH_LOCK:
        entry = ACTIVE_SESSIONS.get(g.user_id)
        if entry and secrets.compare_digest(entry["token"], session.get("token", "")):
            del ACTIVE_SESSIONS[g.user_id]
    session.clear()
    return jsonify({"ok": True})


# ---------------- 라우트 ----------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = request.form.to_dict()
    question = data.get("question") or data.get("message") or data.get("prompt") or ""
    level = data.get("level", "일반인")
    history = data.get("history", [])
    file_ids = normalize_file_ids(data.get("file_ids", []))
    if isinstance(question, str) and not question.strip() and file_ids:
        question = DEFAULT_FILE_REQUEST
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "질문을 입력해 주세요.", "received_fields": list(data.keys())}), 400
    if isinstance(history, str):
        try:
            history = json.loads(history)
        except json.JSONDecodeError:
            history = []
    if not isinstance(history, list):
        history = []
    question = question.strip()
    level = str(level).strip() or "일반인"
    user_id = g.user_id      # 스트리밍 도중에는 요청 컨텍스트가 없으므로 미리 꺼내 둠

    def response_stream():
        try:
            # 긴 본문이 붙은 질문에서도 키워드·검색·계산 판단은 '요청 문장'만 가지고 합니다.
            source_text, request_text = split_question(question)
            logger.info("질문 수신: %s (수준: %s, 첨부 %d개)", request_text[:200], level, len(file_ids))
            calculator_result = run_calculation_tool(request_text)

            # 단순 계산은 Gemma를 거치지 않고 도구 결과를 그대로 반환
            if (calculator_result and "error" not in calculator_result
                    and not _EXPLAIN_RE.search(request_text)):
                formatted_result = format_calculation_response(calculator_result)
                if formatted_result:
                    yield formatted_result
                    return

            # 첨부 문서나 본문이 있을 때도 자료의 오류·사실 여부를 검증할 수 있도록 웹 검색(RAG)을 실행함
            need_web = not (calculator_result and not _WEB_NEEDED_RE.search(request_text))
            local_results = search_local_documents(request_text)
            attached_results, notes = search_attached_documents(request_text, file_ids, user_id) if file_ids else ([], [])

            # 기본 질문이 '첨부한 문서를 분석하고 요약해주세요.'처럼 추상적이면, 문서 본문 앞부분을 함께 넘겨 핵심 키워드를 뽑게 함
            search_seed = request_text
            if attached_results and is_summary_request(request_text):
                doc_preview = " ".join(item["text"][:300] for item in attached_results[:2])
                search_seed = f"{request_text}\n{doc_preview}"
            elif source_text and is_summary_request(request_text):
                search_seed = f"{request_text}\n{source_text[:600]}"

            web_future = REQUEST_POOL.submit(retrieve_web_evidence, search_seed) if need_web else None
            web_results = web_future.result() if web_future else []

            logger.info("검색 완료: 웹 %d개, 로컬 %d개, 첨부 %d개",
                        len(web_results), len(local_results), len(attached_results))
            messages = build_answer_messages(
                question, level, web_results, attached_results + local_results, history,
                calculator_result=calculator_result, notes=notes
            )
            yield from generate_answer(messages)
        except Exception:
            logger.exception("응답 생성 실패")
            yield "\n\n[서버 오류] 응답 생성 중 문제가 발생했습니다."

    return Response(
        response_stream(),
        content_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "업로드할 파일이 없습니다."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "파일을 선택해 주세요."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "PDF 또는 TXT 파일만 업로드할 수 있습니다."}), 400
    # secure_filename은 한글을 모두 지워 확장자까지 잃을 수 있으므로, 저장 파일명은 '무작위 ID + 확장자'로 만들고
    # 사용자가 올린 원래 이름은 화면 표시용으로만 보관합니다.
    extension = "." + file.filename.rsplit(".", 1)[1].lower()
    display_name = clean_display_name(file.filename)
    file_id = uuid4().hex
    path = os.path.join(UPLOAD_DIR, f"{g.user_id}_{file_id}{extension}")
    cleanup_uploads()
    try:
        file.save(path)
        if os.path.getsize(path) == 0:
            os.remove(path)
            return jsonify({"error": "빈 파일은 업로드할 수 없습니다."}), 400
        UPLOAD_NAMES[file_id] = display_name
        # 업로드 직후 미리 파싱·인덱싱해 두면 첫 질문이 느려지지 않음
        REQUEST_POOL.submit(_load_doc_chunks, path)
        return jsonify({"message": "파일 업로드가 완료되었습니다.", "filename": display_name, "file_id": file_id})
    except Exception:
        logger.exception("파일 업로드 실패")
        if os.path.exists(path):
            os.remove(path)
        return jsonify({"error": "파일 업로드 중 오류가 발생했습니다."}), 500

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "파일 크기는 15MB 이하여야 합니다."}), 413

if __name__ == "__main__":
    logger.info("공공문서 분석 시스템 시작")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
