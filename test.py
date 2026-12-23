import csv
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from ddgs import DDGS
from llama_cpp import Llama

# ---------------- 설정 ----------------
MODEL_PATH = "./gemma-4-E2B-it-Q4_0.gguf"
N_CTX = int(os.getenv("N_CTX", "4096"))
N_THREADS = int(os.getenv("N_THREADS", str(os.cpu_count() or 4)))
N_BATCH = int(os.getenv("N_BATCH", "512"))
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "0"))
ANSWER_MAX_TOKENS = 400

OFFICIAL_DOMAIN_SUFFIXES = (".go.kr", ".gov", ".gov.kr")
SEARCH_TIMEOUT = 6
MAX_RESULTS_PER_QUERY = 4
MAX_EVIDENCE = 3
MAX_EVIDENCE_BODY = 350

# ---------------- RAG 테스트용 질문 15개 ----------------
# - 최신성(2025~2026) / 한국 법령·공공 수치 / 세부 조건 등
#   순수 LLM(학습 시점 한계·파라미터 기억 부족)이 틀리거나 지어내기 쉬운 질문 위주로 구성
TEST_QUESTIONS = [
    # 1. 최신 정책·수치 (5문항)
    {"id": 1, "category": "최신 수치", "question": "2026년 대한민국 최저임금(시급)과 월 환산액(주 40시간 기준)은 얼마인가요?"},
    {"id": 2, "category": "최신 수치", "question": "2026년 기준 중위소득 1인 가구와 4인 가구 금액은 각각 얼마인가요?"},
    {"id": 3, "category": "최신 수치", "question": "2026년 기준 국민연금 보험료율과 소득대체율은 어떻게 되나요?"},
    {"id": 4, "category": "최신 수치", "question": "2026년 직장가입자 건강보험료율과 장기요양보험료율은 얼마인가요?"},
    {"id": 5, "category": "최신 수치", "question": "2026학년도 대학수학능력시험(수능)의 시행 날짜와 영역별 변경 사항이 있나요?"},

    # 2. 한국 법령·조문 (5문항)
    {"id": 6, "category": "법령·조문", "question": "도로교통법 제15조의2(어린이 보호구역 지정 등)의 핵심 내용은 무엇인가요?"},
    {"id": 7, "category": "법령·조문", "question": "개인정보 보호법 제35조에 따른 정보주체의 개인정보 열람 요구 권리와 처리 기한은 며칠인가요?"},
    {"id": 8, "category": "법령·조문", "question": "근로기준법 제60조(연차 유급휴가)에서 1년간 80퍼센트 이상 출근한 근로자에게 주는 휴가 일수는 며칠인가요?"},
    {"id": 9, "category": "법령·조문", "question": "소비자기본법 시행령상 일반 소비자의 청약철회 및 환불 기준을 안내해 주세요."},
    {"id": 10, "category": "법령·조문", "question": "주택임대차보호법상 계약갱신청구권의 행사 기간과 임대료 증액 상한 비율은 얼마인가요?"},

    # 3. 공공제도·사실 검증 (5문항)
    {"id": 11, "category": "공공제도", "question": "청년도약계좌의 가입 연령, 소득 조건, 정부기여금 지급 기준은 무엇인가요?"},
    {"id": 12, "category": "공공제도", "question": "K-패스(대중교통비 환급 지원)의 일반·청년·저소득층별 환급률은 각각 몇 %인가요?"},
    {"id": 13, "category": "공공제도", "question": "부모급여의 만 0세 및 만 1세 월 지급 금액은 각각 얼마인가요?"},
    {"id": 14, "category": "사실 검증", "question": "주민등록증 신규 발급 대상 연령과 발급 신청 기간, 지연 시 과태료 기준은 어떻게 되나요?"},
    {"id": 15, "category": "사실 검증", "question": "여권(일반 전자여권 10년, 58면)의 발급 수수료는 얼마인가요?"},
]


# ---------------- 간단한 유사도·검색 유틸 (app.py와 동일 로직) ----------------
_TOKEN_RE = re.compile(r"[가-힣]+|[a-zA-Z]+|\d+")


def make_vector(text):
    vec = Counter(_TOKEN_RE.findall(str(text).lower()))
    norm = sum(v * v for v in vec.values()) ** 0.5
    return vec, norm


def cosine_vec(va, na, vb, nb):
    if not na or not nb:
        return 0.0
    if len(va) > len(vb):
        va, vb = vb, va
    dot = sum(c * vb[t] for t, c in va.items() if t in vb)
    return dot / (na * nb)


def is_official_domain(url):
    domain = (urlparse(url).hostname or "").lower().rstrip(".")
    return any(domain == s.lstrip(".") or domain.endswith(s) for s in OFFICIAL_DOMAIN_SUFFIXES)


def retrieve_web_evidence(query):
    try:
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            items = list(ddgs.text(query, max_results=MAX_RESULTS_PER_QUERY) or [])
    except Exception as exc:
        print(f"  [웹 검색 실패] {query}: {exc}")
        return []

    qv, qn = make_vector(query)
    scored = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href", "")).strip()
        title = str(item.get("title", "")).strip()
        body = str(item.get("body", "")).strip()
        if not url:
            continue
        dv, dn = make_vector(title + " " + body)
        official = is_official_domain(url)
        score = cosine_vec(qv, qn, dv, dn) + (0.15 if official else 0.0)
        scored.append((score, {
            "title": title,
            "url": url,
            "official": official,
            "body": body[:MAX_EVIDENCE_BODY],
        }))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:MAX_EVIDENCE]]


def format_evidence(evidence_list):
    if not evidence_list:
        return "검색된 근거 자료가 없습니다."
    blocks = []
    for i, item in enumerate(evidence_list, 1):
        blocks.append(
            f"[웹 자료 {i}]\n"
            f"제목: {item['title']}\n"
            f"URL: {item['url']}\n"
            f"공식 도메인: {item['official']}\n"
            f"내용: {item['body']}"
        )
    return "\n\n".join(blocks)


def ask_llm(llm, system_prompt, question):
    t0 = time.time()
    result = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.1,
        max_tokens=ANSWER_MAX_TOKENS,
    )
    elapsed = round(time.time() - t0, 2)
    answer = result["choices"][0]["message"]["content"].strip()
    return answer, elapsed


def main():
    print(f"모델 로딩 중: {MODEL_PATH}")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_threads_batch=N_THREADS,
        n_batch=N_BATCH,
        n_gpu_layers=N_GPU_LAYERS,
        use_mmap=True,
        verbose=False,
    )

    no_rag_system = (
        "당신은 한국 공공문서와 법률을 설명하는 AI입니다. "
        "한국어로 핵심만 간결하고 정확하게 답하세요."
    )

    results = []
    total = len(TEST_QUESTIONS)

    for item in TEST_QUESTIONS:
        qid = item["id"]
        cat = item["category"]
        q = item["question"]
        print(f"\n[{qid}/{total}] ({cat}) {q}")

        # 1) RAG 없음 (순수 LLM)
        ans_no_rag, t_no_rag = ask_llm(llm, no_rag_system, q)
        print(f"  - No-RAG ({t_no_rag}s): {ans_no_rag[:90].replace(chr(10), ' ')}...")

        # 2) RAG 있음 (웹 검색 근거 포함)
        t_search0 = time.time()
        evidence = retrieve_web_evidence(q)
        t_search = round(time.time() - t_search0, 2)
        context = format_evidence(evidence)
        rag_system = (
            "당신은 한국 공공문서와 법률을 설명하는 AI입니다.\n"
            "반드시 아래 제공된 [참고 자료]에 근거하여 한국어로 간결하고 정확하게 답하세요.\n"
            "자료에 없는 사실이나 수치는 절대 지어내지 말고, 근거가 부족하면 불확실하다고 밝히세요.\n\n"
            f"[참고 자료]\n{context}"
        )
        ans_rag, t_rag = ask_llm(llm, rag_system, q)
        sources = " | ".join(e["url"] for e in evidence)
        print(f"  - RAG    (검색 {t_search}s + 생성 {t_rag}s, 근거 {len(evidence)}건): {ans_rag[:90].replace(chr(10), ' ')}...")

        results.append({
            "id": qid,
            "category": cat,
            "question": q,
            "no_rag_answer": ans_no_rag,
            "no_rag_time_sec": t_no_rag,
            "rag_answer": ans_rag,
            "rag_search_time_sec": t_search,
            "rag_gen_time_sec": t_rag,
            "rag_source_count": len(evidence),
            "rag_sources": sources,
            # ↓ 보고서 작성 시 직접 채점할 칸 (O: 정확 / △: 일부 오류 / X: 할루시네이션)
            "no_rag_hallucination": "",
            "rag_hallucination": "",
        })

    # JSON 저장
    json_path = "rag_eval_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # CSV 저장 (엑셀/구글 시트 한글 깨짐 방지용 utf-8-sig)
    csv_path = "rag_eval_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n테스트 완료! 결과가 저장되었습니다: {csv_path}, {json_path}")


if __name__ == "__main__":
    main()
