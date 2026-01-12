from pathlib import Path
import json
import re
import argparse

import fitz
from tqdm import tqdm
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder


# -------------------- PATHS --------------------
BASE_DIR = Path(__file__).parent
PDFS_DIR = BASE_DIR / "data" / "pdfs"
OUT_DIR = BASE_DIR / "work"
OUT_DIR.mkdir(exist_ok=True)

CHUNKS_PATH = OUT_DIR / "chunks.jsonl"
INDEX_PATH = OUT_DIR / "index.faiss"
META_PATH = OUT_DIR / "meta.jsonl"

CHUNKS_V2_PATH = OUT_DIR / "chunks_v2.jsonl"
INDEX_V2_PATH = OUT_DIR / "index_v2.faiss"
META_V2_PATH = OUT_DIR / "meta_v2.jsonl"

# -------------------- MODELS --------------------
# Можно заменить на более сильные модели (но будет медленнее):
# EMB_MODEL = "intfloat/e5-large-v2"
# RERANK_MODEL = "BAAI/bge-reranker-base"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

META_PREVIEW_CHARS = 1500  # важно: было 300, из-за этого часто не видно нужной строки


# -------------------- UTILS --------------------
def norm_text(s: str) -> str:
    s = (s or "")
    s = s.replace("\\n", "\n")
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_year_from_question(q: str, default: int | None = 2022) -> int | None:
    years = re.findall(r"(?:19|20)\d{2}", q or "")
    if not years:
        return default
    return int(years[-1])


def rewrite_query(q: str) -> str:
    ql = (q or "").lower()
    y = extract_year_from_question(q, default=None)
    extras = []

    # лёгкое усиление фин-вопросов без LLM
    if any(w in ql for w in ["revenue", "net income", "total assets", "operating", "cash"]):
        extras.append("financial statement")

    if y:
        extras.append(f"year {y}")

    # можно добавить "in millions" если встречается
    if "in millions" in ql:
        extras.append("in millions")
    if "in thousands" in ql:
        extras.append("in thousands")
    if "in billions" in ql:
        extras.append("in billions")

    return (q + " " + " ".join(extras)).strip()


def year_matches(text: str, year: int) -> bool:
    return str(year) in (text or "")


def extract_numbers(text: str):
    """
    Поддерживает:
    $ 5,865
    5865
    29,599
    (26,501)
    12.34
    """
    s = (text or "").replace("$", " ")
    nums = re.findall(r"\(?\d+(?:,\d{3})+(?:\.\d+)?\)?|\(?\d+(?:\.\d+)?\)?", s)
    out = []
    for raw in nums:
        neg = raw.startswith("(")
        val = raw.strip("()").replace(",", "")
        try:
            x = float(val)
            out.append(-x if neg else x)
        except:
            pass
    return out


def apply_scale(num: float, text: str) -> float:
    t = (text or "").lower()
    if "in thousands" in t:
        return num * 1_000
    if "in millions" in t:
        return num * 1_000_000
    if "in billions" in t:
        return num * 1_000_000_000
    return num


# -------------------- CHUNKING --------------------
def chunk_page_text(text: str, max_chars: int = 1500, overlap: int = 250):
    text = norm_text(text)
    if not text:
        return []

    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    cur = ""

    for p in paras:
        if len(p) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            start = 0
            while start < len(p):
                end = min(len(p), start + max_chars)
                chunks.append(p[start:end])
                if end == len(p):
                    break
                start = max(0, end - overlap)
            continue

        if not cur:
            cur = p
        elif len(cur) + 1 + len(p) <= max_chars:
            cur = cur + "\n" + p
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap and len(cur) > overlap else ""
            cur = (tail + "\n" + p).strip()

    if cur:
        chunks.append(cur)

    return chunks


# -------------------- PDF EXTRACT --------------------
def extract_all_pages():
    pdf_files = sorted(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("PDF не найдены:", PDFS_DIR)
        return

    total_pages = 0
    with CHUNKS_PATH.open("w", encoding="utf-8") as out:
        for pdf in tqdm(pdf_files, desc="PDF files"):
            pdf_sha1 = pdf.stem
            doc = fitz.open(pdf)
            for page_index in range(doc.page_count):
                text = doc.load_page(page_index).get_text("text").strip()
                if not text:
                    continue
                out.write(json.dumps({
                    "pdf_sha1": pdf_sha1,
                    "page_index": page_index,
                    "text": text
                }, ensure_ascii=False) + "\n")
                total_pages += 1

    print(f"Готово. Страниц сохранено: {total_pages}")
    print(f"Файл: {CHUNKS_PATH}")


def build_chunks_v2_from_pages():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError("Сначала сделай --mode extract")

    total_chunks = 0
    with CHUNKS_PATH.open("r", encoding="utf-8") as inp, CHUNKS_V2_PATH.open("w", encoding="utf-8") as out:
        for line in tqdm(inp, desc="Chunking pages"):
            rec = json.loads(line)
            pdf_sha1 = rec["pdf_sha1"]
            page_index = rec["page_index"]
            text = rec.get("text", "")

            page_chunks = chunk_page_text(text, max_chars=1500, overlap=250)
            for chunk_id, ch in enumerate(page_chunks):
                out.write(json.dumps({
                    "pdf_sha1": pdf_sha1,
                    "page_index": page_index,
                    "chunk_id": chunk_id,
                    "text": ch
                }, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(f"chunks_v2 готово. Чанков: {total_chunks}")
    print(f"Файл: {CHUNKS_V2_PATH}")


def load_chunks_v2():
    chunks = []
    with CHUNKS_V2_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            rec["text"] = norm_text(rec.get("text", ""))
            if rec["text"]:
                chunks.append(rec)
    return chunks


# -------------------- INDEXING --------------------
def build_faiss_index_v2(model_name: str = EMB_MODEL, batch_size: int = 32):
    if not CHUNKS_V2_PATH.exists():
        raise FileNotFoundError("Нет chunks_v2.jsonl. Сначала запусти --mode chunk_v2")

    chunks = load_chunks_v2()
    texts = [c["text"] for c in chunks]

    print(f"Всего чанков для индекса v2: {len(texts)}")
    model = SentenceTransformer(model_name)

    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding v2"):
        batch = texts[i:i + batch_size]
        vec = model.encode(batch, normalize_embeddings=True)
        embs.append(vec)

    embs = np.vstack(embs).astype("float32")
    dim = embs.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    faiss.write_index(index, str(INDEX_V2_PATH))
    print("FAISS index v2 saved:", INDEX_V2_PATH)

    with META_V2_PATH.open("w", encoding="utf-8") as out:
        for c in chunks:
            out.write(json.dumps({
                "pdf_sha1": c["pdf_sha1"],
                "page_index": c["page_index"],
                "chunk_id": c["chunk_id"],
                "preview": c["text"][:META_PREVIEW_CHARS],
            }, ensure_ascii=False) + "\n")

    print("META v2 saved:", META_V2_PATH)


def load_meta_v2():
    return [json.loads(line) for line in META_V2_PATH.open("r", encoding="utf-8")]


# -------------------- RETRIEVAL --------------------
def retrieve_v2_faiss_only(query: str, top_k: int = 10):
    index = faiss.read_index(str(INDEX_V2_PATH))
    meta = load_meta_v2()

    model = SentenceTransformer(EMB_MODEL)
    q_vec = model.encode([query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")

    scores, ids = index.search(q_vec, top_k)

    out = []
    for score, idx in zip(scores[0], ids[0]):
        if int(idx) < 0:
            continue
        m = meta[int(idx)]
        out.append({
            "faiss_score": float(score),
            "rerank_score": None,
            "idx": int(idx),
            "pdf_sha1": m["pdf_sha1"],
            "page_index": m["page_index"],
            "chunk_id": m.get("chunk_id"),
            "preview": m.get("preview", "")
        })
    return out


def dedup_by_page(items, max_per_page=1, top_k=10):
    out = []
    cnt = {}
    for x in items:
        key = (x["pdf_sha1"], x["page_index"])
        cnt[key] = cnt.get(key, 0) + 1
        if cnt[key] <= max_per_page:
            out.append(x)
        if len(out) >= top_k:
            break
    return out


def retrieve_v2_rerank(query: str, year: int | None = None, candidates: int = 80, top_k: int = 15):
    """
    1) FAISS candidates
    2) rerank cross-encoder
    3) мягкий фильтр по году: если есть совпадения — оставляем их
    4) dedup по страницам
    """
    index = faiss.read_index(str(INDEX_V2_PATH))
    meta = load_meta_v2()

    embed_model = SentenceTransformer(EMB_MODEL)
    q_vec = embed_model.encode([query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")

    scores, ids = index.search(q_vec, candidates)

    cand = []
    for score, idx in zip(scores[0], ids[0]):
        if int(idx) < 0:
            continue
        m = meta[int(idx)]
        cand.append({
            "faiss_score": float(score),
            "idx": int(idx),
            "pdf_sha1": m["pdf_sha1"],
            "page_index": m["page_index"],
            "chunk_id": m.get("chunk_id"),
            "preview": m.get("preview", "")
        })
    if not cand:
        return []

    reranker = CrossEncoder(RERANK_MODEL)
    pairs = [(query, c["preview"]) for c in cand]
    rr_scores = reranker.predict(pairs)

    for c, s in zip(cand, rr_scores):
        c["rerank_score"] = float(s)

    cand.sort(key=lambda x: x["rerank_score"], reverse=True)

    if year is not None:
        with_year = [c for c in cand if year_matches(c.get("preview", ""), year)]
        if with_year:
            cand = with_year

    cand = dedup_by_page(cand, max_per_page=1, top_k=top_k)
    return cand


def safe_retrieve(question: str, candidates: int = 80, top_k: int = 15):
    q = rewrite_query(question)
    year = extract_year_from_question(question, default=None)
    try:
        return retrieve_v2_rerank(q, year=year, candidates=candidates, top_k=top_k)
    except Exception as e:
        print("⚠️ rerank failed, fallback to faiss-only:", e)
        return retrieve_v2_faiss_only(q, top_k=top_k)


# -------------------- ANSWER EXTRACTION --------------------
FIN_KEYWORDS = [
    # revenue / income
    "total revenue", "revenue",
    "net income", "net loss",
    "operating income", "operating profit", "operating loss",
    "gross profit", "gross margin",

    # balance sheet
    "total assets", "total liabilities",
    "cash and cash equivalents", "cash",

    # cash flow
    "free cash flow", "operating cash flow",

    # EPS / per share
    "earnings per share",
    "basic earnings per share",
    "diluted earnings per share",
    "eps",

    # continuing / attributable
    "income from continuing operations",
    "income attributable",
    "income attributable to shareholders",
    "shareholders",
    "net earnings",
    "net earnings attributable",
    "net income attributable",
]



def pick_anchor(question: str) -> str | None:
    q = (question or "").lower()
    hits = [k for k in FIN_KEYWORDS if k in q]
    if not hits:
        return None
    hits.sort(key=len, reverse=True)
    return hits[0]
def is_max_question(q: str) -> bool:
    ql = (q or "").lower()
    return any(w in ql for w in [
        "highest", "largest", "maximum", "max", "more than"
    ])

def is_min_question(q: str) -> bool:
    ql = (q or "").lower()
    return any(w in ql for w in [
        "lowest", "smallest", "minimum", "min", "less than"
    ])


def extract_number_from_line(line: str):
    nums = extract_numbers(line)
    if not nums:
        return None
    # в таблицах часто нужное справа -> берём последнее число в строке
    return nums[-1]


def extract_number_answer(question: str, chunk_text: str):
    """
    Без угадывания:
    - anchor + год в окне рядом
    - иначе строка anchor
    - иначе строка с годом
    - иначе None
    """
    if not chunk_text:
        return None

    anchor = pick_anchor(question)
    year = extract_year_from_question(question, default=None)

    lines = [l.strip() for l in chunk_text.split("\n") if l.strip()]

    if anchor:
        for i, line in enumerate(lines):
            if anchor in line.lower():
                window = lines[max(0, i-2): i+3]
                if year:
                    for w in window:
                        if str(year) in w:
                            v = extract_number_from_line(w)
                            if v is not None:
                                return apply_scale(v, chunk_text)
                v = extract_number_from_line(line)
                if v is not None:
                    return apply_scale(v, chunk_text)

    if year:
        for line in lines:
            if str(year) in line:
                v = extract_number_from_line(line)
                if v is not None:
                    return apply_scale(v, chunk_text)

    return None


def extract_boolean_answer(text: str, question: str):
    """
    ВАЖНО: не угадываем.
    Только явные yes/no -> иначе None (и дальше станет "N/A").
    """
    t = (text or "").lower()
    if re.search(r"\byes\b", t):
        yn = "yes"
    elif re.search(r"\bno\b", t):
        yn = "no"
    else:
        return None

    q = (question or "").lower()
    wants_tf = ("true" in q) or ("false" in q) or ("return true" in q) or ("return false" in q)
    if wants_tf:
        return True if yn == "yes" else False
    return yn


def build_company_names_from_pages():
    """
    Эвристика: берём наиболее "похожую на имя" строку с первой страницы.
    """
    names = {}
    if not CHUNKS_PATH.exists():
        return names

    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            sha1 = rec["pdf_sha1"]
            if sha1 in names:
                continue
            if rec["page_index"] != 0:
                continue

            text = norm_text(rec.get("text", ""))
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            best = None
            for l in lines[:40]:
                ll = l.lower()
                if "annual report" in ll:
                    continue
                if re.fullmatch(r"(19|20)\d{2}", l):
                    continue
                if len(l) < 4:
                    continue
                if best is None or len(l) > len(best):
                    best = l

            names[sha1] = best if best else sha1

    return names


def answer_names(retrieved, company_names: dict, limit: int = 5):
    out = []
    seen = set()
    for r in retrieved:
        sha = r["pdf_sha1"]
        if sha in seen:
            continue
        seen.add(sha)
        out.append(company_names.get(sha, sha))
        if len(out) >= limit:
            break
    return out


def answer_question(qobj, company_names: dict):
    """
    Главное:
    - если не уверены -> "N/A" и references=[]
    - references только от того чанка, где реально нашли ответ
    """
    question = (
        qobj.get("question")
        or qobj.get("question_text")
        or qobj.get("query")
        or qobj.get("text")
        or ""
    ).strip()

    kind = (qobj.get("kind") or qobj.get("type") or "number").strip().lower()

    retrieved = safe_retrieve(question, candidates=80, top_k=15)

    value = "N/A"
    references = []

    if kind == "boolean":
        for r in retrieved[:10]:
            v = extract_boolean_answer(r.get("preview", ""), question)
            if v is not None:
                value = v
                references = [{"pdf_sha1": r["pdf_sha1"], "page_index": int(r["page_index"])}]
                break

    elif kind == "number":
        for r in retrieved[:12]:
            v = extract_number_answer(question, r.get("preview", ""))
            if v is not None:
                if isinstance(v, float) and abs(v - int(v)) < 1e-9:
                    v = int(v)
                value = v
                references = [{"pdf_sha1": r["pdf_sha1"], "page_index": int(r["page_index"])}]
                break
        # если не нашли число
        meta_map = {(m["pdf_sha1"], m["page_index"], m["chunk_id"]): m["preview"] for m in load_meta_v2()}

        for r in retrieved[:5]:
            ctx = expand_context(r, meta_map)
            v = extract_number_answer(question, ctx)
            if v is not None:
                value = int(v) if v == int(v) else v
                references = [{"pdf_sha1": r["pdf_sha1"], "page_index": int(r["page_index"])}]
                break


    elif kind == "name":

        # стратегия для "highest / lowest"

        if is_max_question(question) or is_min_question(question):

            by_company = {}

            for r in retrieved[:20]:

                num = extract_number_answer(question, r.get("preview", ""))

                if num is None:
                    continue

                sha = r["pdf_sha1"]

                score = r.get("rerank_score", 0.0)

                # сохраняем лучшее число для компании

                if sha not in by_company or score > by_company[sha]["score"]:
                    by_company[sha] = {

                        "value": num,

                        "score": score,

                        "page_index": r["page_index"],

                    }

            if by_company:

                items = [(sha, d["value"]) for sha, d in by_company.items()]

                if is_min_question(question):

                    best_sha, _ = min(items, key=lambda x: x[1])

                else:

                    best_sha, _ = max(items, key=lambda x: x[1])

                value = company_names.get(best_sha, best_sha)

                references = [{

                    "pdf_sha1": best_sha,

                    "page_index": int(by_company[best_sha]["page_index"])

                }]

            else:

                value = "N/A"

                references = []


        else:

            # обычный name-вопрос (без сравнения)

            if retrieved:

                sha = retrieved[0]["pdf_sha1"]

                value = company_names.get(sha, sha)

                references = [{

                    "pdf_sha1": sha,

                    "page_index": int(retrieved[0]["page_index"])

                }]

            else:

                value = "N/A"

                references = []


    elif kind == "names":
        if retrieved:
            value = answer_names(retrieved, company_names, limit=5)
            # refs можно не давать, чтобы не штрафоваться за “лишние”
            references = []

    else:
        value = "N/A"
        references = []

    return {
        "question_text": question,
        "kind": kind,
        "value": value,
        "references": references,
    }


# -------------------- QUESTIONS + SUBMISSION --------------------
def load_questions(path: str):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    if isinstance(data, list):
        return data
    raise ValueError("Не понял формат questions.json")


def build_submission(questions_path: str, email: str, surname: str, version: str, out_path: str = ""):
    questions = load_questions(questions_path)
    company_names = build_company_names_from_pages()

    answers = []
    for q in tqdm(questions, desc="Answering questions"):
        answers.append(answer_question(q, company_names))

    submission_name = f"{surname}_{version}"
    payload = {
        "email": email,
        "submission_name": submission_name,
        "answers": answers
    }

    if not out_path:
        out_path = str(BASE_DIR / f"submission_{submission_name}.json")

    Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved submission:", out_path)


# -------------------- CLI --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=[
        "extract", "chunk_v2", "index_v2",
        "retrieve_debug", "submit",
    ], required=True)

    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--questions", type=str, default=str(BASE_DIR / "data" / "questions.json"))
    ap.add_argument("--email", type=str, required=False)
    ap.add_argument("--surname", type=str, required=False)
    ap.add_argument("--version", type=str, default="v6")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=32)

    args = ap.parse_args()

    if args.mode == "extract":
        extract_all_pages()

    elif args.mode == "chunk_v2":
        build_chunks_v2_from_pages()

    elif args.mode == "index_v2":
        build_faiss_index_v2(batch_size=args.batch_size)

    elif args.mode == "retrieve_debug":
        if not args.query:
            raise ValueError("Нужен --query")
        res = safe_retrieve(args.query, candidates=80, top_k=10)
        for r in res:
            print("\n---")
            print(f"rerank={r.get('rerank_score')} | faiss={r.get('faiss_score')}")
            print(f"{r['pdf_sha1']} | page {r['page_index']} | chunk {r.get('chunk_id')}")
            print(r.get("preview", "")[:800])

    elif args.mode == "submit":
        if not args.email or not args.surname:
            raise ValueError("Для submit нужны --email и --surname")
        build_submission(
            questions_path=args.questions,
            email=args.email,
            surname=args.surname,
            version=args.version,
            out_path=args.out
        )
def expand_context(r, meta_map):
    key = (r["pdf_sha1"], r["page_index"])
    cid = r.get("chunk_id")
    texts = [r.get("preview", "")]

    for d in (-1, 1):
        k = (key[0], key[1], cid + d)
        if k in meta_map:
            texts.append(meta_map[k])

    return "\n".join(texts)


if __name__ == "__main__":
    main()
