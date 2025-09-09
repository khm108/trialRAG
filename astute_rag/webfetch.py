from bs4 import BeautifulSoup
import trafilatura, httpx

def fetch_url_text(url: str, timeout: float = 10.0) -> str:
    try:
        html = httpx.get(url, timeout=timeout, follow_redirects=True,
                         headers={"User-Agent":"Mozilla/5.0"}).text
        extracted = trafilatura.extract(html, favor_recall=True) or ""
        if not extracted:
            extracted = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
        return extracted[:10000]
    except Exception:
        return ""

def summarize_for_question(llm, question: str, doc_text: str, src_tag: str, doc_id: int) -> str:
    prompt = (
        "Summarize the following document into key facts strictly relevant to the question. "
        "Do not invent facts. If nothing relevant, say 'irrelevant'.\n\n"
        f"Question: {question}\n[Document #{doc_id} | source={src_tag}]\n{doc_text}\n\nSummary:"
    )
    out = llm.chat([
        {"role":"system","content":"You summarize to minimal, question-relevant bullet points."},
        {"role":"user","content": prompt}
    ])
    return f"[Doc#{doc_id} | {src_tag}] {out.strip()}"
