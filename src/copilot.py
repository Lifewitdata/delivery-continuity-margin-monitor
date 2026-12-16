"""Grounded AI copilot.

Retrieval over KPI definition docs + computed KPI summary. Deterministic
analytics compute every number; the LLM only explains retrieved context.
Gemini primary, Groq alternative, labelled extractive fallback.
Keys come only from environment variables — never from code or chat.
"""
import os
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = ("I cannot answer that from this project's KPI data. "
           "Ask about attrition, continuity, utilisation, margin, revenue concentration, "
           "forex sensitivity or AI service-line delivery.")
SIM_THRESHOLD = 0.10
def _load_env_file():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


_load_env_file()

def load_corpus():
    docs = []
    for folder in [ROOT / "docs", ROOT / "data"]:
        for path in sorted(folder.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            for chunk in re.split(r"\n(?=## )", text):
                chunk = chunk.strip()
                if len(chunk) > 60:
                    docs.append({"source": path.name, "text": chunk})
    return docs


class Copilot:
    def __init__(self, docs=None):
        self.docs = docs if docs is not None else load_corpus()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in self.docs])

    def retrieve(self, question, top_k=3):
        q = self.vectorizer.transform([question])
        sims = cosine_similarity(q, self.matrix)[0].astype(float)
        # Value questions prefer computed KPI summary; definition questions do not.
        if not re.search(r"defin|calculat|assumption|limit|formula", question.lower()):
            for i, doc in enumerate(self.docs):
                if doc["source"] == "kpi_summary.md":
                    sims[i] *= 1.35
        order = np.argsort(-sims)[:top_k]
        return [{"source": self.docs[i]["source"], "text": self.docs[i]["text"],
                 "similarity": round(float(sims[i]), 3)} for i in order]

    def provider(self):
        choice = os.getenv("LLM_PROVIDER", "").strip().lower()
        if choice in {"gemini", "groq", "extractive"}:
            return choice
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        return "extractive"

    def _llm_answer(self, question, hits):
        provider = self.provider()
        context = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)
        prompt = (
            "You are a delivery analytics copilot. Answer ONLY from the context below. "
            "Every number must appear in the context exactly as written; never invent, "
            "round differently, or estimate numbers. Cite sources like [Source: file.md]. "
            "If the context does not answer the question, say so plainly. "
            "Keep it short and practical.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}")
        if provider == "gemini":
            from google import genai  # optional dependency
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            return resp.text.strip()
        if provider == "groq":
            import requests
            for model in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
                r = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
                    json={"model": model,
                          "messages": [{"role": "user", "content": prompt}]}, timeout=60)
                if r.status_code == 404 and model == "openai/gpt-oss-20b":
                    continue  # documented fallback only on model-not-found
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            raise RuntimeError("Groq model not found")
        raise RuntimeError("no LLM provider configured")

    def ask(self, question):
        if re.search(r"share price|stock price|weather|cricket|poem|movie|recipe|horoscope",
                     question.lower()):
            return {"answer": REFUSAL, "mode": "refusal", "source": None,
                    "similarity": 0.0, "hits": []}
        hits = self.retrieve(question)
        best = hits[0]["similarity"] if hits else 0.0
        if best < SIM_THRESHOLD:
            return {"answer": REFUSAL, "mode": "refusal", "source": None,
                    "similarity": best, "hits": hits}
        provider = self.provider()
        if provider != "extractive":
            try:
                answer = self._llm_answer(question, hits)
                return {"answer": answer, "mode": provider,
                        "source": hits[0]["source"], "similarity": best, "hits": hits}
            except Exception:
                pass  # labelled extractive fallback below
        top = hits[0]
        body = re.sub(r"^##.*$", "", top["text"], flags=re.M).strip()
        answer = f"{body}\n\n[Source: {top['source']}]"
        return {"answer": answer, "mode": "extractive (no LLM key or LLM unavailable)",
                "source": top["source"], "similarity": best, "hits": hits}


def weekly_brief(kpis, risk_counts, copilot=None, use_llm=False):
    """Template brief with computed numbers injected. Optional LLM rewrite is
    accepted only if every number survives unchanged; otherwise template wins."""
    text = (
        "Weekly delivery risk brief (synthetic data)\n"
        f"- Annualised attrition is {kpis['annualised_attrition_pct']}% across "
        f"{kpis['employees_start']} employees; {risk_counts['high_attrition_risk']} employees "
        "are in the top attrition-risk decile for the next 6 months.\n"
        f"- Average continuity index is {kpis['avg_continuity_index']} and average CSAT is "
        f"{kpis['avg_csat']}; {risk_counts['high_delay_risk']} projects are flagged for "
        "delay risk next quarter.\n"
        f"- Overall margin is {kpis['overall_margin_pct']}% on revenue of "
        f"Rs {kpis['revenue_cr_24m']} crore over 24 months; US revenue share is "
        f"{kpis['us_revenue_share_pct']}%, so forex moves matter.\n"
        f"- Average utilisation is {kpis['avg_utilisation_pct']}%. "
        "Action: review bench-heavy teams, stabilise staffing on flagged projects, "
        "and check margin leak by service line before adding headcount."
    )
    if use_llm and copilot is not None and copilot.provider() != "extractive":
        try:
            rewritten = copilot._llm_answer(
                "Rewrite this brief in a manager-ready tone. Keep every number exactly "
                f"as written, add no new numbers:\n{text}",
                [{"source": "weekly_brief_template", "text": text, "similarity": 1.0}])
            numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
            if numbers.issubset(set(re.findall(r"\d+(?:\.\d+)?", rewritten))):
                return rewritten, copilot.provider()
        except Exception:
            pass
    return text, "template (deterministic)"
