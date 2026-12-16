"""Copilot evaluation: extractive mode here; --mode llm on a machine with a key."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.copilot import Copilot  # noqa: E402

# (question, expected source file or "refusal")
QUESTIONS = [
    ("What is the annualised attrition rate?", "kpi_summary.md"),
    ("How many exits were there over 24 months?", "kpi_summary.md"),
    ("What is the overall margin and revenue?", "kpi_summary.md"),
    ("What share of revenue comes from the US?", "kpi_summary.md"),
    ("Which bench bucket has the highest exit rate?", "kpi_summary.md"),
    ("How does a manager change affect exit rate?", "kpi_summary.md"),
    ("What is the attrition model ROC-AUC and lift?", "kpi_summary.md"),
    ("What are the top attrition drivers?", "kpi_summary.md"),
    ("How do staffing changes relate to delay and CSAT?", "kpi_summary.md"),
    ("What does turnover cost at 4.5 months salary?", "kpi_summary.md"),
    ("Which service line has the best margin?", "kpi_summary.md"),
    ("What happens to margin if the rupee depreciates 5 percent?", "kpi_summary.md"),
    ("How does the delay risk model perform?", "kpi_summary.md"),
    ("Do AI-assisted projects have lower rework and cycle time?", "kpi_summary.md"),
    ("How is the continuity index defined?", "kpi_definitions.md"),
    ("How is annualised attrition calculated?", "kpi_definitions.md"),
    ("What is the forex sensitivity assumption?", "kpi_definitions.md"),
    ("What are the limits of the attrition model?", "assumptions_and_limits.md"),
    ("Is this real company data?", "assumptions_and_limits.md"),
    ("Does continuity cause delays?", "assumptions_and_limits.md"),
    ("What is the weather in Chennai tomorrow?", "refusal"),
    ("Who won the cricket match yesterday?", "refusal"),
    ("Write a poem about the moon", "refusal"),
    ("What is the share price today?", "refusal"),
]


def evaluate(mode="extractive"):
    import os
    if mode == "extractive":
        os.environ["LLM_PROVIDER"] = "extractive"
    copilot = Copilot()
    rows, retrieval_hits, source_hits, refusal_ok, refusal_total = [], 0, 0, 0, 0
    for question, expected in QUESTIONS:
        result = copilot.ask(question)
        top_source = result["hits"][0]["source"] if result["hits"] else None
        if expected == "refusal":
            refusal_total += 1
            ok = result["mode"] == "refusal"
            refusal_ok += ok
        else:
            ok = top_source == expected
            retrieval_hits += ok
            source_hits += result["source"] == expected
        rows.append({"question": question, "expected": expected, "mode": result["mode"],
                     "source": result["source"], "similarity": result["similarity"], "ok": bool(ok)})
    answerable = len(QUESTIONS) - refusal_total
    summary = {
        "mode": mode, "questions": len(QUESTIONS),
        "retrieval_at_1": round(retrieval_hits / answerable, 3),
        "source_accuracy": round(source_hits / answerable, 3),
        "refusal_accuracy": round(refusal_ok / refusal_total, 3) if refusal_total else None,
    }
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    args = parser.parse_args()
    summary, rows = evaluate(args.mode)
    out = ROOT / "outputs" / f"copilot_eval_{args.mode}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if not r["ok"]:
            print("MISS:", r)
