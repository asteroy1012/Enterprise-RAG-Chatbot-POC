"""Evaluate the pipeline on evaluation/questions.jsonl.

Metrics:
  - Route accuracy      : did the router pick the expected path?
  - Retrieval hit rate  : (semantic) was the expected source among the retrieved chunks?
  - Answer accuracy     : semantic -> any expected phrase appears in the answer;
                          analytical -> >= 80% of the ground-truth values (from truth_sql,
                          run directly on SQLite) appear in the answer.
  - Latency             : mean and p95 end-to-end seconds.

Run:  python -m evaluation.run_eval
"""
import argparse
import json
import re
import statistics
import time
from contextlib import closing
from pathlib import Path

from src import config
from src.chain import RAGPipeline
from src.sql_tool import connect_readonly

HERE = Path(__file__).resolve().parent
NUM_RE = re.compile(r"(-?\d[\d,]*\.?\d*)\s*(million|mn|thousand|k)?\b", re.I)
MULTIPLIERS = {"million": 1e6, "mn": 1e6, "thousand": 1e3, "k": 1e3}


def numbers_in(text: str) -> list[float]:
    found = []
    for match in NUM_RE.finditer(text):
        try:
            value = float(match.group(1).replace(",", "").rstrip("."))
        except ValueError:
            continue
        found.append(value)
        if match.group(2):
            found.append(value * MULTIPLIERS[match.group(2).lower()])
    return found


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def value_in_answer(expected, answer: str, numbers: list[float]) -> bool:
    if isinstance(expected, (int, float)):
        tolerance = max(abs(expected) * 0.01, 0.06)
        return any(abs(n - expected) <= tolerance for n in numbers)
    text, low = str(expected), answer.lower()
    if text.lower() in low:
        return True
    month = re.fullmatch(r"(\d{4})-(\d{2})", text)          # "2014-03" also matches "March 2014" / "Mar 2014"
    if month:
        name = MONTHS[int(month.group(2)) - 1]
        return month.group(1) in answer and (name.lower() in low or name[:3].lower() in low)
    return False


def score_case(case: dict, answer: str, sources: list[dict] | None) -> dict:
    """Return answer_ok / retrieval_ok / detail for one case. Used for live runs and --rescore."""
    answer = answer.replace("’", "'")     # curly apostrophe -> straight, for phrase matching
    retrieval_ok = None
    # Citations like "[... Stores, rows 67-105]" contain numbers that are not part of the answer
    # (that one once made "20 stores" score as the expected 67), so numbers come from the text only.
    numbers = numbers_in(re.sub(r"\[[^\]]*\]", " ", answer))
    if "truth_sql" in case:
        truth = ground_truth(case["truth_sql"])
        hits = sum(any(value_in_answer(v, answer, numbers) for v in row) for row in truth)
        answer_ok = bool(truth) and hits / len(truth) >= 0.8
        detail = f"{hits}/{len(truth)} truth values found"
    else:
        answer_ok = any(phrase_in_answer(p, answer, numbers) for p in case["expect_any"])
        detail = f"expects any of {case['expect_any']}"
        if case.get("expect_source") and sources is not None:
            retrieval_ok = any(case["expect_source"] in s["citation"] for s in sources)
    return {"answer_ok": answer_ok, "retrieval_ok": retrieval_ok, "detail": detail}


def ground_truth(sql: str) -> list[tuple]:
    """Rows of the truth query. A row counts as found if ANY of its cells is in the answer, so a truth
    query can list alternatives (e.g. business_unit AND vp: '21' or 'Raquel Kaup' both identify a unit)."""
    with closing(connect_readonly()) as conn:
        return conn.execute(sql).fetchall()


PERCENT_RE = re.compile(r"^-?\d+(?:\.\d+)?%$")


def phrase_in_answer(phrase: str, answer: str, numbers: list[float]) -> bool:
    """Case-insensitive phrase match. Percent phrases ("17.9%") also match the same number at different
    precision or sign: "-17.92%" or "a 17.9% decline" both count."""
    if phrase.lower() in answer.lower():
        return True
    if PERCENT_RE.match(phrase):
        target = abs(float(phrase.rstrip("%")))
        return any(abs(abs(n) - target) < 0.051 for n in numbers)
    return False


def load_cases() -> list[dict]:
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]


def rescore(path: Path) -> None:
    """Re-apply the current scoring rules to saved answers, without calling the LLM again."""
    old = {r["question"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    results = []
    for case in load_cases():
        r = old.get(case["question"])
        if r is None:
            continue
        s = score_case(case, r["answer"], None)
        s["retrieval_ok"] = r.get("retrieval_ok")        # sources aren't saved; keep the original verdict
        results.append({**r, **case, **s, "route_ok": r["route"] == case["expected_route"]})
    summarize(results, [r["latency_s"] for r in results], save=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore", type=Path, help="re-score a saved results.json with the current rules")
    args = parser.parse_args()
    if args.rescore:
        return rescore(args.rescore)

    cases = load_cases()
    pipeline = RAGPipeline()
    print(f"LLM: {config.LLM_MODEL} | SQL: {config.SQL_MODEL} | embeddings: {config.EMBED_MODEL}", flush=True)
    results, latencies = [], []

    for i, case in enumerate(cases, 1):
        started = time.perf_counter()
        r = pipeline.answer(case["question"])
        latency = time.perf_counter() - started
        latencies.append(latency)
        s = score_case(case, r["answer"], r["sources"])
        results.append({**case, "answer": r["answer"], "route": r["route"], "sql": r["sql"],
                        "route_ok": r["route"] == case["expected_route"], **s, "latency_s": round(latency, 2)})
        mark = "PASS" if s["answer_ok"] else "FAIL"
        print(f"[{i:2}/{len(cases)}] {mark}  route={r['route']:<10} {latency:5.1f}s  {case['question']}", flush=True)
        if not s["answer_ok"]:
            print(f"        {s['detail']}\n        answer: {r['answer'][:300]!r}", flush=True)
    summarize(results, latencies)


def summarize(results: list[dict], latencies: list[float], save: bool = True) -> None:

    def rate(key: str) -> str:
        values = [x[key] for x in results if x[key] is not None]
        return f"{sum(values)}/{len(values)} ({100 * sum(values) / len(values):.0f}%)" if values else "n/a"

    p95 = sorted(latencies)[max(0, int(round(0.95 * len(latencies))) - 1)]
    print("\n========== Summary ==========")
    print(f"Route accuracy     : {rate('route_ok')}")
    print(f"Retrieval hit rate : {rate('retrieval_ok')}")
    print(f"Answer accuracy    : {rate('answer_ok')}")
    print(f"Latency            : mean {statistics.mean(latencies):.1f}s, p95 {p95:.1f}s")
    by_route = {}
    for x in results:
        by_route.setdefault("analytical" if x["route"] == "analytical" else "semantic", []).append(x["latency_s"])
    print("Latency by route   : " + ", ".join(f"{k} mean {statistics.mean(v):.1f}s (n={len(v)})"
                                              for k, v in sorted(by_route.items())))

    print("\nBy category              answer   retrieval   route")
    for cat in dict.fromkeys(x.get("category", "all") for x in results):
        group = [x for x in results if x.get("category", "all") == cat]
        retr = [x["retrieval_ok"] for x in group if x["retrieval_ok"] is not None]
        print(f"  {cat:<22} {sum(x['answer_ok'] for x in group):>3}/{len(group):<4}"
              f"{(f'{sum(retr)}/{len(retr)}' if retr else '-'):>9}   "
              f"{sum(x['route_ok'] for x in group)}/{len(group)}")

    if save:
        (HERE / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        print(f"\nDetailed results saved to {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
