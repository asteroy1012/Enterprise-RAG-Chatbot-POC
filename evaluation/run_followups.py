"""Test conversation memory: are follow-up questions rewritten into the right standalone question?

Each case in followups.jsonl is a conversation. All turns run through the full pipeline (so the
history contains real answers), and the LAST turn's rewritten question is checked:
  must     : list of groups; at least one phrase from EVERY group must appear (case-insensitive)
  must_not : phrases that must NOT appear (e.g. the user's metric replaced by another)

Run:  python -m evaluation.run_followups
"""
import json
from pathlib import Path

from src.chain import RAGPipeline

HERE = Path(__file__).resolve().parent


def check(rewrite: str, case: dict) -> list[str]:
    low = rewrite.lower()
    problems = [f"missing one of {g}" for g in case.get("must", []) if not any(p.lower() in low for p in g)]
    problems += [f"contains '{p}'" for p in case.get("must_not", []) if p.lower() in low]
    return problems


def main() -> None:
    cases = [json.loads(l) for l in (HERE / "followups.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pipeline = RAGPipeline()
    passed = 0
    for case in cases:
        history, r = [], None
        for q in case["turns"]:
            r = pipeline.answer(q, history)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"]}]
        problems = check(r["standalone_question"], case)
        passed += not problems
        print(f"{'PASS' if not problems else 'FAIL'}  {case['name']}\n"
              f"      asked:     {case['turns'][-1]}\n"
              f"      rewritten: {r['standalone_question']}\n"
              f"      answer:    {r['answer'][:160]!r}" + (f"\n      problems:  {problems}" if problems else ""),
              flush=True)
    print(f"\nFollow-up rewrites correct: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
