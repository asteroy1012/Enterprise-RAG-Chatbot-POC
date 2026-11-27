"""Query router: decides between the SEMANTIC path (vector retrieval) and the
ANALYTICAL path (text-to-SQL). Uses the LLM, with a keyword rule as fallback."""
import re

from src import prompts

ANALYTICAL_HINTS = re.compile(
    r"\b(average|avg|mean|median|total|sum|count|how many|top \d+|top|bottom|highest|lowest|most|least|"
    r"rank|ranking|compare|comparison|trend|growth|max|maximum|min|minimum|distribution|per region|"
    r"by region|by department|by quarter|each region|each department)\b", re.I)


def keyword_route(question: str) -> str:
    return "analytical" if ANALYTICAL_HINTS.search(question) else "semantic"


def route(question: str, llm) -> tuple[str, str]:
    """Return (route, method) where route is 'semantic' or 'analytical'."""
    try:
        reply = llm.invoke(prompts.router_messages(question)).content.upper()
    except Exception:
        return keyword_route(question), "keywords (LLM unavailable)"
    if "ANALYTICAL" in reply:
        return "analytical", "llm"
    if "SEMANTIC" in reply:
        return "semantic", "llm"
    return keyword_route(question), "keywords"
