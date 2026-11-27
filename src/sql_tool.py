"""Text-to-SQL over the SQLite copy of the spreadsheets (the analytical path).

Safety (defence in depth):
  1. The database is opened READ-ONLY (SQLite mode=ro), so writes are impossible.
  2. The generated SQL must be a single SELECT / WITH statement.
  3. A keyword blocklist rejects anything that tries to modify data or the schema.
If a query fails, the error is sent back to the LLM once so it can correct itself.
"""
import re
import sqlite3
from contextlib import closing

from src import config, prompts

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|grant|replace\s+into)\b", re.I)


def connect_readonly() -> sqlite3.Connection:
    if not config.SQLITE_PATH.exists():
        raise FileNotFoundError("SQLite database not found. Run `python -m src.ingest` first.")
    return sqlite3.connect(f"{config.SQLITE_PATH.resolve().as_uri()}?mode=ro", uri=True)


def get_schema(max_distinct: int = 25) -> str:   # 25: categories (15) and districts (9) must be listed
    """Describe every table: columns, types, and the allowed values of low-cardinality text columns."""
    parts = []
    with closing(connect_readonly()) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for table in tables:
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            lines = []
            for _cid, name, col_type, *_ in conn.execute(f'PRAGMA table_info("{table}")'):
                line = f"  {name} {col_type or 'TEXT'}"
                if (col_type or "TEXT").upper() == "TEXT":
                    values = [r[0] for r in conn.execute(
                        f'SELECT DISTINCT "{name}" FROM "{table}" LIMIT {max_distinct + 1}')]
                    if len(values) <= max_distinct:
                        line += "  -- values: " + ", ".join(repr(v) for v in values)
                note = config.COLUMN_NOTES.get(f"{table}.{name}")
                if note:
                    line += f"  -- NOTE: {note}"
                lines.append(line)
            parts.append(f"TABLE {table} ({row_count} rows)\n" + "\n".join(lines))
    return "\n\n".join(parts)


_VALUE_INDEX: list[tuple[str, str, str]] | None = None   # (value, table, column)


def value_index(max_distinct: int = 2000) -> list[tuple[str, str, str]]:
    """Distinct text values of every text column (store names, VPs, accounts...), built once.
    Long columns aren't listed in the schema, so without this the model guesses names."""
    global _VALUE_INDEX
    if _VALUE_INDEX is None:
        _VALUE_INDEX = []
        with closing(connect_readonly()) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                for _cid, col, col_type, *_ in conn.execute(f'PRAGMA table_info("{table}")'):
                    if (col_type or "TEXT").upper() != "TEXT":
                        continue
                    values = [r[0] for r in conn.execute(
                        f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT {max_distinct + 1}')]
                    if len(values) <= max_distinct:
                        _VALUE_INDEX += [(str(v), table, col) for v in values if len(str(v)) >= 4]
    return _VALUE_INDEX


# Words too common to identify a value on their own ("fashions" is in 37 store names).
GENERIC_WORDS = {"fashions", "direct", "lindseys", "district", "store", "stores", "region", "sales", "total",
                 "opportunity", "group", "north", "south", "east", "west", "central", "small", "medium",
                 "large", "strategic", "new", "same"}


def value_hints(question: str, max_partial: int = 6) -> str:
    """Database values mentioned in the question ("schema linking").
    1) Exact: the whole value appears ('Charleston Fashions Direct'). Longest matches win.
    2) Partial: people shorten names ("altoona fashions"), so a value also matches when its first,
       distinctive word appears in the question ('altoona' -> 'Altoona Fashions Direct', 'Altoona, PA')."""
    q = question.lower()
    tokens = [re.sub(r"'s$", "", w) for w in re.findall(r"[a-z0-9][a-z0-9'.-]*", q)]   # "raquel's" -> "raquel"
    words = set(tokens)
    bigrams = {" ".join(p) for p in zip(tokens, tokens[1:])}
    exact: dict[str, list[str]] = {}
    for value, table, col in sorted(value_index(), key=lambda x: -len(x[0])):
        v = value.lower()
        if re.search(rf"(?<![\w]){re.escape(v)}(?![\w])", q) and not any(v in f.lower() for f in exact if f != value):
            exact.setdefault(value, []).append(f"{table}.{col}")

    covered = " ".join(exact).lower()
    partial: dict[str, list[str]] = {}
    for value, table, col in value_index():
        if value in exact:
            continue
        vt = re.findall(r"[a-z0-9][a-z0-9'.-]*", value.lower())
        if not vt or vt[0] in GENERIC_WORDS or vt[0].isdigit() or vt[0] in covered:
            continue
        one_word = vt[0] in words and len(vt[0]) >= 4                    # "altoona" -> Altoona Fashions Direct
        two_words = len(vt) > 1 and f"{vt[0]} {vt[1]}" in bigrams       # "bel air" -> Bel Air Fashions Direct
        if one_word or two_words:
            partial.setdefault(value, []).append(f"{table}.{col}")
    if len(partial) > max_partial * 3:   # a vague word matched too much: hints would only confuse
        partial = {}

    lines = [f"- '{v}' is a value of {', '.join(cols)}" for v, cols in exact.items()]
    lines += [f"- '{v}' is a value of {', '.join(cols)} (likely meant by a shortened name in the question)"
              for v, cols in list(partial.items())[:max_partial * 3]]
    return "\n".join(lines)


def extract_sql(text: str) -> str:
    """Pull the SQL out of the model's reply (handles ```sql fences and leading chatter)."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    sql = (fenced.group(1) if fenced else text).strip()
    start = re.search(r"\bwith\s+\w+\s+as\s*\(|\bselect\b", sql, re.I)  # a CTE or a plain SELECT
    if start:
        sql = sql[start.start():]
    return sql.strip().rstrip(";").strip()


def validate_sql(sql: str) -> None:
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in sql:
        raise ValueError("Only a single SQL statement is allowed.")
    if FORBIDDEN.search(sql):
        raise ValueError("Query contains a forbidden keyword.")


AGGREGATE_RE = re.compile(r"\b(sum|avg|count|min|max|total|group_concat)\s*\(", re.I)
SQL_WORDS = {"case", "when", "then", "else", "end", "and", "or", "not", "null", "is", "in", "like", "between",
             "as", "distinct", "cast", "real", "integer", "text", "asc", "desc"}


def split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, current = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            parts.append(current); current = ""
        else:
            current += ch
    return parts + [current]


def check_grouping(sql: str) -> None:
    """Reject 'SELECT x, SUM(y) ... GROUP BY z' where x is neither grouped nor aggregated.
    SQLite silently returns an arbitrary row's x for such columns, so the result LOOKS right but isn't
    (e.g. one month's sales shown as a quarter's). Checks simple single-level queries only."""
    s = re.sub(r"\s+", " ", sql)
    if re.match(r"\s*with\b", s, re.I) or re.search(r"\(\s*select\b", s, re.I):
        return
    select = re.search(r"^\s*select\s+(?:distinct\s+)?(.*?)\s+from\s", s, re.I)
    group = re.search(r"\sgroup by\s+(.*?)(?:\shaving\s|\sorder by\s|\slimit\s|$)", s, re.I)
    if not select or not group:
        return
    grouped = {g.strip().strip('"').split(".")[-1].strip('"').lower() for g in split_top_level(group.group(1))}
    for expr in split_top_level(select.group(1)):
        alias = re.search(r'\s+as\s+"?([\w ]+?)"?\s*$', expr, re.I)
        body = expr[:alias.start()] if alias else expr
        if AGGREGATE_RE.search(body) or (alias and alias.group(1).lower() in grouped):
            continue
        body = re.sub(r"'[^']*'", "", body)                                   # drop string literals
        idents = [a or b for a, b in re.findall(r'"([^"]+)"|\b([A-Za-z_]\w*)\b(?!\s*\()', body)]
        loose = [i for i in idents if i.split(".")[-1].lower() not in grouped | SQL_WORDS]
        if loose:
            raise ValueError(f"Column(s) {', '.join(sorted(set(loose)))} are selected but neither in GROUP BY nor "
                             "inside SUM/AVG/COUNT/MIN/MAX. Wrap them in an aggregate (e.g. SUM(sales_ty)) or "
                             "add them to GROUP BY.")


def run_sql(sql: str) -> tuple[list[str], list[tuple]]:
    validate_sql(sql)
    check_grouping(sql)
    with closing(connect_readonly()) as conn:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(config.SQL_MAX_ROWS)
    return columns, rows


def rows_to_markdown(columns: list[str], rows: list[tuple], max_rows: int = config.SQL_ROWS_TO_LLM) -> str:
    if not rows:
        return "(no rows)"
    def cell(v):
        return f"{v:,}" if isinstance(v, int) else (f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows not shown)")
    return "\n".join(lines)


def implausible_values(columns: list[str], rows: list[tuple]) -> list[str]:
    """Numbers that can't be true for their metric (config.PLAUSIBLE_RANGES), e.g. a 1,325% turnover.
    Matched on the result column's name, so it works whatever the query looked like."""
    issues = []
    for i, col in enumerate(columns):
        name = col.lower()
        rule = next((r for r in config.PLAUSIBLE_RANGES if re.search(r[0], name)), None)
        if rule is None:
            continue
        _, low, high = rule
        for row in rows:
            v = row[i]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (
                    (low is not None and v < low) or (high is not None and v > high)):
                bounds = f"between {low} and {high}" if high is not None else f"at least {low}"
                issues.append(f"{col} = {v:,.2f} is impossible (must be {bounds})")
                break                                           # one example per column is enough
    return issues


def is_empty_result(rows: list[tuple]) -> bool:
    """No rows, or only rows whose values are NULL apart from text labels: an aggregate over zero
    matching rows returns SUM(...) = NULL, e.g. ('Q1', None, None)."""
    return not rows or all(any(v is None for v in r) and all(v is None or isinstance(v, str) for v in r)
                           for r in rows)


def generate_and_run(question: str, llm, schema: str, attempts: int = 2) -> dict:
    """Ask the LLM for SQL, run it, and retry once with feedback if it fails OR returns nothing.
    An empty result for a question about data we hold usually means a wrong filter (a guessed district,
    a misspelled name), so it gets the same second chance as an error."""
    messages = prompts.sql_messages(question, schema, value_hints(question))
    sql, error, fallback = "", None, None
    for attempt in range(attempts):
        reply = llm.invoke(messages).content
        sql = extract_sql(reply)
        try:
            columns, rows = run_sql(sql)
        except Exception as exc:  # bad SQL, forbidden keyword, unknown column, ungrouped column...
            error = str(exc)
            feedback = f"That query failed with error: {error}"
        else:
            result = {"sql": sql, "columns": columns, "rows": rows, "error": None, "warnings": []}
            issues = implausible_values(columns, rows)
            if not is_empty_result(rows) and not issues:
                return result
            if issues:
                result["warnings"] = issues
                feedback = ("That query returned impossible values: " + "; ".join(issues) + ". The formula is "
                            "wrong. Use the business metric definitions exactly (e.g. for a whole company or "
                            "region, first SUM each month across units, then apply the turnover formula).")
            else:
                feedback = ("That query returned no rows. Check every WHERE condition: use exact values from the "
                            "schema, and remove any filter the question did not ask for.")
            fallback = result
            if attempt == attempts - 1:
                return result
        messages = messages + [("assistant", reply),
                               ("human", f"{feedback}\nReturn a corrected SQLite SELECT query only.")]
    return fallback or {"sql": sql, "columns": [], "rows": [], "error": error, "warnings": []}
