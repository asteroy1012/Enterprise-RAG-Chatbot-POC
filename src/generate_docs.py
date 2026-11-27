"""Generate the document side of the corpus: realistic internal documents for a fictional company,
"Meridian Retail Group", grounded in the real numbers of the prepared workbooks.

Every figure quoted in a document is computed from data/raw/*.xlsx at generation time, so the
semantic path (documents) and the analytical path (SQL) always agree. The corpus deliberately
contains the things that make enterprise retrieval hard:
  - near-duplicates   (Q1 vs Q2 vs Q3 reviews, 2013 vs 2014 workforce reports)
  - versions          (FY2013 vs FY2014 incentive plan with different tiers)
  - distractors       (training/ops docs full of "sales", "targets", "markdown" but no answers)
  - cross-document facts (policy thresholds in one doc, the numbers that trigger them in the data)
  - mixed formats     (Markdown, Word, PDF)

All people/companies are from the Microsoft/obviEnce sample data or invented; the company is fictional.

Run:  python -m src.generate_docs   (after python -m src.prepare_data)
"""
import pandas as pd
from docx import Document as Docx
from fpdf import FPDF

from src import config

R = config.RAW_DIR
OUT = config.RAW_DIR
FICTION_NOTE = ("Fictional company document generated for a RAG proof of concept. Figures come from "
                "Microsoft Power BI sample data (c) obviEnce LLC.")


# ================================================================= renderers
# A document is a list of blocks: ("h1"|"h2"|"p", text) | ("ul", [items]) | ("table", (header, rows))
def money(x: float) -> str:
    return f"${x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


def to_markdown(blocks) -> str:
    out = []
    for kind, val in blocks:
        if kind == "h1":
            out.append(f"# {val}\n")
        elif kind == "h2":
            out.append(f"## {val}\n")
        elif kind == "p":
            out.append(f"{val}\n")
        elif kind == "ul":
            out.append("\n".join(f"- {v}" for v in val) + "\n")
        elif kind == "table":
            header, rows = val
            out.append("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
            out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
            out.append("")
    return "\n".join(out) + f"\n---\n*{FICTION_NOTE}*\n"


def to_docx(blocks, path) -> None:
    d = Docx()
    for kind, val in blocks:
        if kind == "h1":
            d.add_heading(val, level=1)
        elif kind == "h2":
            d.add_heading(val, level=2)
        elif kind == "p":
            d.add_paragraph(val)
        elif kind == "ul":
            for v in val:
                d.add_paragraph(v, style="List Bullet")
        elif kind == "table":
            header, rows = val
            t = d.add_table(rows=1, cols=len(header))
            t.style = "Light Grid Accent 1"
            for cell, h in zip(t.rows[0].cells, header):
                cell.text = h
            for r in rows:
                for cell, v in zip(t.add_row().cells, r):
                    cell.text = str(v)
    d.add_paragraph(FICTION_NOTE).italic = True
    d.save(path)


def ascii_safe(s: str) -> str:
    """fpdf2's built-in fonts are Latin-1 only."""
    for a, b in {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
                 "≤": "<=", "≥": ">=", "→": "->", "×": "x"}.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def to_pdf(blocks, path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin
    for kind, val in blocks:
        if kind == "h1":
            pdf.set_font("Helvetica", "B", 16); pdf.multi_cell(width, 9, ascii_safe(val)); pdf.ln(2)
        elif kind == "h2":
            pdf.ln(2); pdf.set_font("Helvetica", "B", 12.5); pdf.multi_cell(width, 7, ascii_safe(val)); pdf.ln(1)
        elif kind == "p":
            pdf.set_font("Helvetica", "", 10.5); pdf.multi_cell(width, 5.5, ascii_safe(val)); pdf.ln(2)
        elif kind == "ul":
            pdf.set_font("Helvetica", "", 10.5)
            for v in val:
                pdf.multi_cell(width, 5.5, ascii_safe(f"  - {v}"))
            pdf.ln(2)
        elif kind == "table":
            header, rows = val
            pdf.set_font("Helvetica", "", 8.5)
            with pdf.table(width=width, text_align="LEFT", line_height=5) as t:
                for r in [header, *rows]:
                    row = t.row()
                    for c in r:
                        row.cell(ascii_safe(str(c)))
            pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8); pdf.multi_cell(width, 4.5, ascii_safe(FICTION_NOTE))
    pdf.output(str(path))


def save(name: str, blocks) -> None:
    path = OUT / name
    if name.endswith(".md"):
        path.write_text(to_markdown(blocks), encoding="utf-8")
    elif name.endswith(".docx"):
        to_docx(blocks, path)
    elif name.endswith(".pdf"):
        to_pdf(blocks, path)
    print(f"  {name}")


# ================================================================= data
def load():
    m = pd.read_excel(R / "retail_performance.xlsx", sheet_name="Monthly_Store_Sales")
    m["quarter"] = "Q" + pd.PeriodIndex(m["month"], freq="M").quarter.astype(str)
    cat = pd.read_excel(R / "retail_performance.xlsx", sheet_name="District_Category_Sales")
    w = pd.read_excel(R / "workforce.xlsx", sheet_name="Monthly_Workforce")
    w["year"] = w["month"].str[:4].astype(int)
    o = pd.read_excel(R / "sales_pipeline.xlsx", sheet_name="Opportunities")
    return m, cat, w, o


def retail_summary(df: pd.DataFrame, keys) -> pd.DataFrame:
    g = df.groupby(keys)[["sales_ty", "sales_ly", "gross_margin_ty", "markdown_sales_ty"]].sum()
    g["vs_ly"] = (g.sales_ty / g.sales_ly - 1) * 100
    g["gm_pct"] = g.gross_margin_ty / g.sales_ty * 100
    g["md_pct"] = g.markdown_sales_ty / g.sales_ty * 100
    return g


def workforce_summary(w: pd.DataFrame, year: int, keys) -> pd.DataFrame:
    # Sum business units per month first, then average over months; averaging BU-month rows directly
    # would give the average *per BU*, not the group's headcount.
    cols = ["active_headcount", "new_hires", "separations", "voluntary_separations", "bad_hires"]
    y = w[w.year == year].groupby(keys + ["month"], as_index=False)[cols].sum()
    g = y.groupby(keys).agg(avg_headcount=("active_headcount", "mean"), hires=("new_hires", "sum"),
                            separations=("separations", "sum"), voluntary=("voluntary_separations", "sum"),
                            bad_hires=("bad_hires", "sum"))
    # Annual turnover = separations / average monthly headcount; bad-hire rate = bad hires / hires
    g["turnover"] = g.separations / g.avg_headcount * 100
    g["bad_hire_rate"] = g.bad_hires / g.hires.where(g.hires > 0) * 100
    g["voluntary_share"] = g.voluntary / g.separations.where(g.separations > 0) * 100
    return g


# ================================================================= company-wide
def company_docs(m, w, o):
    d = retail_summary(m, ["district", "district_manager"]).reset_index()
    stores = pd.read_excel(R / "retail_performance.xlsx", sheet_name="Stores")   # store master, not sales rows
    n_fd, n_li = (stores.chain == "Fashions Direct").sum(), (stores.chain == "Lindseys").sum()
    save("company_overview.md", [
        ("h1", "Meridian Retail Group - Company Overview"),
        ("p", "Meridian Retail Group operates two apparel and home retail chains in the eastern and "
              "southeastern United States, a corporate and field workforce organised into business units "
              "and regions, and a B2B wholesale division that sells product lines to business accounts."),
        ("h2", "Retail chains"),
        ("p", f"Fashions Direct (FD) runs {n_fd} stores in four districts; "
              f"Lindseys (LI) runs {n_li} stores in five districts. "
              "Each district is led by a District Manager (DM) who reports to the VP of Retail Operations."),
        ("table", (["District", "District Manager"], [[r.district, r.district_manager] for r in d.itertuples()])),
        ("h2", "Workforce organisation"),
        ("p", f"The workforce is organised into {w.business_unit.nunique()} business units (BUs) across seven "
              "regions: North, Midwest, Northwest, East, Central, South and West. Each BU is led by a Vice "
              "President who owns headcount, hiring quality and retention for that unit."),
        ("h2", "B2B wholesale division"),
        ("p", f"The wholesale division manages {len(o)} open opportunities across three sales regions "
              "(East, Central, West) and three account segments (Strategic, Large, Small & Medium). Most "
              "deals involve a channel partner. Pipeline is reviewed monthly; see the B2B pipeline review."),
        ("h2", "Fiscal calendar"),
        ("p", "The fiscal year matches the calendar year. Retail results compare this year (TY) with the same "
              "period last year (LY). Q3 reporting covers July to September."),
    ])

    save("kpi_glossary.md", [
        ("h1", "KPI Glossary and Metric Definitions"),
        ("p", "This glossary defines the metrics used in Meridian business reviews, scorecards and dashboards. "
              "When a report and this glossary disagree, this glossary is authoritative."),
        ("h2", "Retail metrics"),
        ("ul", ["Sales TY / Sales LY: regular plus markdown sales dollars this year vs the same months last year.",
                "Sales vs LY %: (Sales TY / Sales LY - 1) x 100. The headline growth metric for stores and districts.",
                "Gross margin %: gross margin dollars / sales dollars x 100.",
                "Markdown %: markdown sales dollars / total sales dollars x 100. A high markdown share means "
                "product is being cleared at reduced prices.",
                "Comparable (same-store) sales: sales vs LY for stores open at least 13 full months. New stores "
                "are excluded from comp sales; see the comparable sales methodology."]),
        ("h2", "Workforce metrics"),
        ("ul", ["Active headcount: employees on the roster at month end without a termination date.",
                "Separations: employees who left during the month, voluntary or involuntary.",
                "Annual turnover %: separations in the year / average monthly active headcount x 100.",
                "Bad hire: a new hire who leaves within 60 days of their hire date.",
                "Bad-hire rate %: bad hires / new hires in the period x 100."]),
        ("h2", "B2B pipeline metrics"),
        ("ul", ["Product revenue: expected contract value of an opportunity.",
                "Win probability: set by sales stage - Lead 10%, Qualify 20%, Solution 40%, Proposal 60%, "
                "Finalize 80%.",
                "Factored revenue: product revenue x win probability. Used for the revenue forecast.",
                "Partner-driven: the opportunity was sourced or co-sold by a channel partner."]),
    ])


# ================================================================= retail
def retail_docs(m, cat):
    by_dq = retail_summary(m, ["quarter", "district", "district_manager"])
    chain = retail_summary(m.assign(chain=m.store_number.map(lambda n: "Fashions Direct" if n < 500 else "Lindseys")),
                           ["quarter", "chain"])

    def district_table(q):
        rows = []
        for (dist, dm), r in by_dq.loc[q].iterrows():
            rows.append([dist, dm, money(r.sales_ty), money(r.sales_ly), pct(r.vs_ly), pct(r.gm_pct, False),
                         pct(r.md_pct, False)])
        return (["District", "DM", "Sales TY", "Sales LY", "vs LY", "GM %", "Markdown %"], rows)

    def best_worst(q):
        t = by_dq.loc[q].sort_values("vs_ly")
        return t.index[-1], t.iloc[-1].vs_ly, t.index[0], t.iloc[0].vs_ly

    total = retail_summary(m, ["quarter"])
    commentary = {
        "Q1": ("Q1 was a solid start to the year. Both chains grew against last year, helped by an early spring "
               "assortment and the opening of three new Fashions Direct stores (Monroeville in January, "
               "Winchester and Washington in February). Markdown levels stayed within plan."),
        "Q2": ("Q2 softened. Most districts finished slightly below last year as spring sell-through slowed and "
               "the Womens category continued to decline after the vendor transition. Gross margin held up "
               "because markdowns were controlled, but traffic was below plan in May and June."),
    }
    for q, fname in (("Q1", "q1_2014_retail_business_review.pdf"), ("Q2", "q2_2014_retail_business_review.pdf")):
        bd, bv, wd, wv = best_worst(q)
        t = total.loc[q]
        months = {"Q1": "January to March 2014", "Q2": "April to June 2014"}[q]
        save(fname, [
            ("h1", f"{q} 2014 Retail Business Review"),
            ("p", f"Period: {months}. Prepared by Retail Finance for the Retail Operations leadership team."),
            ("h2", "Headline results"),
            ("p", f"Total retail sales were {money(t.sales_ty)} against {money(t.sales_ly)} last year "
                  f"({pct(t.vs_ly)}). Gross margin was {pct(t.gm_pct, False)} and markdown share "
                  f"{pct(t.md_pct, False)}. Fashions Direct finished {pct(chain.loc[(q, 'Fashions Direct')].vs_ly)} "
                  f"vs LY and Lindseys {pct(chain.loc[(q, 'Lindseys')].vs_ly)}."),
            ("p", commentary[q]),
            ("h2", "District results"),
            ("table", district_table(q)),
            ("h2", "Best and worst districts"),
            ("p", f"Best: {bd[0]} under {bd[1]} at {pct(bv)} vs LY. Weakest: {wd[0]} under {wd[1]} at "
                  f"{pct(wv)} vs LY. District Managers below -5% vs LY for the quarter must submit a recovery "
                  "plan to the VP of Retail Operations within 30 days."),
            ("h2", "Actions for next quarter"),
            ("ul", ["Tighten open-to-buy in Womens until the new vendor's sell-through stabilises.",
                    "Review staffing hours in stores trending more than 10% below LY.",
                    "Confirm new-store opening dates and pre-opening marketing for the second half."]),
        ])

    # Q3 flash: only July-August are in the data -> partial quarter, a realistic trap
    bd, bv, wd, wv = best_worst("Q3")
    t = total.loc["Q3"]
    c3 = cat[cat.month.isin(["2014-07", "2014-08"])].groupby("category")[["sales_ty", "sales_ly"]].sum()
    c3["vs_ly"] = (c3.sales_ty / c3.sales_ly - 1) * 100
    c3 = c3.sort_values("vs_ly")
    save("q3_2014_retail_flash_report.pdf", [
        ("h1", "Q3 2014 Retail Flash Report (July-August)"),
        ("p", "This is a flash report covering July and August only. September results will be published in the "
              "full Q3 review. Figures are preliminary."),
        ("h2", "Headline results"),
        ("p", f"Sales for July-August were {money(t.sales_ty)} against {money(t.sales_ly)} for the same two months "
              f"last year ({pct(t.vs_ly)}). Every district declined by more than 14%. This is the sharpest "
              "decline of the year and is being treated as a priority issue."),
        ("table", district_table("Q3")),
        ("h2", "Drivers"),
        ("p", f"The largest category declines were {c3.index[0]} ({pct(c3.iloc[0].vs_ly)}), {c3.index[1]} "
              f"({pct(c3.iloc[1].vs_ly)}) and {c3.index[2]} ({pct(c3.iloc[2].vs_ly)}). Back-to-school traffic "
              "arrived later than last year, and the Womens assortment gap from the vendor transition was "
              "not closed in time for the season."),
        ("p", f"Weakest district: {wd[0]} ({wd[1]}, {pct(wv)}). Least affected: {bd[0]} ({bd[1]}, {pct(bv)})."),
    ])

    # Incentive plans: two versions with different tiers (version trap)
    save("dm_incentive_plan_FY2013.docx", [
        ("h1", "District Manager Incentive Plan - FY2013"),
        ("p", "Effective January 1, 2013 to December 31, 2013. Superseded by the FY2014 plan."),
        ("h2", "Bonus tiers"),
        ("p", "The annual DM bonus is a percentage of base salary, based only on district sales vs last year:"),
        ("ul", ["Below 0% vs LY: no bonus.",
                "0% to 2.9% vs LY: 6% of base salary.",
                "3% to 5.9% vs LY: 12% of base salary.",
                "6% or more vs LY: 18% of base salary."]),
        ("h2", "Other terms"),
        ("p", "There is no gross margin condition in FY2013. DMs must be in role on December 31 to receive a "
              "payout. Payouts are made in March of the following year."),
    ])
    save("dm_incentive_plan_FY2014.docx", [
        ("h1", "District Manager Incentive Plan - FY2014"),
        ("p", "Effective January 1, 2014. Replaces the FY2013 plan in full."),
        ("h2", "What changed from FY2013"),
        ("ul", ["Tiers were lowered to reflect a tougher market: a bonus is now payable from -2% vs LY.",
                "A gross margin gate was added: no bonus if district gross margin is below 40%.",
                "A markdown cap was added: the bonus is reduced by half if markdown share exceeds 12%."]),
        ("h2", "Bonus tiers"),
        ("p", "The annual DM bonus is a percentage of base salary, based on district sales vs last year:"),
        ("ul", ["Below -2% vs LY: no bonus.",
                "-2% to 0.9% vs LY: 5% of base salary.",
                "1% to 3.9% vs LY: 10% of base salary.",
                "4% or more vs LY: 15% of base salary, plus eligibility for the Chairman's Award."]),
        ("h2", "Gates and adjustments"),
        ("p", "Gross margin gate: if the district's gross margin for the year is below 40%, no bonus is paid "
              "regardless of sales. Markdown cap: if markdown share of sales exceeds 12% for the year, the "
              "calculated bonus is halved. New stores are included in district sales from their opening month."),
        ("h2", "Timing"),
        ("p", "Results are measured on the full fiscal year. Payouts are made in March 2015."),
    ])

    # Watchlist policy: thresholds here, the stores that trigger them live in the data (cross-doc)
    save("store_watchlist_policy.md", [
        ("h1", "Store Performance Watchlist Policy"),
        ("p", "Owner: VP of Retail Operations. Applies to all Fashions Direct and Lindseys stores."),
        ("h2", "Entry criteria"),
        ("p", "A comparable store is placed on the performance watchlist when its sales are 10% or more below "
              "last year for two consecutive quarters, or 15% or more below last year in any single quarter. "
              "New stores are excluded until they become comparable."),
        ("h2", "What happens on the watchlist"),
        ("ul", ["The District Manager submits a 90-day recovery plan within 3 weeks.",
                "Staffing hours are reviewed against the labour model.",
                "Retail Finance reviews the store lease and occupancy cost.",
                "A store on the watchlist for three consecutive quarters is reviewed for closure."]),
        ("h2", "Exit criteria"),
        ("p", "A store leaves the watchlist after one quarter at or above -3% vs last year."),
    ])

    same = retail_summary(m[m.store_type == "Same Store"], ["store_number", "store_name"]).sort_values("vs_ly")
    cinc = same.xs(41, level="store_number").iloc[0]
    save("comparable_sales_methodology.md", [
        ("h1", "Comparable (Same-Store) Sales Methodology"),
        ("p", "Comparable sales measure the growth of stores that were open in both periods, so that new "
              "openings do not inflate growth."),
        ("h2", "Rules"),
        ("ul", ["A store becomes comparable in its 14th full month of operation.",
                "Stores flagged 'New Store' in the store master are excluded from comp sales for 2014.",
                "Relocated or remodelled stores closed for more than 2 weeks are excluded for the affected months."]),
        ("h2", "Known anomaly: Cincinnati Fashions Direct (store 41)"),
        ("p", f"Store 41 is classified as a Same Store but shows {pct(cinc.vs_ly)} vs last year "
              f"({money(cinc.sales_ty)} vs {money(cinc.sales_ly)} for January-August). The store was closed for "
              "most of early 2013 for a remodel, so its LY base is artificially low. Exclude store 41 from "
              "rankings of best-performing stores until the 2015 comparison."),
        ("h2", "Store type definitions"),
        ("p", "Same Store: open before January 2014. New Store: opened during 2014. In 2014 Meridian opened ten "
              "stores: six Fashions Direct and four Lindseys."),
    ])

    new = (m[m.store_type == "New Store"].groupby(["store_number", "store_name", "district"])
           .agg(opened=("month", "min"), sales=("sales_ty", "sum")).reset_index().sort_values("opened"))
    save("new_store_openings_2014.md", [
        ("h1", "2014 New Store Openings"),
        ("p", "Ten new stores opened between January and July 2014. Opening month is the first month with sales."),
        ("table", (["Store", "District", "Opening month", "Sales to end of August"],
                   [[f"{r.store_number} - {r.store_name}", r.district, r.opened, money(r.sales)]
                    for r in new.itertuples()])),
        ("h2", "Observations"),
        ("p", f"The strongest opening was {new.sort_values('sales').iloc[-1].store_name}. The Pasadena Lindseys "
              "store opened in July and has only partial-month results. New stores are included in district "
              "incentive calculations from their opening month but excluded from comparable sales."),
    ])

    # Memo is dated mid-June, so it can only know January-May results
    w3 = cat[(cat.category == "010-Womens") & (cat.month <= "2014-05")].groupby("month")[["sales_ty", "sales_ly"]].sum()
    w3["vs_ly"] = (w3.sales_ty / w3.sales_ly - 1) * 100
    save("womens_category_memo_2014-06.md", [
        ("h1", "Memo: Womens Category Performance and Markdown Guidance"),
        ("p", "From: Merchandising. To: District Managers. Date: June 16, 2014."),
        ("h2", "Situation"),
        ("p", "The Womens category is the main reason sales are below last year. After we moved our core "
              "womenswear supplier in late 2013, the new vendor's spring deliveries arrived three to five weeks "
              "late and in the wrong size curves."),
        ("table", (["Month", "Womens sales TY", "Womens sales LY", "vs LY"],
                   [[i, money(r.sales_ty), money(r.sales_ly), pct(r.vs_ly)] for i, r in w3.iterrows()])),
        ("h2", "Guidance"),
        ("ul", ["Do not take additional markdowns on Womens before the July clearance event.",
                "Re-merchandise Womens floor space toward Accessories and Home, which are growing.",
                "Report size-curve gaps to Merchandising weekly."]),
    ])

    dq = by_dq.reset_index()

    def district_review(dist, fname, notes):
        r = dq[dq.district == dist]
        dm = r.district_manager.iloc[0]
        stores = retail_summary(m[(m.district == dist) & (m.store_type == "Same Store")], ["store_name"]).sort_values("vs_ly")
        save(fname, [
            ("h1", f"District Review - {dist}"),
            ("p", f"District Manager: {dm}. Review period: January-August 2014. Prepared for the mid-year talent "
                  "and performance calibration."),
            ("h2", "Quarterly trend"),
            ("ul", [f"{q.quarter}: sales {money(q.sales_ty)} ({pct(q.vs_ly)} vs LY), gross margin "
                    f"{pct(q.gm_pct, False)}, markdown {pct(q.md_pct, False)}" for q in r.itertuples()]),
            ("h2", "Stores needing attention"),
            ("ul", [f"{n}: {pct(s.vs_ly)} vs LY" for n, s in stores.head(3).iterrows()]),
            ("h2", "Manager assessment"),
            ("p", notes),
        ])

    fd4 = retail_summary(m[(m.district == "FD - District #4") & (m.store_type == "Same Store")], ["quarter"]).vs_ly
    district_review("FD - District #4", "district_review_FD4_andrew_ma.docx",
                    "Andrew Ma runs the largest Fashions Direct district by sales and opened two new stores "
                    f"(Monroeville and Washington) on schedule. Comparable stores grew {pct(fd4['Q1'])} in Q1 but "
                    f"fell behind last year from Q2 ({pct(fd4['Q2'])}) and sharply in July-August "
                    f"({pct(fd4['Q3'])}). Strong operator; needs to rebalance inventory away from Womens faster. "
                    "Rating: Meets expectations.")
    district_review("LI - District #1", "district_review_LI1_allan_guinot.docx",
                    "Allan Guinot's district had the weakest year-to-date result in the company. Glasgow and "
                    "College Park are both on the store watchlist. The Pasadena opening slipped from May to July. "
                    "A recovery plan was requested in April and is overdue. Rating: Below expectations; "
                    "development plan to be agreed by October.")

    save("retail_ops_meeting_notes_2014-08-12.md", [
        ("h1", "Retail Operations Leadership Meeting - Notes"),
        ("p", "Date: August 12, 2014. Attendees: VP Retail Operations, all nine District Managers, Merchandising, "
              "Retail Finance."),
        ("h2", "1. July trading"),
        ("p", "July sales came in well below last year in every district. Finance confirmed the decline is broad "
              "rather than concentrated in a few stores. Back-to-school timing and the Womens gap were agreed as "
              "the main causes."),
        ("h2", "2. Decisions"),
        ("ul", ["Pull the September clearance event forward to the last week of August (owner: Merchandising).",
                "Freeze discretionary payroll hours in stores more than 15% below LY (owner: each DM).",
                "Brad Sutton to share the LI District #4 traffic-recovery pilot with the other Lindseys districts.",
                "Tina Lassila to present the FD District #2 new-store playbook at the next meeting."]),
        ("h2", "3. Open questions"),
        ("p", "Whether the FY2014 incentive plan's gross margin gate should be relaxed given the market. Finance "
              "will model the impact; no change was agreed."),
    ])

    # Distractors: on-topic vocabulary, no answers
    save("visual_merchandising_training_guide.md", [
        ("h1", "Visual Merchandising Training Guide for Store Teams"),
        ("p", "This guide helps store teams present product so that it sells. Good presentation drives sales, "
              "improves sell-through and reduces the need for markdowns."),
        ("h2", "Principles"),
        ("ul", ["Lead with newness at the front of the store; move older product to the back before marking it down.",
                "Group by colour story, then by size, so customers can shop a look.",
                "Keep a clear path of at least 1.2 metres through every department.",
                "Refresh mannequins every two weeks; outfits on mannequins sell faster than folded product."]),
        ("h2", "Markdown presentation"),
        ("p", "Clearance product should sit on a dedicated fixture with clear signage. Mixing markdown product "
              "into full-price fixtures confuses customers and erodes margin. Your district team sets markdown "
              "targets; your role is to make the clearance area easy to shop."),
        ("h2", "Hitting your sales targets"),
        ("p", "Your store's weekly sales target is shared every Monday. Use the floor walk at opening to check "
              "that best-sellers are full in every size; empty sizes are the most common cause of lost sales."),
    ])
    save("loss_prevention_policy.docx", [
        ("h1", "Loss Prevention and Shrink Policy"),
        ("p", "Applies to all store employees. Shrink is the difference between book and physical inventory and "
              "reduces gross margin directly."),
        ("h2", "Store responsibilities"),
        ("ul", ["Complete the opening and closing checklists every day.",
                "Keep fitting-room counts and never leave fitting rooms unattended during peak hours.",
                "Report suspected theft to the Loss Prevention hotline; do not confront suspects.",
                "Count high-value items (Accessories, Shoes) weekly."]),
        ("h2", "Inventory audits"),
        ("p", "Each store receives a full physical inventory twice a year. Stores with shrink above 2% of sales "
              "receive a follow-up audit within 90 days."),
    ])


# ================================================================= workforce
def workforce_docs(w):
    for year, fname in ((2013, "workforce_annual_report_2013.pdf"), (2014, "workforce_annual_report_2014.pdf")):
        reg = workforce_summary(w, year, ["region"]).sort_values("turnover")
        bu = workforce_summary(w, year, ["business_unit", "vp", "region"])
        bu = bu[bu.avg_headcount >= 100].sort_values("turnover")          # ignore tiny BUs in rankings
        tot = workforce_summary(w.assign(all="all"), year, ["all"]).iloc[0]
        dec = w[(w.year == year) & (w.month.str.endswith("-12"))].active_headcount.sum()
        save(fname, [
            ("h1", f"Workforce Annual Report {year}"),
            ("p", f"Prepared by People Analytics. Covers January-December {year} for all {w.business_unit.nunique()} "
                  "business units."),
            ("h2", "Summary"),
            ("p", f"Active headcount at the end of December {year} was {dec:,}. The company hired {int(tot.hires):,} "
                  f"people and recorded {int(tot.separations):,} separations, an annual turnover of "
                  f"{pct(tot.turnover, False)} on an average headcount of {tot.avg_headcount:,.0f}. "
                  f"{pct(tot.voluntary_share, False)} of separations were voluntary. The bad-hire rate (new hires "
                  f"leaving within 60 days) was {pct(tot.bad_hire_rate, False)}."),
            ("h2", "Turnover by region"),
            ("table", (["Region", "Avg headcount", "Hires", "Separations", "Turnover", "Bad-hire rate"],
                       [[i, f"{r.avg_headcount:,.0f}", int(r.hires), int(r.separations), pct(r.turnover, False),
                         pct(r.bad_hire_rate, False)] for i, r in reg.iterrows()])),
            ("h2", "Business units"),
            ("p", f"Lowest turnover (BUs with 100+ employees): BU {bu.index[0][0]} led by {bu.index[0][1]} "
                  f"({bu.index[0][2]}) at {pct(bu.iloc[0].turnover, False)}. Highest: BU {bu.index[-1][0]} led by "
                  f"{bu.index[-1][1]} ({bu.index[-1][2]}) at {pct(bu.iloc[-1].turnover, False)}."),
            ("ul", [f"BU {b} ({vp}, {rg}): turnover {pct(r.turnover, False)}, bad-hire rate {pct(r.bad_hire_rate, False)}"
                    for (b, vp, rg), r in bu.tail(5).iloc[::-1].iterrows()]),
        ])

    save("retention_policy.md", [
        ("h1", "Employee Retention and Hiring Quality Policy"),
        ("p", "Owner: Chief People Officer. Effective January 1, 2014."),
        ("h2", "Targets"),
        ("ul", ["Company annual turnover target: below 45%.",
                "Bad-hire rate target: below 25% of new hires.",
                "Voluntary turnover should not exceed 75% of total separations in any BU."]),
        ("h2", "Retention review trigger"),
        ("p", "Any business unit with annual turnover above 60%, or a bad-hire rate above 35%, triggers a "
              "retention review led by the BU's Vice President with People Partners. The review covers "
              "exit-interview themes, manager quality, pay competitiveness and onboarding."),
        ("h2", "Definitions"),
        ("p", "A bad hire is an employee who leaves within 60 days of their hire date, for any reason. Annual "
              "turnover is total separations in the calendar year divided by average monthly active headcount."),
    ])
    save("vp_scorecard_guidelines.docx", [
        ("h1", "Business Unit VP Scorecard Guidelines"),
        ("p", "Each business unit Vice President is assessed twice a year on a balanced scorecard."),
        ("h2", "Scorecard weights"),
        ("ul", ["People outcomes 40%: annual turnover vs the 45% target, bad-hire rate vs the 25% target.",
                "Headcount plan 20%: month-end active headcount within 3% of plan.",
                "Business results 30%: BU operating plan delivery.",
                "Leadership behaviours 10%: 360 feedback."]),
        ("h2", "Ratings"),
        ("p", "VPs whose BU triggers a retention review under the retention policy cannot be rated above "
              "'Meets expectations' for the people outcomes section in that half-year."),
    ])

    nw = workforce_summary(w, 2014, ["business_unit", "vp", "region"])
    nw = nw.xs("Northwest", level="region").sort_values("turnover", ascending=False)
    top = nw.iloc[0]
    save("exit_interview_summary_northwest_2014.docx", [
        ("h1", "Exit Interview Summary - Northwest Region, 2014"),
        ("p", f"The Northwest region had {int(nw.separations.sum()):,} separations in 2014. People Partners "
              "completed exit interviews with about 40% of leavers."),
        ("h2", "Top reasons for leaving (voluntary leavers)"),
        ("ul", ["Scheduling: last-minute shift changes and too few guaranteed hours (34% of responses).",
                "Pay: hourly rates below local competitors, especially in distribution roles (27%).",
                "Manager relationship (18%).",
                "Commute and relocation (11%)."]),
        ("h2", "Business unit focus"),
        ("p", f"BU {nw.index[0][0]} led by {nw.index[0][1]} had the highest turnover in the region at "
              f"{pct(top.turnover, False)} with a bad-hire rate of {pct(top.bad_hire_rate, False)}. Many leavers "
              "said the role differed from what was described at interview."),
    ])
    save("remote_and_hybrid_work_policy.md", [
        ("h1", "Remote and Hybrid Work Policy"),
        ("p", "Applies to corporate office employees. Store, distribution and field roles are on-site roles."),
        ("ul", ["Corporate employees may work remotely up to two days per week with manager approval.",
                "Core collaboration hours are 10:00-15:00 local time.",
                "Equipment: the company provides a laptop and headset; home office stipends are not offered.",
                "Remote work from outside the employee's home country requires People team approval."]),
    ])


# ================================================================= B2B pipeline
def pipeline_docs(o):
    reg = o.groupby("region").agg(n=("opportunity", "count"), rev=("product_revenue", "sum"),
                                  fac=("factored_revenue", "sum")).sort_values("rev", ascending=False)
    stage_order = ["Lead", "Qualify", "Solution", "Proposal", "Finalize"]
    st = o.groupby("sales_stage").agg(n=("opportunity", "count"), rev=("product_revenue", "sum")).reindex(stage_order)
    seg = o.groupby("segment").agg(n=("opportunity", "count"), rev=("product_revenue", "sum"))
    partner_share = o[o.partner_driven == "Yes"].product_revenue.sum() / o.product_revenue.sum() * 100
    biggest = o.sort_values("product_revenue").iloc[-1]
    prod = o.groupby("product").product_revenue.sum().sort_values()
    save("b2b_pipeline_review_2015.pdf", [
        ("h1", "B2B Wholesale Pipeline Review - FY2015 Outlook"),
        ("p", "Prepared by Sales Operations in January 2015. Covers all open opportunities created during 2014 "
              "with estimated close dates in 2015."),
        ("h2", "Pipeline summary"),
        ("p", f"There are {len(o)} open opportunities worth {money(o.product_revenue.sum())} in product revenue. "
              f"Factored by stage probability, the forecast is {money(o.factored_revenue.sum())}. "
              f"Partner-driven deals account for {pct(partner_share, False)} of pipeline value."),
        ("table", (["Region", "Opportunities", "Pipeline", "Factored forecast"],
                   [[i, int(r.n), money(r.rev), money(r.fac)] for i, r in reg.iterrows()])),
        ("h2", "Stage distribution"),
        ("table", (["Stage", "Opportunities", "Pipeline"], [[i, int(r.n), money(r.rev)] for i, r in st.iterrows()])),
        ("p", f"The pipeline is top-heavy: {int(st.loc['Lead'].n)} of {len(o)} opportunities are still at Lead "
              f"stage and only {int(st.loc['Finalize'].n)} are in Finalize. Sales leadership has asked every "
              "region to qualify out or advance Lead-stage deals older than 180 days."),
        ("h2", "Segments and products"),
        ("ul", [f"{i}: {int(r.n)} opportunities, {money(r.rev)}" for i, r in seg.iterrows()]),
        ("p", f"The largest single opportunity is {biggest.opportunity} with {biggest.account} "
              f"({biggest.region}, {biggest['product']}) at {money(biggest.product_revenue)}, still at "
              f"{biggest.sales_stage} stage. Top product line by pipeline value: {prod.index[-1]} "
              f"({money(prod.iloc[-1])})."),
    ])
    save("sales_stage_definitions.md", [
        ("h1", "B2B Sales Stage Definitions and Exit Criteria"),
        ("p", "Every opportunity in the CRM must be in exactly one stage. The stage sets the win probability used "
              "in the factored forecast."),
        ("table", (["Stage", "Win probability", "Exit criteria"], [
            ["Lead", "10%", "Contact made; need and budget holder identified"],
            ["Qualify", "20%", "Budget, authority, need and timeline confirmed"],
            ["Solution", "40%", "Solution designed and validated with the customer's technical team"],
            ["Proposal", "60%", "Priced proposal delivered and reviewed with the economic buyer"],
            ["Finalize", "80%", "Verbal commitment; contract in legal review"],
        ])),
        ("h2", "Hygiene rules"),
        ("ul", ["Opportunities with no activity for 90 days are flagged as stale.",
                "Estimated close dates in the past must be updated within 5 business days.",
                "Opportunities are sized Small (under $2.5M), Medium ($2.5M-$5.6M) or Large (above $5.6M)."]),
    ])
    save("partner_program_guide.docx", [
        ("h1", "Channel Partner Program Guide"),
        ("p", "Channel partners source and co-sell wholesale opportunities. An opportunity is partner-driven "
              "when a registered partner introduced the account or is contracted to deliver the solution."),
        ("h2", "Partner tiers"),
        ("ul", ["Registered: deal registration and 5% referral fee on closed revenue.",
                "Silver: 8% margin on resale, joint account planning.",
                "Gold: 12% margin on resale, dedicated partner manager, market development funds."]),
        ("h2", "Deal registration"),
        ("p", "Partners must register an opportunity before the Qualify stage to receive partner credit. "
              "Registered deals are protected for 180 days."),
    ])
    save("b2b_commission_plan_2015.docx", [
        ("h1", "B2B Account Executive Commission Plan - 2015"),
        ("p", "Applies to account executives in the East, Central and West wholesale regions."),
        ("h2", "Commission rates on closed product revenue"),
        ("ul", ["Strategic segment accounts: 3.0%.",
                "Large segment accounts: 4.0%.",
                "Small & Medium segment accounts: 5.0%.",
                "Partner-driven deals pay 75% of the standard rate, because the partner is compensated separately."]),
        ("h2", "Accelerators"),
        ("p", "Attainment above 100% of annual quota is paid at 1.5x the base rate. There is no cap. Quotas are "
              "set per region from the factored pipeline at the start of the year."),
    ])
    save("account_segmentation_policy.md", [
        ("h1", "Account Segmentation Policy"),
        ("p", "Wholesale accounts are assigned to one segment, reviewed annually."),
        ("ul", ["Strategic: accounts with multi-year potential above $10M or of strategic brand importance.",
                "Large: accounts with annual potential between $2M and $10M.",
                "Small & Medium: accounts with annual potential below $2M, mostly served through partners."]),
        ("p", "Segment changes require approval from the regional sales director and take effect at the start "
              "of the next quarter."),
    ])


def main() -> None:
    m, cat, w, o = load()
    print(f"Writing documents to {OUT}")
    company_docs(m, w, o)
    retail_docs(m, cat)
    workforce_docs(w)
    pipeline_docs(o)


if __name__ == "__main__":
    main()
