"""Turn Microsoft's Power BI sample workbooks into plain Excel sheets the RAG pipeline can read.

The originals (data/source/) keep their rows inside an embedded Power Pivot model that pandas
can't open; the visible sheets are only small pivot summaries. pbixray decodes the model, and this
script flattens it to analysis-friendly tables (one row per store-month, BU-month, opportunity).

Source: Microsoft Power BI samples, https://github.com/microsoft/powerbi-desktop-samples
Data (c) obviEnce LLC (www.obvience.com), shared by Microsoft "as-is" for demonstration use.

Run:  python -m src.prepare_data   (downloads the three source workbooks into data/source first if needed)
"""
import pandas as pd
from pbixray import PBIXRay

from src import config

SOURCE_DIR = config.ROOT / "data" / "source"
SOURCE_BASE_URL = ("https://raw.githubusercontent.com/microsoft/powerbi-desktop-samples/main/"
                   "powerbi-service-samples/")
SOURCE_FILES = ["Retail Analysis Sample-no-PV.xlsx", "Human Resources Sample-no-PV.xlsx",
                "Opportunity Tracking Sample no PV.xlsx"]


def download_sources() -> None:
    """Fetch the sample workbooks from Microsoft's GitHub repo if they aren't in data/source yet.
    They aren't committed here: Microsoft shares them for demonstration / internal reference use."""
    import urllib.parse
    import urllib.request

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        path = SOURCE_DIR / name
        if path.exists():
            continue
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(SOURCE_BASE_URL + urllib.parse.quote(name), path)
        if path.read_bytes()[:2] != b"PK":            # every .xlsx is a zip file
            path.unlink()
            raise RuntimeError(f"Download of {name} did not return an Excel file.")
ATTRIBUTION = pd.DataFrame({"About": [
    "Data (c) obviEnce LLC (www.obvience.com). Provided by Microsoft as Power BI sample data, 'as-is'.",
    "Source: https://github.com/microsoft/powerbi-desktop-samples (powerbi-service-samples).",
    "Flattened from the workbook's Power Pivot model by src/prepare_data.py for this RAG proof of concept.",
]})


def quarter_of(month: pd.Series) -> pd.Series:
    """'2014-05' -> '2014-Q2'. Precomputed so quarterly questions are a plain GROUP BY: a 7B model
    grouping months into quarters by itself picked only the first month of each quarter."""
    m = pd.to_datetime(month, format="%Y-%m")
    return m.dt.year.astype(str) + "-Q" + m.dt.quarter.astype(str)


def write(name: str, sheets: dict[str, pd.DataFrame]) -> None:
    path = config.RAW_DIR / name
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for sheet, df in {**sheets, "About": ATTRIBUTION}.items():
            df.to_excel(xl, sheet_name=sheet, index=False)
    print(f"  {name}: " + ", ".join(f"{s} ({len(d)} rows)" for s, d in sheets.items()))


# ---------------------------------------------------------------- retail: stores, districts, sales TY vs LY
def prepare_retail() -> None:
    m = PBIXRay(str(SOURCE_DIR / "Retail Analysis Sample-no-PV.xlsx"))
    store, district, sales, item = (m.get_table(t) for t in ("Store", "District", "Sales", "Item"))

    stores = pd.DataFrame({
        "store_number": store["StoreNumber"].astype(int),
        "store_name": store["Name"],
        "city": store["City"],
        "state": store["Territory"],
        "chain": store["Chain"],
        "district": store["DistrictName"],
        "district_manager": store["DM"],
        "store_type": store["Store Type"],          # "New Store" opened this year, else "Same Store"
        "open_date": pd.to_datetime(store["OpenDate"]).dt.date,
        "selling_area_sqft": store["SellingAreaSize"].astype(int),
    }).sort_values("store_number")

    districts = (stores.groupby(["district", "district_manager", "chain"], as_index=False)
                 .agg(stores=("store_number", "count"))
                 .sort_values("district"))

    # ScenarioID 1 = this year (2014), 2 = same month last year (2013). Validated: new-store TY total
    # equals the workbook's own pivot (2,429,971.84).
    sales["sales_dollars"] = sales["Sum_Regular_Sales_Dollars"] + sales["Sum_Markdown_Sales_Dollars"]
    sales["units"] = sales["Sum_Regular_Sales_Units"] + sales["Sum_Markdown_Sales_Units"]
    sales["month"] = pd.to_datetime(sales["MonthID"].astype(str), format="%Y%m").dt.strftime("%Y-%m")
    sales["quarter"] = quarter_of(sales["month"])
    sales["scenario"] = sales["ScenarioID"].map({1: "ty", 2: "ly"})

    def pivot(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        agg = df.groupby(keys + ["scenario"]).agg(
            sales=("sales_dollars", "sum"), units=("units", "sum"),
            gross_margin=("Sum_GrossMarginAmount", "sum"),
            markdown_sales=("Sum_Markdown_Sales_Dollars", "sum")).unstack("scenario", fill_value=0)
        agg.columns = [f"{metric}_{scen}" for metric, scen in agg.columns]
        return agg.reset_index()

    monthly = pivot(sales, ["LocationID", "quarter", "month"])
    loc = store.set_index("LocationID")
    monthly.insert(0, "store_number", monthly["LocationID"].map(loc["StoreNumber"]).astype(int))
    monthly = monthly.drop(columns="LocationID").merge(
        stores[["store_number", "store_name", "district", "district_manager", "store_type"]], on="store_number")
    monthly = monthly[["store_number", "store_name", "district", "district_manager", "store_type", "quarter", "month",
                       "sales_ty", "sales_ly", "units_ty", "units_ly", "gross_margin_ty", "gross_margin_ly",
                       "markdown_sales_ty", "markdown_sales_ly"]]
    monthly["sales_vs_ly_pct"] = ((monthly["sales_ty"] / monthly["sales_ly"].where(monthly["sales_ly"] > 0) - 1)
                                  * 100).round(1)
    money = [c for c in monthly.columns if c.startswith(("sales_", "gross_", "markdown_")) and c != "sales_vs_ly_pct"]
    monthly[money] = monthly[money].round(2)
    monthly = monthly.sort_values(["store_number", "month"])

    # Category view per district (keeps the sheet small: 9 districts x ~15 categories x 8 months)
    sales = sales.merge(item[["ItemID", "Category"]], on="ItemID", how="left")
    sales["district"] = sales["LocationID"].map(loc["DistrictName"])
    cat = pivot(sales, ["district", "Category", "quarter", "month"]).rename(columns={"Category": "category"})
    cat = cat[["district", "category", "quarter", "month", "sales_ty", "sales_ly", "units_ty", "units_ly"]]
    cat[["sales_ty", "sales_ly"]] = cat[["sales_ty", "sales_ly"]].round(2)

    write("retail_performance.xlsx", {"Districts": districts, "Stores": stores,
                                      "Monthly_Store_Sales": monthly, "District_Category_Sales": cat})


# ---------------------------------------------------------------- HR: workforce by business unit and month
def prepare_workforce() -> None:
    m = PBIXRay(str(SOURCE_DIR / "Human Resources Sample-no-PV.xlsx"))
    bu, emp = m.get_table("BU"), m.get_table("Employee")
    units = pd.DataFrame({"business_unit": bu["BU"].astype(int), "vp": bu["VP"], "region": bu["Region"]})

    # One snapshot row per employee per month. Definitions validated against the workbook's TEST sheet
    # (Dec 2012: actives 28,677, separations 936, new hires 418, bad hires 258).
    emp["active"] = emp["TermDate"].isna()
    emp["business_unit"] = emp["BU"].astype(int)
    emp["month"] = pd.to_datetime(emp["date"]).dt.strftime("%Y-%m")
    g = emp.groupby(["business_unit", "month"])
    monthly = pd.DataFrame({
        "active_headcount": g["active"].sum(),
        "new_hires": g["isNewHire"].sum(),
        "separations": g["TermReason"].count(),
        "voluntary_separations": g["TermReason"].apply(lambda s: (s == "V").sum()),
        "involuntary_separations": g["TermReason"].apply(lambda s: (s == "U").sum()),
        "bad_hires": g["BadHires"].sum(),                       # left within 60 days of hire
        "avg_tenure_months": g["TenureMonths"].mean().round(1),
        "pct_full_time": g["FP"].apply(lambda s: round((s == "F").mean() * 100, 1)),
    }).reset_index().astype({"new_hires": int, "bad_hires": int})
    monthly.insert(2, "year", monthly["month"].str[:4].astype(int))     # handy for SQL and chunk grouping
    monthly.insert(3, "quarter", quarter_of(monthly["month"]))
    monthly = units.merge(monthly, on="business_unit").sort_values(["business_unit", "month"])
    monthly["monthly_turnover_pct"] = (monthly["separations"] / monthly["active_headcount"] * 100).round(2)

    write("workforce.xlsx", {"Business_Units": units, "Monthly_Workforce": monthly})


# ---------------------------------------------------------------- B2B sales pipeline
def prepare_pipeline() -> None:
    m = PBIXRay(str(SOURCE_DIR / "Opportunity Tracking Sample no PV.xlsx"))
    t = {n: m.get_table(n) for n in ("Fact", "Opportunity", "Account", "Partner", "Product", "SalesStage")}
    f = t["Fact"]
    for key in ("Opportunity ID", "Account ID", "Partner ID", "Product ID", "Sales Stage ID"):
        f[key] = f[key].astype(int)
    for n in ("Opportunity", "Account", "Partner", "Product"):
        t[n][f"{n} ID"] = t[n][f"{n} ID"].astype(int)
    t["SalesStage"]["Sales Stage ID"] = t["SalesStage"]["Sales Stage ID"].astype(int)

    df = (f.merge(t["Opportunity"], on="Opportunity ID").merge(t["Account"], on="Account ID")
          .merge(t["Partner"], on="Partner ID").merge(t["Product"], on="Product ID")
          .merge(t["SalesStage"], on="Sales Stage ID"))
    opps = pd.DataFrame({
        "opportunity": df["Name"],
        "account": df["Account"],
        "region": df["Region"],
        "segment": df["Segment"],
        "product": df["Product Code"],
        "partner": df["Partner"],
        "partner_driven": df["Partner Driven"],
        "sales_stage": df["Sales Stage"],
        "win_probability": df["Probability"],
        "opportunity_size": df["Opportunity Size"],
        "product_revenue": df["ProductRevenue"].astype(int),
        "factored_revenue": df["FactoredProductRevenue"].astype(float).round(2),  # revenue x probability
        "created_date": pd.to_datetime(df["Create Date"]).dt.date,
        "estimated_close_date": pd.to_datetime(df["EstimatedCloseDate"]).dt.date,
        "days_open": df["Opportunity Days"].astype(float).round(0).astype(int),
    }).sort_values("opportunity", key=lambda s: s.str.extract(r"(\d+)")[0].astype(int))
    accounts = t["Account"].rename(columns={"Account": "account", "Region": "region", "Segment": "segment"})
    accounts = accounts[["account", "region", "segment"]].drop_duplicates().sort_values("account")

    write("sales_pipeline.xlsx", {"Opportunities": opps, "Accounts": accounts})


if __name__ == "__main__":
    download_sources()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing flattened workbooks to {config.RAW_DIR}")
    prepare_retail()
    prepare_workforce()
    prepare_pipeline()
