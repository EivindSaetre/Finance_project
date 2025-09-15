import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path("cache/fundamentals")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------- helpers ----------
def safe_get(df, key):
    """yfinance row labels vary; look up with aliases"""
    aliases = {
        "Total Revenue": ["Total Revenue", "Revenue", "TotalRevenue"],
        "Cost Of Revenue": ["Cost Of Revenue", "CostOfRevenue"],
        "Gross Profit": ["Gross Profit", "GrossProfit"],
        "Operating Income": ["Operating Income", "OperatingIncome", "EBIT"],
        "EBITDA": ["EBITDA"],
        "Net Income": ["Net Income", "NetIncome"],
        "Free Cash Flow": ["Free Cash Flow", "FreeCashFlow"],
        "Interest Expense": ["Interest Expense", "InterestExpense"],
        "Total Debt": ["Total Debt", "TotalDebt"],
        "Cash And Cash Equivalents": ["Cash And Cash Equivalents", "CashAndCashEquivalents"]
    }
    keys = aliases.get(key, [key])
    if isinstance(df, pd.DataFrame):
        s = df.loc[df.index.intersection(keys)]
        return s.iloc[0] if not s.empty else pd.Series(dtype="float64")
    elif isinstance(df, pd.Series):
        for k in keys:
            if k in df.index:
                return df.loc[k]
    return pd.Series(dtype="float64")

def latest_value(series_like):
    vals = pd.to_numeric(pd.Series(series_like).dropna(), errors="coerce").dropna()
    return vals.iloc[0] if len(vals) else np.nan

def ttm_from_quarterlies(series_like):
    vals = pd.to_numeric(pd.Series(series_like).dropna(), errors="coerce").dropna()
    return vals.iloc[:4].sum() if len(vals) >= 4 else np.nan

def load_cached(symbol):
    fp = CACHE_DIR / f"{symbol}.parquet"
    return pd.read_parquet(fp).iloc[0].to_dict() if fp.exists() else None

def save_cached(symbol, data):
    fp = CACHE_DIR / f"{symbol}.parquet"
    pd.DataFrame([data]).to_parquet(fp, index=False)

def fetch_one(symbol):
    cached = load_cached(symbol)
    if cached is not None:
        return cached

    t = yf.Ticker(symbol)

    # Annuals
    inc_a = getattr(t, "income_stmt", None) or getattr(t, "financials", pd.DataFrame())
    bs_a  = getattr(t, "balance_sheet", pd.DataFrame())
    cf_a  = getattr(t, "cashflow", pd.DataFrame())
    # Quarterlies
    inc_q = getattr(t, "quarterly_income_stmt", None) or getattr(t, "quarterly_financials", pd.DataFrame())
    bs_q  = getattr(t, "quarterly_balance_sheet", pd.DataFrame())
    cf_q  = getattr(t, "quarterly_cashflow", pd.DataFrame())

    for df in (inc_a, bs_a, cf_a, inc_q, bs_q, cf_q):
        if isinstance(df, pd.DataFrame):
            df.index = df.index.astype(str)

    # TTM (prefer quarterlies; fallback to latest annual)
    rev_ttm    = ttm_from_quarterlies(safe_get(inc_q, "Total Revenue")) or np.nan
    ebitda_ttm = ttm_from_quarterlies(safe_get(inc_q, "EBITDA")) or np.nan
    ebit_ttm   = ttm_from_quarterlies(safe_get(inc_q, "Operating Income")) or np.nan
    gp_ttm     = ttm_from_quarterlies(safe_get(inc_q, "Gross Profit")) or np.nan
    fcf_ttm    = ttm_from_quarterlies(safe_get(cf_q,  "Free Cash Flow")) or np.nan

    if np.isnan(rev_ttm):    rev_ttm    = latest_value(safe_get(inc_a, "Total Revenue"))
    if np.isnan(ebitda_ttm): ebitda_ttm = latest_value(safe_get(inc_a, "EBITDA"))
    if np.isnan(ebit_ttm):   ebit_ttm   = latest_value(safe_get(inc_a, "Operating Income"))
    if np.isnan(gp_ttm):     gp_ttm     = latest_value(safe_get(inc_a, "Gross Profit"))
    if np.isnan(fcf_ttm):    fcf_ttm    = latest_value(safe_get(cf_a,  "Free Cash Flow"))

    ebitda_margin = (ebitda_ttm / rev_ttm) if pd.notna(ebitda_ttm) and pd.notna(rev_ttm) and rev_ttm != 0 else np.nan
    ebit_margin   = (ebit_ttm   / rev_ttm) if pd.notna(ebit_ttm)   and pd.notna(rev_ttm) and rev_ttm != 0 else np.nan
    gross_margin  = (gp_ttm     / rev_ttm) if pd.notna(gp_ttm)     and pd.notna(rev_ttm) and rev_ttm != 0 else np.nan

    rev_a = safe_get(inc_a, "Total Revenue")
    rev_yoy = np.nan
    if isinstance(rev_a, (pd.Series, pd.DataFrame)):
        vals = pd.to_numeric(pd.Series(rev_a).dropna(), errors="coerce").dropna()
        if len(vals) >= 2 and vals.iloc[1] != 0:
            rev_yoy = (vals.iloc[0] / vals.iloc[1]) - 1

    total_debt = latest_value(safe_get(bs_a, "Total Debt"))
    cash       = latest_value(safe_get(bs_a, "Cash And Cash Equivalents"))
    net_debt   = (total_debt or 0) - (cash or 0)
    net_debt_ebitda = (net_debt / ebitda_ttm) if pd.notna(ebitda_ttm) and ebitda_ttm != 0 else np.nan

    int_exp = ttm_from_quarterlies(safe_get(inc_q, "Interest Expense"))
    if np.isnan(int_exp): int_exp = latest_value(safe_get(inc_a, "Interest Expense"))
    interest_coverage = (ebit_ttm / abs(int_exp)) if pd.notna(ebit_ttm) and pd.notna(int_exp) and int_exp != 0 else np.nan

    data = {
        "yahoo_symbol": symbol,
        "revenue_ttm": rev_ttm,
        "revenue_yoy": rev_yoy,
        "ebitda_ttm": ebitda_ttm,
        "ebit_ttm": ebit_ttm,
        "gross_margin_ttm": gross_margin,
        "ebitda_margin_ttm": ebitda_margin,
        "ebit_margin_ttm": ebit_margin,
        "fcf_ttm": fcf_ttm,
        "total_debt": total_debt,
        "cash": cash,
        "net_debt": net_debt,
        "net_debt_ebitda": net_debt_ebitda,
        "interest_coverage": interest_coverage,
        "fetched_at": pd.Timestamp.utcnow(),
    }
    save_cached(symbol, data)
    time.sleep(0.2)  # be polite to Yahoo
    return data

def build_screener(input_xlsx, output_xlsx):
    master = pd.read_excel(input_xlsx)

    # Require an existing yahoo_symbol column.
    candidates = [c for c in master.columns if str(c).strip().lower() == "yahoo_symbol"]
    if not candidates:
        raise ValueError("Input must contain a 'yahoo_symbol' column (exact name).")
    # Normalize column name exactly to 'yahoo_symbol'
    if "yahoo_symbol" not in master.columns:
        master = master.rename(columns={candidates[0]: "yahoo_symbol"})

    fundamentals = []
    for sym in master["yahoo_symbol"].dropna().astype(str).unique():
        try:
            fundamentals.append(fetch_one(sym))
        except Exception as e:
            fundamentals.append({"yahoo_symbol": sym, "error": str(e)})

    fund_df = pd.DataFrame(fundamentals)
    present = master.merge(fund_df, on="yahoo_symbol", how="left")

    # Rankings (simple example)
    for c in ["gross_margin_ttm","ebitda_margin_ttm","ebit_margin_ttm","revenue_yoy","net_debt_ebitda"]:
        present[c] = pd.to_numeric(present[c], errors="coerce")
    present["rank_growth"] = present["revenue_yoy"].rank(ascending=False, method="min")
    present["rank_margin"] = present["ebitda_margin_ttm"].rank(ascending=False, method="min")
    present["rank_low_leverage"] = present["net_debt_ebitda"].rank(ascending=True, method="min")
    present["rank_composite"] = present[["rank_growth","rank_margin","rank_low_leverage"]].mean(axis=1)

    # ----- Excel export -----
    with pd.ExcelWriter(output_xlsx, engine="xlsxwriter") as xw:
        wb = xw.book

        # Data sheet as an Excel Table (so we can use structured references)
        present.to_excel(xw, sheet_name="Data", index=False)
        wsD = xw.sheets["Data"]
        rows, cols = present.shape
        wsD.add_table(0, 0, rows, cols-1, {
            "name": "tbl_data",
            "columns": [{"header": h} for h in present.columns]
        })
        wsD.freeze_panes(1, 1)

        # Screener sheet (selected columns + formats)
        keep = [
            "Name","Market","Currency","ISIN","Ticker","yahoo_symbol",
            "revenue_ttm","revenue_yoy","ebitda_ttm","ebitda_margin_ttm",
            "ebit_ttm","ebit_margin_ttm","fcf_ttm","net_debt","net_debt_ebitda",
            "interest_coverage","rank_composite"
        ]
        existing_keep = [k for k in keep if k in present.columns]
        screener = present[existing_keep].copy()
        screener.to_excel(xw, sheet_name="Screener", index=False)
        wsS = xw.sheets["Screener"]

        pct_fmt   = wb.add_format({"num_format": "0.0%"})
        int_fmt   = wb.add_format({"num_format": "#,##0"})
        text_wide = wb.add_format()
        for col_idx, col in enumerate(screener.columns):
            width = 16 if col in ["Name","yahoo_symbol","ISIN","Ticker"] else 14
            fmt = pct_fmt if (col.endswith("_margin_ttm") or col.endswith("_yoy")) else (int_fmt if col in ["revenue_ttm","ebitda_ttm","ebit_ttm","fcf_ttm","net_debt"] else text_wide)
            wsS.set_column(col_idx, col_idx, width, fmt)

        # Heatmaps
        def col_idx_of(name): return screener.columns.get_loc(name) if name in screener.columns else None
        r = rows  # same number of rows as Data
        if "rank_composite" in screener.columns:
            c = col_idx_of("rank_composite")
            wsS.conditional_format(1, c, len(screener), c, {"type": "3_color_scale"})
        if "ebitda_margin_ttm" in screener.columns:
            c = col_idx_of("ebitda_margin_ttm")
            wsS.conditional_format(1, c, len(screener), c, {"type": "3_color_scale"})

        # Company one-pager using structured references
        wsR = wb.add_worksheet("Company_Report")
        wsR.write(0, 0, "Enter Yahoo Symbol:")
        wsR.write(0, 1, "(e.g., NHY.OL)")
        wsR.write(2, 0, "yahoo_symbol")
        wsR.write_formula(2, 1, '=B1')

        fields = [
            "Name","Market","Currency","ISIN","Ticker",
            "revenue_ttm","revenue_yoy","ebitda_ttm","ebitda_margin_ttm",
            "ebit_ttm","ebit_margin_ttm","fcf_ttm",
            "net_debt","net_debt_ebitda","interest_coverage"
        ]
        row = 4
        for f in fields:
            wsR.write(row, 0, f)
            # =XLOOKUP($B$1, tbl_data[yahoo_symbol], tbl_data[f])
            wsR.write_formula(row, 1, f'=XLOOKUP($B$1, tbl_data[yahoo_symbol], tbl_data[{f}])')
            row += 1

        # Basic column widths
        wsR.set_column(0, 0, 26)
        wsR.set_column(1, 1, 22)

    print(f"✓ Wrote screener to {output_xlsx}")

# ---------- main ----------
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python build_screener.py <input_xlsx> <output_xlsx>")
        sys.exit(1)
    build_screener(sys.argv[1], sys.argv[2])
