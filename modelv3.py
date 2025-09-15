import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import time

# ======================================================================================
#                               EXISTING HELPERS (unchanged)
# ======================================================================================
def get_quarterly_income_df(t):
    q = getattr(t, "quarterly_financials", pd.DataFrame())
    if q is None or q.empty:
        q = getattr(t, "quarterly_income_stmt", pd.DataFrame())
    return q

def locate_row(df, candidates):
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for name in candidates:
        if name in df.index:
            return name
    return None

def ttm_from_quarterly(df: pd.DataFrame, row_name: str, periods: int = 4):
    if not row_name or df is None or df.empty or row_name not in df.index:
        return pd.NA
    s = df.loc[row_name].dropna()
    if s.empty:
        return pd.NA
    s.index = pd.to_datetime(s.index)
    return s.sort_index(ascending=False).iloc[:periods].sum()

def income_metrics_one_df(ticker: str) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    metrics = {
        "Total Revenue": ["Total Revenue"],
        "EBIT": ["EBIT", "Ebit", "Operating Income"],
        "EBITDA": ["EBITDA", "Ebitda"],
    }

    # Annual values
    annual = t.financials
    if annual is None or annual.empty:
        raise ValueError("Annual financials not available.")

    cols = {}
    for pretty, candidates in metrics.items():
        row = locate_row(annual, candidates)
        if row:
            s = annual.loc[row].T.copy()
            s.index = pd.to_datetime(s.index)
            cols[pretty] = s  # Series indexed by period
        else:
            cols[pretty] = pd.Series(dtype="float64")

    df_annual = pd.DataFrame(cols)  # aligns on union of dates
    df_annual.index = pd.to_datetime(df_annual.index)
    df_annual = df_annual.sort_index(ascending=False)

    out = df_annual.reset_index().rename(columns={"index": "Period"})
    out["Period"] = out["Period"].dt.strftime("%Y-%m-%d")

    # TTM row - only add if we have valid TTM data
    q = get_quarterly_income_df(t)
    ttm_row = {"Period": "TTM"}
    ttm_has_data = False
    
    for pretty, candidates in metrics.items():
        rowq = locate_row(q, candidates)
        ttm_value = ttm_from_quarterly(q, rowq)
        ttm_row[pretty] = ttm_value
        # Check if we have at least one valid TTM value
        if pd.notna(ttm_value) and ttm_value != 0:
            ttm_has_data = True

    # Only include TTM row if we have valid data
    if ttm_has_data:
        out = pd.concat([pd.DataFrame([ttm_row]), out], ignore_index=True)
    
    return out

def get_company_info(ticker: str) -> dict:
    """Extract sector and industry information for a company"""
    try:
        t = yf.Ticker(ticker)
        info = t.info
        return {
            'Sector': info.get('sector', 'N/A'),
            'Industry': info.get('industry', 'N/A')
        }
    except Exception as e:
        print(f"Error getting info for {ticker}: {e}")
        return {'Sector': 'Error', 'Industry': 'Error'}


# ======================================================================================
#                          >>> NEW: SUMMARY + CAGR HELPERS <<<
# ======================================================================================
def _prep_for_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['Period'] = d['Period'].astype(str)
    d['IsTTM'] = d['Period'].str.upper().eq('TTM')
    mask_annual = ~d['IsTTM'] & d['Period'].ne('Error')
    d.loc[mask_annual, 'PeriodDate'] = pd.to_datetime(d.loc[mask_annual, 'Period'], errors='coerce')
    d['PeriodDate'] = pd.to_datetime(d['PeriodDate'])
    d['Year'] = d['PeriodDate'].dt.year

    for col in ['Total Revenue', 'EBIT', 'EBITDA']:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors='coerce')

    # Drop explicit error rows
    d = d[d['Period'].ne('Error')]
    return d

def _pick_latest_row(g: pd.DataFrame) -> pd.Series:
    # Prefer TTM; otherwise latest annual by date
    g = g.sort_values(['IsTTM', 'PeriodDate'], ascending=[False, False])
    return g.iloc[0]

def _cagr_for_group(g: pd.DataFrame, col: str, window_years: int):
    # Use annuals only
    ann = g[~g['IsTTM'] & g['Year'].notna()].dropna(subset=[col]).sort_values('Year')
    if ann.empty or ann['Year'].nunique() < 2:
        return np.nan

    last_year = int(ann['Year'].max())
    target_start_year = last_year - window_years
    
    # Find the best available start year for the specified window
    available_start_years = ann[ann['Year'] <= target_start_year]['Year']
    if not available_start_years.empty:
        # Use the closest year to our target (most recent year <= target_start_year)
        actual_start_year = available_start_years.max()
        first = ann[ann['Year'] == actual_start_year]
    else:
        # If no data available for the requested window, return NaN
        return np.nan
    
    last = ann[ann['Year'] == last_year]
    if last.empty:
        last = ann.tail(1)

    # Convert complex numbers to real numbers if needed
    v0_raw = first[col].iloc[0]
    v1_raw = last[col].iloc[0]
    
    # Handle complex numbers by taking real part
    if isinstance(v0_raw, complex):
        v0 = float(v0_raw.real)
    else:
        v0 = float(v0_raw)
        
    if isinstance(v1_raw, complex):
        v1 = float(v1_raw.real)
    else:
        v1 = float(v1_raw)
    
    n = float(int(last['Year'].iloc[0]) - int(first['Year'].iloc[0]))

    if n <= 0 or v0 <= 0:
        return np.nan
    
    # Calculate CAGR and ensure it's a real number
    cagr = (v1 / v0) ** (1.0 / n) - 1.0
    return float(cagr.real) if isinstance(cagr, complex) else float(cagr)

def build_summary_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a single-row-per-ticker summary:
      - Latest Period (TTM preferred)
      - Revenue/EBIT/EBITDA latest
      - EBIT/EBITDA margins (latest)
      - 3Y/5Y CAGR for Revenue, EBIT, EBITDA (annuals only)
    """
    d = _prep_for_summary(raw_df)

    # Latest snapshot per ticker
    latest = (
        d.groupby('Ticker', as_index=False, group_keys=False)
         .apply(_pick_latest_row)
         .reset_index(drop=True)
    )

    # Clean + rename
    keep = ['Name','Ticker','Currency','Market','Sector','Industry','Period','IsTTM','PeriodDate',
            'Total Revenue','EBIT','EBITDA']
    latest = latest[[c for c in keep if c in latest.columns]].rename(columns={
        'Period': 'Latest Period',
        'Total Revenue':'Revenue (latest)',
        'EBIT':'EBIT (latest)',
        'EBITDA':'EBITDA (latest)'
    })

    # Margins
    if {'Revenue (latest)','EBIT (latest)'} <= set(latest.columns):
        latest['EBIT margin (latest)'] = latest['EBIT (latest)'] / latest['Revenue (latest)']
    if {'Revenue (latest)','EBITDA (latest)'} <= set(latest.columns):
        latest['EBITDA margin (latest)'] = latest['EBITDA (latest)'] / latest['Revenue (latest)']

    # CAGRs (annuals only) - 3Y only
    out = latest.copy()
    for src, label in [('Total Revenue','Revenue'), ('EBIT','EBIT'), ('EBITDA','EBITDA')]:
        if src in d.columns:
            s = d.groupby('Ticker').apply(lambda g: _cagr_for_group(g, src, 3)).rename(f'{label} CAGR 3Y')
            out = out.merge(s, on='Ticker', how='left')
    
    # Clean up any remaining complex numbers in CAGR columns
    for col in out.columns:
        if 'CAGR' in col:
            out[col] = out[col].apply(lambda x: float(x.real) if isinstance(x, complex) else x)

    # Order columns nicely
    front = ['Name','Ticker','Currency','Market','Sector','Industry','Latest Period',
             'Revenue (latest)','EBIT (latest)','EBITDA (latest)',
             'EBIT margin (latest)','EBITDA margin (latest)',
             'Revenue CAGR 3Y','EBIT CAGR 3Y','EBITDA CAGR 3Y']
    cols = [c for c in front if c in out.columns] + [c for c in out.columns if c not in front]
    out = out[cols]
    return out

# ======================================================================================
#                         MAIN PROCESSOR (minor changes marked)
# ======================================================================================
def process_companies_excel(input_file: str, output_file: str,
                            batch_size: int = 100, save_interval: int = 500,
                            add_summary: bool = True, add_chart: bool = True):
    """
    Process Excel file with company data and extract financial metrics,
    then optionally build a Summary sheet with CAGRs and a Top Growth chart.

    Expected columns in input file: Name, Ticker, Currency, Market
    """
    try:
        # Read the input Excel file
        print(f"Reading input file: {input_file}")
        df_input = pd.read_excel(input_file)

        # Validate required columns
        required_cols = ['Name', 'Ticker', 'Currency', 'Market']
        missing_cols = [col for col in required_cols if col not in df_input.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        total_companies = len(df_input)
        print(f"Total companies to process: {total_companies:,}")
        print(f"Batch size: {batch_size}, Save interval: {save_interval}")
        print("=" * 80)

        # Initialize results list and counters
        results = []
        processed_count = 0
        error_count = 0
        start_time = time.time()

        # Process companies in batches
        for idx, row in df_input.iterrows():
            company_name = row['Name']
            ticker = row['Ticker']
            currency = row['Currency']
            market = row['Market']

            try:
                # Get company info (sector, industry)
                company_info = get_company_info(ticker)

                # Get financial metrics
                financial_df = income_metrics_one_df(ticker)

                # Create records for each period
                for _, fin_row in financial_df.iterrows():
                    result_row = {
                        'Name': company_name,
                        'Ticker': ticker,
                        'Currency': currency,
                        'Market': market,
                        'Sector': company_info['Sector'],
                        'Industry': company_info['Industry'],
                        'Period': fin_row['Period'],
                        'Total Revenue': fin_row.get('Total Revenue', np.nan),
                        'EBIT': fin_row.get('EBIT', np.nan),
                        'EBITDA': fin_row.get('EBITDA', np.nan)
                    }
                    results.append(result_row)

                processed_count += 1

            except Exception as e:
                print(f"ERROR processing {company_name} ({ticker}): {e}")
                # Add error row
                error_row = {
                    'Name': company_name,
                    'Ticker': ticker,
                    'Currency': currency,
                    'Market': market,
                    'Sector': 'Error',
                    'Industry': 'Error',
                    'Period': 'Error',
                    'Total Revenue': np.nan,
                    'EBIT': np.nan,
                    'EBITDA': np.nan
                }
                results.append(error_row)
                error_count += 1

            # Progress reporting every batch_size companies
            if (idx + 1) % batch_size == 0:
                elapsed_time = time.time() - start_time
                avg_time_per_company = elapsed_time / (idx + 1)
                remaining_companies = total_companies - (idx + 1)
                estimated_remaining_time = remaining_companies * avg_time_per_company

                print(f"PROGRESS: {idx + 1:,}/{total_companies:,} companies processed "
                      f"({((idx + 1) / total_companies * 100):.1f}%)")
                print(f"  ✓ Successful: {processed_count:,}")
                print(f"  ✗ Errors: {error_count:,}")
                print(f"  ⏱️ Elapsed: {elapsed_time/60:.1f} min, "
                      f"ETA: {estimated_remaining_time/60:.1f} min")
                print(f"  📊 Records created: {len(results):,}")
                print("-" * 60)

            # Save intermediate results
            if (idx + 1) % save_interval == 0:
                intermediate_file = output_file.replace('.xlsx', f'_intermediate_{idx+1}.xlsx')
                df_temp = pd.DataFrame(results)
                df_temp.to_excel(intermediate_file, index=False)
                print(f"💾 Intermediate save: {intermediate_file}")
                print("-" * 60)

            # Add a small delay to avoid overwhelming the API
            time.sleep(0.2)  # Reduced delay for faster processing

        # Final processing summary
        total_time = time.time() - start_time
        print("=" * 80)
        print("PROCESSING COMPLETE!")
        print(f"✓ Successfully processed: {processed_count:,}/{total_companies:,} companies")
        print(f"✗ Errors encountered: {error_count:,}")
        print(f"📊 Total records created: {len(results):,}")
        print(f"⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"⚡ Average time per company: {total_time/total_companies:.2f} seconds")

        # Create DataFrame from results
        df_results = pd.DataFrame(results)

        # ==================================================================================
        #                     >>> NEW: Build summary + save multi-sheet Excel <<<
        # ==================================================================================
        if add_summary:
            df_summary = build_summary_from_raw(df_results)
        else:
            df_summary = None

        print(f"💾 Saving final results to: {output_file}")
        try:
            # Use xlsxwriter if available (charts + formatting). Fallback to openpyxl otherwise.
            try:
                import xlsxwriter
                writer = pd.ExcelWriter(output_file, engine='xlsxwriter')
                engine = 'xlsxwriter'
                print("📊 Using xlsxwriter for advanced formatting")
            except ImportError:
                print("⚠️ xlsxwriter not found, using openpyxl (basic formatting)")
                writer = pd.ExcelWriter(output_file, engine='openpyxl')
                engine = 'openpyxl'
            except Exception as e:
                print(f"⚠️ xlsxwriter error: {e}, using openpyxl")
                writer = pd.ExcelWriter(output_file, engine='openpyxl')
                engine = 'openpyxl'

            df_results.to_excel(writer, sheet_name='Raw', index=False)

            if df_summary is not None:
                # Convert CAGR and margin columns to percentage format for display
                df_summary_formatted = df_summary.copy()
                for col in df_summary_formatted.columns:
                    if 'CAGR' in col or 'margin' in col:
                        # Clean complex numbers first, then convert to percentage
                        df_summary_formatted[col] = df_summary_formatted[col].apply(
                            lambda x: float(x.real) if isinstance(x, complex) else x
                        )
                        # Convert to percentage values (multiply by 100) and round to 2 decimals
                        df_summary_formatted[col] = (df_summary_formatted[col] * 100).round(2)
                
                # Rename columns to make it clear they are percentages (fallback for non-xlsxwriter)
                if engine != 'xlsxwriter':
                    rename_dict = {}
                    for col in df_summary_formatted.columns:
                        if 'CAGR' in col or 'margin' in col:
                            if not col.endswith(' (%)'):
                                rename_dict[col] = col + ' (%)'
                    df_summary_formatted = df_summary_formatted.rename(columns=rename_dict)
                
                df_summary_formatted.to_excel(writer, sheet_name='Summary', index=False)

                if engine == 'xlsxwriter':
                    wb = writer.book
                    # Format for percentage display (values are already multiplied by 100)
                    pct_fmt = wb.add_format({'num_format': '0.00"%"', 'align': 'right'})
                    number_fmt = wb.add_format({'num_format': '#,##0', 'align': 'right'})
                    text_fmt = wb.add_format({'align': 'left'})
                    sheet = writer.sheets['Summary']
                    
                    # Apply formatting to each column
                    for j, col in enumerate(df_summary_formatted.columns):
                        width = 20 if any(k in col for k in ['margin', 'CAGR']) else 18 if '(latest)' in col else 14
                        
                        # Apply percentage formatting to margin and CAGR columns
                        if 'margin' in col or 'CAGR' in col:
                            sheet.set_column(j, j, width, pct_fmt)
                        elif '(latest)' in col:
                            sheet.set_column(j, j, width, number_fmt)
                        else:
                            sheet.set_column(j, j, width, text_fmt)

                    # Optional: Top Growth chart
                    if add_chart and 'Revenue CAGR 3Y' in df_summary_formatted.columns:
                        top = (df_summary_formatted[['Ticker','Name','Revenue CAGR 3Y']]
                               .dropna()
                               .sort_values('Revenue CAGR 3Y', ascending=False)
                               .head(20)
                               .reset_index(drop=True))
                        top_sheet_name = 'Top Growth'
                        top.to_excel(writer, sheet_name=top_sheet_name, index=False)
                        ts = writer.sheets[top_sheet_name]

                        chart = wb.add_chart({'type': 'column'})
                        # categories: Names (col 1), values: CAGR (col 2)
                        n_rows = len(top)
                        chart.add_series({
                            'name': 'Top 20 by 3Y Revenue CAGR',
                            'categories': [top_sheet_name, 1, 1, n_rows, 1],
                            'values':     [top_sheet_name, 1, 2, n_rows, 2],
                            'data_labels': {'value': True},
                        })
                        chart.set_title({'name': 'Top 20 by 3Y Revenue CAGR'})
                        chart.set_x_axis({'label_position': 'low'})
                        chart.set_y_axis({'num_format': '0.0"%"'})
                        ts.insert_chart('E2', chart)

            writer.close()
        except Exception as e:
            # If multi-sheet write fails for any reason, at least dump the raw results
            print(f"⚠️ Excel with multiple sheets failed ({e}); saving Raw only.")
            df_results.to_excel(output_file, index=False)

        print("🎉 All done!")
        return df_results if df_summary is None else (df_results, df_summary)

    except Exception as e:
        print(f"❌ CRITICAL ERROR processing file: {e}")
        # Save whatever results we have so far
        if 'results' in locals() and results:
            emergency_file = output_file.replace('.xlsx', '_emergency_save.xlsx')
            pd.DataFrame(results).to_excel(emergency_file, index=False)
            print(f"💾 Emergency save completed: {emergency_file}")
        raise


# ---- Example usage ----
if __name__ == "__main__":
    # Configuration for large dataset processing
    input_file = "Data/Test_file.xlsx"  # Input file with Name, Ticker, Currency, Market
    output_file = f"Data/Financial_Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

    # Batch processing settings
    BATCH_SIZE = 50          # Show progress every 50 companies
    SAVE_INTERVAL = 1000     # Save intermediate results every 1000 companies

    print("🚀 Starting large-scale financial data extraction...")
    print(f"📁 Input file: {input_file}")
    print(f"📁 Output file: {output_file}")
    print(f"⚙️ Batch size: {BATCH_SIZE}")
    print(f"💾 Save interval: {SAVE_INTERVAL}")

    try:
        # Process the companies with batch settings
        res = process_companies_excel(
            input_file=input_file,
            output_file=output_file,
            batch_size=BATCH_SIZE,
            save_interval=SAVE_INTERVAL,
            add_summary=True,
            add_chart=True
        )

        # Final summary prints
        if isinstance(res, tuple):
            results_df, summary_df = res
        else:
            results_df, summary_df = res, None

        print("\n" + "=" * 80)
        print("📈 FINAL SUMMARY:")
        print(f"🏢 Unique companies processed: {results_df['Name'].nunique():,}")
        print(f"📊 Total financial records: {len(results_df):,}")
        print(f"🌍 Markets covered: {results_df['Market'].nunique()}")
        print(f"🏭 Sectors covered: {results_df['Sector'].nunique()}")

        # Show breakdown by market
        print("\n📍 Records by Market:")
        market_summary = results_df['Market'].value_counts()
        for market, count in market_summary.head(10).items():
            print(f"  {market}: {count:,}")

        # Show breakdown by sector
        print("\n🏭 Records by Sector:")
        sector_summary = results_df['Sector'].value_counts()
        for sector, count in sector_summary.head(10).items():
            print(f"  {sector}: {count:,}")

        if summary_df is not None:
            print("\n✅ Summary sheet (with margins & CAGRs) created.")

        print(f"\n✅ Process completed successfully!")
        print(f"📁 Final results saved to: {output_file}")

    except KeyboardInterrupt:
        print("\n⚠️ Process interrupted by user. Intermediate files may be available.")
    except Exception as e:
        print(f"\n❌ Process failed with error: {e}")
        print("Check for emergency save files in the output directory.")
