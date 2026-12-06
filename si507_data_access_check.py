"""SI 507 proposal data-access pilot: run locally with internet access.
Install: pip install pandas yfinance requests
"""
from pathlib import Path
import pandas as pd
import yfinance as yf

OUT = Path('si507_data_pilot')
OUT.mkdir(exist_ok=True)
TICKERS = ['AAPL','MSFT','NVDA','JPM','BAC','GS','XOM','CVX','JNJ','UNH','AMZN','HD']
START, END = '2024-01-01', '2026-01-01'  # end is exclusive
SECTOR_URL = 'https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv'
FRED_IDS = ['VIXCLS', 'DGS10', 'T10Y2Y', 'BAMLH0A0HYM2']

def report(name, fn):
    print(f'\n=== {name} ===')
    try:
        return fn()
    except Exception as exc:
        print(f'FAILED: {type(exc).__name__}: {exc}')
        return None

def get_sectors():
    s = pd.read_csv(SECTOR_URL)
    required = {'Symbol','Security','GICS Sector','GICS Sub-Industry'}
    assert required.issubset(s.columns), f'Missing columns: {required-set(s.columns)}'
    matched = s[s['Symbol'].isin(TICKERS)].copy()
    matched.to_csv(OUT/'sector_sample.csv', index=False)
    print('Total rows:',len(s),'Sector categories:',s['GICS Sector'].nunique())
    print('Matched:',len(matched),'of',len(TICKERS))
    print(matched[['Symbol','GICS Sector']].to_string(index=False))
    print('Unmatched:',sorted(set(TICKERS)-set(matched['Symbol'])))
    return matched

def get_prices():
    raw = yf.download(TICKERS,start=START,end=END,interval='1d',auto_adjust=True,progress=False,threads=False)
    assert raw is not None and not raw.empty, 'No prices downloaded'
    close = raw['Close']
    if isinstance(close,pd.Series): close = close.to_frame()
    close = close.reindex(columns=TICKERS)
    close.to_csv(OUT/'adjusted_close_sample.csv',index_label='Date')
    print('Dates:',len(close),'Range:',close.index.min(), 'to',close.index.max())
    print('Non-null observations by ticker:\n',close.notna().sum().to_string())
    print('Missing fractions:\n',close.isna().mean().round(3).to_string())
    returns = close.pct_change(fill_method=None)
    returns.to_csv(OUT/'daily_returns_sample.csv',index_label='Date')
    corr = returns.corr(min_periods=100)
    corr.to_csv(OUT/'correlation_sample.csv')
    print('Non-null off-diagonal correlations:',int(corr.notna().sum().sum()-corr.shape[0]))
    print('Correlations >= 0.65:',int(((corr>=0.65).sum().sum()-corr.shape[0])//2))
    return close

def get_fred():
    data=[]
    for series in FRED_IDS:
        url=f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}'
        df=pd.read_csv(url)
        date_col=df.columns[0]
        assert series in df.columns, f'{series}: unexpected columns {list(df.columns)}'
        df[date_col]=pd.to_datetime(df[date_col],errors='coerce')
        df[series]=pd.to_numeric(df[series],errors='coerce')
        df=df.rename(columns={date_col:'Date'}).set_index('Date')[[series]]
        df=df.loc[(df.index >= pd.Timestamp(START)) & (df.index < pd.Timestamp(END))]
        print(series,'rows:',len(df),'valid:',int(df[series].notna().sum()),'missing:',int(df[series].isna().sum()))
        data.append(df)
    macro=pd.concat(data,axis=1)
    macro.to_csv(OUT/'macro_sample.csv',index_label='Date')
    return macro

if __name__=='__main__':
    sectors=report('SECTORS',get_sectors)
    prices=report('ADJUSTED PRICES AND CORRELATIONS',get_prices)
    macro=report('FRED MACRO',get_fred)
    if prices is not None and macro is not None:
        overlap=prices.index.intersection(macro.index)
        print('\n=== DATE ALIGNMENT ===')
        print('Common date rows:',len(overlap))
        print('Non-missing macro observations on stock dates:')
        print(macro.reindex(prices.index).notna().sum().to_string())
    print('\nSaved pilot CSVs in:',OUT.resolve())
    print('Status:', 'ALL THREE SOURCES READ' if all(x is not None for x in [sectors,prices,macro]) else 'SOME SOURCES FAILED; SEE OUTPUT')
