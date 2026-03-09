# Financial Data Pipeline & Anomaly Detector

An automated ETL pipeline that ingests NSE equity data, cleans it, and flags statistically anomalous price and volume events. Designed to be run from the command line and easily extended to new tickers.

## What it does

1. **Ingests** live OHLCV data for any NSE/BSE ticker via Yahoo Finance
2. **Cleans** the raw data - removes duplicates, nulls, and bad OHLC values, and logs every transformation
3. **Detects anomalies** using a rolling z-score on close price and a 2x average threshold on volume
4. **Outputs** a flagged events CSV and a price/volume chart per ticker

## Sample Output

| Stock | Period | Flagged Events | Price Anomalies | Volume Spikes |
|-------|--------|---------------|-----------------|---------------|
| RELIANCE.NS | Mar 2025 - Mar 2026 | 9 | 6 | 7 |
| INFY.NS | Mar 2025 - Mar 2026 | 14 | 0 | 14 |
| TCS.NS | Mar 2025 - Mar 2026 | 2 | 2 | 2 |

### RELIANCE.NS
![RELIANCE chart](output/chart_RELIANCE_NS.png)

### INFY.NS
![INFY chart](output/chart_INFY_NS.png)

### TCS.NS
![TCS chart](output/chart_TCS_NS.png)

## Anomaly Detection Method

**Price anomaly** - rolling z-score over a 20-day window. A day is flagged if:

```
z = (close - 20d_mean) / 20d_std  >  3.0
```

**Volume spike** - flagged if daily volume exceeds 2x the 20-day rolling average.

When both trigger on the same day (purple star on chart), it typically indicates a real market event such as earnings, index rebalancing, or large institutional activity.

## Installation

```bash
git clone https://github.com/yourusername/financial-data-pipeline.git
cd financial-data-pipeline
pip install -r requirements.txt
```

## Usage

```bash
# Single ticker
python pipeline.py --ticker RELIANCE.NS

# Multiple tickers
python pipeline.py --tickers RELIANCE.NS TCS.NS INFY.NS

# Custom window and threshold
python pipeline.py --ticker RELIANCE.NS --window 30 --threshold 2.5

# Change data period (1mo 3mo 6mo 1y 2y 5y)
python pipeline.py --ticker TCS.NS --period 2y
```

## Output Files

```
data/
  raw_RELIANCE_NS.csv        # raw downloaded data
  clean_RELIANCE_NS.csv      # cleaned data

output/
  anomalies_RELIANCE_NS.csv  # flagged events with z-score and daily return
  chart_RELIANCE_NS.png      # price and volume chart

logs/
  cleaning_log.txt           # full transformation log with timestamps
```

## Project Structure

```
financial-data-pipeline/
├── pipeline.py
├── requirements.txt
├── README.md
├── data/
├── output/
└── logs/
```

## Tech Stack

- **Python** - pandas, numpy, matplotlib
- **yfinance** - live NSE/BSE data ingestion
- **argparse** - CLI interface
- **logging** - structured transformation logs
