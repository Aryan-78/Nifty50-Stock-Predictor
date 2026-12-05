# Nifty50 Stock Predictor

The question I'm trying to answer: if I look at a Nifty 50 stock today, can I tell whether it will go up 7% or more over the next two weeks?

Two weeks here means about 9 trading days. A 7% jump in that time is rare. It happens in roughly 1 out of 9 windows, so this is a "find the few good ones" problem more than a "predict up or down" problem.

The data is 21 years of NSE daily prices (2000–2021) for the Nifty 50 stocks. I took it from the [NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data) dataset on Kaggle. It's in `archive/`, one CSV per stock plus `stock_metadata.csv` with the company list.

Later this also give me confidence to create `Fyers API Wrapper` which uses momentum strategy to create automated trading. 

## How the code is set up

Every step logs what it's doing to `allLogs.log`, tagged with the script name, so when something goes wrong you can see which stock and which step it was.

The code runs the same on Windows, macOS and Linux. File paths are built with `os.path` and `pathlib` instead of hardcoded slashes, and each script finds the project root on its own, so you can run `main.py` for the whole pipeline or any single script by itself.

The project is open source under the MIT license. Anyone can download it, run it and change it.

## Where it stands

On the 2017–2021 test set the model gets about 0.66 ROC-AUC. Around 40% of the stocks it flags actually go up 7%. So there is some signal, but not a lot.

I also ran a quick backtest outside this repo: every 10 trading days, buy the model's top 10 picks, hold them 9 days, and pay 0.25% per round trip. Over Jan 2017 to Apr 2021 that made 57.9% in total, or about 11.1% a year (Sharpe 0.44). Just holding all the stocks made 12.4% a year (Sharpe 0.71). The model leans towards volatile stocks, which adds risk without adding return, and the trading costs eat most of what's left.

Things I know are wrong or missing:

- Many of the 23 features say the same thing. In my tests 7 of them did as well as all 23. ATR ratio does most of the work.
- The stock list is today's Nifty 50, so companies that dropped out of the index aren't in the data.
- INFRATEL is in the company list but has no CSV, so it gets skipped with an error in the log.

## Running it

You need Python with `pandas`, `numpy`, `scikit-learn` and `xgboost`.

```bash
pip install pandas numpy scikit-learn xgboost
python main.py
```

Run it from the project root. The grid search tries 324 parameter combinations with 5 folds each, so training takes a while. Logs go to `allLogs.log`.

## What I want to try next

- Cut the feature list down to the ones that actually help.
- Add market context, like the Nifty index return or each stock's return relative to it. A lot of 7% moves come from the whole market moving.
- Only act on the model's most confident picks instead of using a 0.5 cutoff, and try selling early once a stock hits +7%.