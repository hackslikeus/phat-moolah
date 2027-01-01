import json
import os
import sqlite3
import time
from datetime import datetime, timedelta

from flask import Flask, jsonify, render_template_string, request
import numpy as np
import pandas as pd
import yfinance as yf

# Optional TensorFlow import with clean fallback if running on lightweight hardware
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, LSTM
    from tensorflow.keras.models import Sequential
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYMBOLS_FILE = os.path.join(BASE_DIR, "symbols.json")
DB_FILE = os.path.join(BASE_DIR, "market_cache.db")

DEFAULT_SYMBOLS = [
    {"symbol": "AAPL", "name": "Apple Inc."},
    {"symbol": "MSFT", "name": "Microsoft Corp."},
    {"symbol": "NVDA", "name": "NVIDIA Corp."},
    {"symbol": "AMZN", "name": "Amazon.com Inc."},
    {"symbol": "GOOGL", "name": "Alphabet Inc."},
    {"symbol": "META", "name": "Meta Platforms Inc."},
    {"symbol": "TSLA", "name": "Tesla Inc."},
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF"}
]

INDEX_TICKERS = [
    {"label": "Dow Jones", "symbol": "^DJI", "format": "price"},
    {"label": "S&P 500", "symbol": "^GSPC", "format": "price"},
    {"label": "Nasdaq", "symbol": "^IXIC", "format": "price"},
    {"label": "Russell 2000", "symbol": "^RUT", "format": "price"},
    {"label": "NYSE", "symbol": "^NYA", "format": "price"},
    {"label": "Gold (GLD)", "symbol": "GLD", "format": "price"},
    {"label": "10-Yr Treasury", "symbol": "^TNX", "format": "yield"}
]

INDEX_LEADERS = {
    "Dow Jones": {
        "tickers": [
            "JPM", "BA", "CAT", "WMT", "KO", "DIS", "NKE", "XOM", "CVX",
            "PG", "JNJ", "MRK", "UNH", "GS", "HD", "CRM", "IBM", "AXP", "V"
        ]
    },
    "S&P 500": {
        "tickers": [
            "F", "BAC", "T", "PFE", "FCX", "WFC", "C", "UBER", "ORCL",
            "CCL", "GM", "CVS", "BMY", "DAL", "KMI", "SLB", "HAL", "MO"
        ]
    },
    "Nasdaq": {
        "tickers": [
            "NVDA", "TSLA", "AAPL", "AMD", "INTC", "PLTR", "AMZN",
            "GOOGL", "META", "MSFT", "CSCO", "AAL"
        ]
    },
    "Russell 2000": {
        "tickers": [
            "IONQ", "SOFI", "RKLB", "MARA", "PLUG", "RIVN", "SMCI", "CLSK"
        ]
    },
    "NYSE": {
        "tickers": [
            "NIO", "SNAP", "VALE", "BABA", "NU", "PBR", "NOK", "PL",
            "SHOP", "SNOW", "SQ", "RBLX", "TWLO", "SPOT", "ABEV", "ITUB"
        ]
    }
}


def ensure_symbols_file():
    if not os.path.exists(SYMBOLS_FILE):
        with open(SYMBOLS_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_SYMBOLS, f, indent=2)


def load_symbols():
    ensure_symbols_file()
    try:
        with open(SYMBOLS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            return data
    except Exception:
        pass
    return DEFAULT_SYMBOLS


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS api_cache (
            cache_key TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def get_cached(key, max_age_seconds=300):
    try:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("SELECT payload, updated_at FROM api_cache WHERE cache_key = ?", (key,))
        row = cur.fetchone()
        conn.close()
        if row and (time.time() - row[1]) < max_age_seconds:
            return json.loads(row[0])
    except Exception:
        pass
    return None


def set_cached(key, payload_obj):
    try:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute(
            "REPLACE INTO api_cache (cache_key, payload, updated_at) VALUES (?, ?, ?)",
            (key, json.dumps(payload_obj), time.time())
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def format_volume(vol):
    if vol is None or np.isnan(vol):
        return "0"
    vol = float(vol)
    if vol >= 1_000_000_000:
        return f"{vol / 1_000_000_000:.2f}B"
    if vol >= 1_000_000:
        return f"{vol / 1_000_000:.2f}M"
    if vol >= 1_000:
        return f"{vol / 1_000:.1f}K"
    return f"{int(vol)}"


def fetch_quote_pair(ticker_symbol):
    t = yf.Ticker(ticker_symbol)
    hist = t.history(period="5d", interval="1d")
    if hist is None or len(hist) < 1:
        return None
    last_close = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else last_close
    last_vol = float(hist["Volume"].iloc[-1]) if "Volume" in hist else 0.0
    change = last_close - prev_close
    pct = ((change / prev_close) * 100.0) if prev_close else 0.0
    return {
        "price": last_close,
        "prev_close": prev_close,
        "change": change,
        "pct": pct,
        "volume": last_vol
    }


@app.route("/api/symbols")
def api_symbols():
    return jsonify({"symbols": load_symbols()})


@app.route("/api/overview")
def api_overview():
    cached = get_cached("market_overview_v3", max_age_seconds=300)
    if cached:
        return jsonify(cached)

    indexes_out = []
    for item in INDEX_TICKERS:
        q = fetch_quote_pair(item["symbol"])
        if q:
            val_str = f"{q['price']:.2f}%" if item["format"] == "yield" else f"{q['price']:,.2f}"
            indexes_out.append({
                "label": item["label"],
                "symbol": item["symbol"],
                "display_price": val_str,
                "pct": round(q["pct"], 2),
                "direction": "up" if q["pct"] >= 0 else "down"
            })
        else:
            indexes_out.append({
                "label": item["label"],
                "symbol": item["symbol"],
                "display_price": "--",
                "pct": 0.0,
                "direction": "up"
            })

    all_leaders = sorted({
        sym
        for cfg in INDEX_LEADERS.values()
        for sym in cfg["tickers"]
    })
    leader_stats = {}
    try:
        batch_df = yf.download(
            tickers=" ".join(all_leaders),
            period="5d",
            interval="1d",
            group_by="ticker",
            progress=False,
            threads=True
        )
        for sym in all_leaders:
            try:
                sub = batch_df[sym].dropna(subset=["Close"])
                if len(sub) >= 1:
                    c_last = float(sub["Close"].iloc[-1])
                    c_prev = float(sub["Close"].iloc[-2]) if len(sub) >= 2 else c_last
                    vol = float(sub["Volume"].iloc[-1]) if "Volume" in sub else 0.0
                    pct = ((c_last - c_prev) / c_prev * 100.0) if c_prev else 0.0
                    leader_stats[sym] = {
                        "symbol": sym,
                        "volume": vol,
                        "volume_str": format_volume(vol),
                        "pct": round(pct, 2),
                        "direction": "up" if pct >= 0 else "down"
                    }
            except Exception:
                continue
    except Exception:
        pass

    actives_out = []
    used_symbols = set()
    for item in INDEX_TICKERS:
        lbl = item["label"]
        if lbl in ("Gold (GLD)", "10-Yr Treasury"):
            actives_out.append({
                "index_label": lbl,
                "na": True
            })
            continue

        cfg = INDEX_LEADERS.get(lbl, {})
        ticker_pool = cfg.get("tickers", [])
        candidates = [
            leader_stats[s]
            for s in ticker_pool
            if s in leader_stats and s not in used_symbols
        ]
        if not candidates:
            candidates = [leader_stats[s] for s in ticker_pool if s in leader_stats]

        if candidates:
            top_active = max(candidates, key=lambda x: x["volume"])
            used_symbols.add(top_active["symbol"])
            actives_out.append({
                "index_label": lbl,
                "na": False,
                "symbol": top_active["symbol"],
                "volume_str": top_active["volume_str"],
                "pct": top_active["pct"],
                "direction": top_active["direction"]
            })
        else:
            actives_out.append({
                "index_label": lbl,
                "na": True
            })

    payload = {
        "indexes": indexes_out,
        "actives": actives_out,
        "refreshed": datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
    }
    set_cached("market_overview_v3", payload)
    return jsonify(payload)


@app.route("/api/history")
def api_history():
    symbol = request.args.get("symbol", "AAPL").upper().strip()
    range_key = request.args.get("range", "1D").upper().strip()

    range_map = {
        "1D": ("1d", "5m", "%b %d, %I:%M %p"),
        "5D": ("5d", "30m", "%b %d, %I:%M %p"),
        "1M": ("1mo", "1d", "%Y-%m-%d"),
        "6M": ("6mo", "1d", "%Y-%m-%d"),
        "1Y": ("1y", "1d", "%Y-%m-%d")
    }
    period, interval, dt_fmt = range_map.get(range_key, ("1d", "5m", "%b %d, %I:%M %p"))
    cache_key = f"hist_{symbol}_{range_key}"
    cached = get_cached(cache_key, max_age_seconds=180)
    if cached:
        return jsonify(cached)

    try:
        t = yf.Ticker(symbol)
        df = t.history(period=period, interval=interval)
        if df is None or df.empty:
            return jsonify({"error": f"No historical data returned for {symbol}."}), 404

        points = []
        for idx, row in df.iterrows():
            if pd.isna(row["Close"]):
                continue
            points.append({
                "time": idx.strftime(dt_fmt),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
                "volume_str": format_volume(row["Volume"])
            })

        first_close = points[0]["open"] if points else 0.0
        last_close = points[-1]["close"] if points else 0.0
        pct = ((last_close - first_close) / first_close * 100.0) if first_close else 0.0

        payload = {
            "symbol": symbol,
            "range": range_key,
            "current_price": round(last_close, 2),
            "pct": round(pct, 2),
            "direction": "up" if pct >= 0 else "down",
            "points": points
        }
        set_cached(cache_key, payload)
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict")
def api_predict():
    symbol = request.args.get("symbol", "AAPL").upper().strip()
    cache_key = f"pred_{symbol}"
    cached = get_cached(cache_key, max_age_seconds=900)
    if cached:
        return jsonify(cached)

    try:
        t = yf.Ticker(symbol)
        df = t.history(period="1y", interval="1d").dropna(subset=["Close"])
        if len(df) < 45:
            return jsonify({"error": "Insufficient history for predictive modeling."}), 400

        closes = df["Close"].values.astype(np.float32)
        dates = [idx.strftime("%Y-%m-%d") for idx in df.index]
        last_price = float(closes[-1])

        lookback = 15
        forecast_days = 7

        if TF_AVAILABLE:
            tf.random.set_seed(42)
            np.random.seed(42)

            c_min, c_max = float(closes.min()), float(closes.max())
            denom = (c_max - c_min) if (c_max - c_min) > 1e-6 else 1.0
            scaled = (closes - c_min) / denom

            X, y = [], []
            for i in range(lookback, len(scaled)):
                X.append(scaled[i - lookback:i])
                y.append(scaled[i])
            X = np.array(X).reshape((-1, lookback, 1))
            y = np.array(y)

            model = Sequential([
                LSTM(24, input_shape=(lookback, 1)),
                Dense(1)
            ])
            model.compile(optimizer="adam", loss="mse")
            model.fit(X, y, epochs=12, batch_size=16, verbose=0)

            window = scaled[-lookback:].tolist()
            preds_scaled = []
            for _ in range(forecast_days):
                inp = np.array(window[-lookback:], dtype=np.float32).reshape((1, lookback, 1))
                nxt = float(model.predict(inp, verbose=0)[0][0])
                preds_scaled.append(nxt)
                window.append(nxt)

            predicted_prices = [round(p * denom + c_min, 2) for p in preds_scaled]
            engine_label = "TensorFlow LSTM (1Y Daily)"
        else:
            recent = closes[-30:]
            slope = float(np.polyfit(np.arange(len(recent)), recent, 1)[0])
            predicted_prices = [round(last_price + slope * (d + 1), 2) for d in range(forecast_days)]
            engine_label = "Linear Trend Fallback (Install TensorFlow for LSTM)"

        last_dt = df.index[-1]
        future_dates = []
        step_dt = last_dt
        while len(future_dates) < forecast_days:
            step_dt += timedelta(days=1)
            if step_dt.weekday() < 5:
                future_dates.append(step_dt.strftime("%Y-%m-%d"))

        target_7d = predicted_prices[-1]
        expected_pct = ((target_7d - last_price) / last_price * 100.0) if last_price else 0.0

        hist_tail = [
            {"date": dates[-30 + i], "price": round(float(closes[-30 + i]), 2)}
            for i in range(30)
        ]
        forecast_series = [
            {"date": future_dates[i], "price": predicted_prices[i]}
            for i in range(forecast_days)
        ]

        payload = {
            "symbol": symbol,
            "engine": engine_label,
            "last_price": round(last_price, 2),
            "target_7d": round(target_7d, 2),
            "expected_pct": round(expected_pct, 2),
            "direction": "up" if expected_pct >= 0 else "down",
            "history": hist_tail,
            "forecast": forecast_series
        }
        set_cached(cache_key, payload)
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<title>Market &amp; Portfolio Tracker</title>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://www.w3schools.com/w3css/6/w3.css">
<link rel="stylesheet" href="https://www.w3schools.com/lib/w3-theme-black.css">
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  html, body {
    height: 100%;
    margin: 0;
    background-color: #141414;
    color: #f1f1f1;
    display: flex;
    flex-direction: column;
    font-family: 'Roboto', sans-serif;
  }
  .jumbotron-wrap {
    flex: 1 0 auto;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 16px 12px;
    background: radial-gradient(circle at top, #262626 0%, #121212 100%);
  }
  .carousel-stage {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    max-width: 1020px;
    width: 100%;
    margin: 0 auto;
  }
  .nav-arrow {
    background-color: #2a2a2a;
    color: #ffffff;
    border: 1px solid #444;
    border-radius: 50%;
    width: 48px;
    height: 48px;
    min-width: 48px;
    font-size: 20px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: background-color 0.2s, transform 0.15s;
  }
  .nav-arrow:hover {
    background-color: #444;
    transform: scale(1.06);
  }
  .phase-slide {
    display: none;
    width: 100%;
    animation: fadeIn 0.28s ease;
  }
  .phase-slide.active {
    display: block;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .phase-prompt {
    text-align: center;
    color: #e0e0e0;
    font-size: 1.45rem;
    font-weight: 500;
    margin-bottom: 14px;
    letter-spacing: 0.4px;
  }
  .pair-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 16px;
    width: 100%;
  }
  .picker-grid {
    display: grid;
    grid-template-columns: 230px 1fr;
    gap: 16px;
    width: 100%;
  }
  @media (max-width: 720px) {
    .picker-grid {
      grid-template-columns: 1fr;
    }
  }
  .noir-card {
    background-color: #1e1e1e;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 18px;
    min-height: 335px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
  }
  .noir-card h4 {
    width: 100%;
    margin-top: 0;
    margin-bottom: 10px;
    font-weight: 500;
    color: #e0e0e0;
    border-bottom: 1px solid #2e2e2e;
    padding-bottom: 8px;
  }
  .meta-box {
    width: 100%;
    padding: 8px 12px;
    background-color: #141414;
    border: 1px solid #333;
    border-radius: 8px;
    font-size: 0.93rem;
    color: #d0d0d0;
  }
  .market-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 4px;
    border-bottom: 1px solid #242424;
    font-size: 0.93rem;
  }
  .market-row:last-child {
    border-bottom: none;
  }
  .row-label {
    color: #bdbdbd;
    font-weight: 500;
    text-align: left;
  }
  .row-val {
    display: flex;
    align-items: center;
    gap: 8px;
    font-variant-numeric: tabular-nums;
  }
  .up-color {
    color: #4caf50;
    font-weight: 500;
  }
  .down-color {
    color: #ef5350;
    font-weight: 500;
  }
  .na-color {
    color: #787878;
    font-style: italic;
  }
  .symbol-listbox {
    width: 100%;
    flex: 1 1 auto;
    background-color: #141414;
    color: #f1f1f1;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 6px;
    font-size: 0.95rem;
    outline: none;
  }
  .symbol-listbox option {
    padding: 8px 10px;
    border-radius: 4px;
    cursor: pointer;
  }
  .symbol-listbox option:checked {
    background-color: #2f3b44;
    color: #ffffff;
  }
  .range-bar {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    justify-content: center;
    margin-bottom: 8px;
  }
  .range-btn {
    background-color: #141414;
    color: #bdbdbd;
    border: 1px solid #333;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.85rem;
    cursor: pointer;
    transition: all 0.15s;
  }
  .range-btn:hover {
    border-color: #666;
    color: #fff;
  }
  .range-btn.active {
    background-color: #2e2e2e;
    color: #fff;
    border-color: #888;
    font-weight: 500;
  }
  .chart-wrap {
    position: relative;
    width: 100%;
    height: 205px;
    background-color: #141414;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 8px;
  }
  .phase-dots {
    display: flex;
    justify-content: center;
    gap: 10px;
    margin-top: 16px;
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background-color: #444;
    cursor: pointer;
    transition: background-color 0.2s;
  }
  .dot.active {
    background-color: #e0e0e0;
  }
  .footer-meta {
    text-align: center;
    margin-top: 12px;
    font-size: 0.9rem;
    color: #9e9e9e;
  }
</style>
</head>
<body>

<main class="jumbotron-wrap">
  <div class="carousel-stage">
    <button id="prevSlideBtn" class="nav-arrow" onclick="turnCarousel(-1)" aria-label="Previous Phase">&#10094;</button>

    <!-- PHASE 1: Market Indexes & Most Active -->
    <section id="phase1" class="phase-slide active">
      <div class="phase-prompt">Market Overview &amp; Active Movers</div>
      <div class="pair-grid">
        <!-- Card 1: Benchmarks -->
        <div class="noir-card">
          <h4>Indexes, Gold &amp; 10-Yr Yield</h4>
          <div class="meta-box" id="indexListBox">
            <div style="color:#888;padding:24px 0;">Loading market benchmarks...</div>
          </div>
          <div style="font-size:0.84rem;color:#888;">vs. Previous Close</div>
        </div>

        <!-- Card 2: Most Active per Index -->
        <div class="noir-card">
          <h4>Most Active by Index</h4>
          <div class="meta-box" id="activeListBox">
            <div style="color:#888;padding:24px 0;">Loading volume leaders...</div>
          </div>
          <div style="font-size:0.84rem;color:#888;">Volume &amp; Daily Change</div>
        </div>
      </div>
    </section>

    <!-- PHASE 2: Historical Trading Chart -->
    <section id="phase2" class="phase-slide">
      <div class="phase-prompt">Historical Stock Performance</div>
      <div class="picker-grid">
        <!-- Left Picker Card -->
        <div class="noir-card">
          <h4>Watchlist (symbols.json)</h4>
          <select id="histSymbolSelect" class="symbol-listbox" size="8" onchange="onHistSymbolChange()"></select>
          <div style="font-size:0.82rem;color:#888;margin-top:8px;">Select symbol to inspect</div>
        </div>

        <!-- Right Interactive Chart Card -->
        <div class="noir-card">
          <h4 id="histCardTitle">AAPL — Historical Chart</h4>
          <div style="width:100%;display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;padding:0 4px;">
            <span id="histPriceHeader" style="font-size:1.15rem;font-weight:700;">--</span>
            <div class="range-bar">
              <button class="range-btn active" data-range="1D" onclick="setHistRange('1D', this)">1D</button>
              <button class="range-btn" data-range="5D" onclick="setHistRange('5D', this)">5D</button>
              <button class="range-btn" data-range="1M" onclick="setHistRange('1M', this)">1M</button>
              <button class="range-btn" data-range="6M" onclick="setHistRange('6M', this)">6M</button>
              <button class="range-btn" data-range="1Y" onclick="setHistRange('1Y', this)">1Y</button>
            </div>
          </div>
          <div class="chart-wrap">
            <canvas id="histChartCanvas"></canvas>
          </div>
          <div style="font-size:0.82rem;color:#888;margin-top:6px;">Hover over chart for OHLC &amp; Volume</div>
        </div>
      </div>
    </section>

    <!-- PHASE 3: TensorFlow Predictive Modeling -->
    <section id="phase3" class="phase-slide">
      <div class="phase-prompt">TensorFlow Price Forecast (7-Day)</div>
      <div class="picker-grid">
        <!-- Left Picker Card -->
        <div class="noir-card">
          <h4>Watchlist (symbols.json)</h4>
          <select id="predSymbolSelect" class="symbol-listbox" size="8" onchange="onPredSymbolChange()"></select>
          <div style="font-size:0.82rem;color:#888;margin-top:8px;">Select symbol to forecast</div>
        </div>

        <!-- Right Forecast Card -->
        <div class="noir-card">
          <h4 id="predCardTitle">AAPL — LSTM Projection</h4>
          <div style="width:100%;display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;padding:0 4px;font-size:0.95rem;">
            <span id="predSummaryLeft">Current: --</span>
            <span id="predSummaryRight">7D Target: --</span>
          </div>
          <div class="chart-wrap">
            <canvas id="predChartCanvas"></canvas>
          </div>
          <div id="predEngineNote" style="font-size:0.82rem;color:#888;margin-top:6px;">Model: TensorFlow LSTM</div>
        </div>
      </div>
    </section>

    <button id="nextSlideBtn" class="nav-arrow" onclick="turnCarousel(1)" aria-label="Next Phase">&#10095;</button>
  </div>

  <!-- Phase Progress Dots -->
  <div class="phase-dots">
    <span id="dot1" class="dot active" onclick="goToPhase(1)"></span>
    <span id="dot2" class="dot" onclick="goToPhase(2)"></span>
    <span id="dot3" class="dot" onclick="goToPhase(3)"></span>
  </div>

  <!-- Refresh Status Footer -->
  <div class="footer-meta">
    <span id="lastRefreshedText">Syncing market data...</span>
  </div>
</main>

<script>
var currentPhase = 1;
var currentRange = '1D';
var histChart = null;
var predChart = null;

function updateCarouselUI() {
  for (var p = 1; p <= 3; p++) {
    document.getElementById('phase' + p).classList.toggle('active', p === currentPhase);
    document.getElementById('dot' + p).classList.toggle('active', p === currentPhase);
  }
}

function turnCarousel(delta) {
  currentPhase += delta;
  if (currentPhase > 3) { currentPhase = 1; }
  if (currentPhase < 1) { currentPhase = 3; }
  updateCarouselUI();
}

function goToPhase(phaseNum) {
  currentPhase = phaseNum;
  updateCarouselUI();
}

function arrowHtml(direction, pct) {
  var isUp = direction === 'up';
  var cls = isUp ? 'up-color' : 'down-color';
  var tri = isUp ? '&#9650;' : '&#9660;';
  var sign = isUp ? '+' : '';
  return '<span class="' + cls + '">' + tri + ' ' + sign + pct.toFixed(2) + '%</span>';
}

function loadOverview() {
  fetch('/api/overview')
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.indexes) {
        var idxHtml = data.indexes.map(function(item) {
          return '<div class="market-row">' +
            '<span class="row-label">' + item.label + '</span>' +
            '<span class="row-val"><strong>' + item.display_price + '</strong> ' + arrowHtml(item.direction, item.pct) + '</span>' +
          '</div>';
        }).join('');
        document.getElementById('indexListBox').innerHTML = idxHtml;
      }

      if (data.actives) {
        var actHtml = data.actives.map(function(item) {
          if (item.na) {
            return '<div class="market-row">' +
              '<span class="row-label">' + item.index_label + '</span>' +
              '<span class="na-color">n/a</span>' +
            '</div>';
          }
          return '<div class="market-row">' +
            '<span class="row-label">' + item.index_label + ' <small style="color:#888;">(' + item.symbol + ')</small></span>' +
            '<span class="row-val"><span style="color:#bdbdbd;">Vol ' + item.volume_str + '</span> ' + arrowHtml(item.direction, item.pct) + '</span>' +
          '</div>';
        }).join('');
        document.getElementById('activeListBox').innerHTML = actHtml;
      }

      if (data.refreshed) {
        document.getElementById('lastRefreshedText').textContent = 'Last Updated: ' + data.refreshed;
      }
    })
    .catch(function(err) {
      console.error('Overview load error:', err);
    });
}

function loadSymbols() {
  fetch('/api/symbols')
    .then(function(r) { return r.json(); })
    .then(function(data) {
      var list = data.symbols || [];
      var s1 = document.getElementById('histSymbolSelect');
      var s2 = document.getElementById('predSymbolSelect');
      s1.innerHTML = '';
      s2.innerHTML = '';
      list.forEach(function(item, idx) {
        var label = item.symbol + ' — ' + item.name;
        var opt1 = new Option(label, item.symbol, idx === 0, idx === 0);
        var opt2 = new Option(label, item.symbol, idx === 0, idx === 0);
        s1.add(opt1);
        s2.add(opt2);
      });
      if (list.length > 0) {
        loadHistoryChart(list[0].symbol, currentRange);
        loadPredictChart(list[0].symbol);
      }
    });
}

function setHistRange(rng, btnEl) {
  currentRange = rng;
  document.querySelectorAll('.range-btn').forEach(function(b) { b.classList.remove('active'); });
  btnEl.classList.add('active');
  var sym = document.getElementById('histSymbolSelect').value || 'AAPL';
  loadHistoryChart(sym, currentRange);
}

function onHistSymbolChange() {
  var sym = document.getElementById('histSymbolSelect').value;
  loadHistoryChart(sym, currentRange);
}

function loadHistoryChart(symbol, rangeKey) {
  document.getElementById('histCardTitle').textContent = symbol + ' — ' + rangeKey + ' Historical';
  fetch('/api/history?symbol=' + encodeURIComponent(symbol) + '&range=' + encodeURIComponent(rangeKey))
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error || !data.points) { return; }
      var isUp = data.direction === 'up';
      var lineColor = isUp ? '#4caf50' : '#ef5350';
      document.getElementById('histPriceHeader').innerHTML =
        '$' + data.current_price.toFixed(2) + ' ' + arrowHtml(data.direction, data.pct);

      var labels = data.points.map(function(p) { return p.time; });
      var closes = data.points.map(function(p) { return p.close; });
      var rawPoints = data.points;

      var ctx = document.getElementById('histChartCanvas').getContext('2d');
      if (histChart) { histChart.destroy(); }

      histChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: labels,
          datasets: [{
            label: symbol,
            data: closes,
            borderColor: lineColor,
            backgroundColor: isUp ? 'rgba(76, 175, 80, 0.12)' : 'rgba(239, 83, 80, 0.12)',
            borderWidth: 2,
            pointRadius: 0,
            pointHoverRadius: 4,
            fill: true,
            tension: 0.15
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: '#1e1e1e',
              titleColor: '#ffffff',
              bodyColor: '#d0d0d0',
              borderColor: '#444',
              borderWidth: 1,
              displayColors: false,
              callbacks: {
                title: function(items) {
                  return items[0].label;
                },
                label: function(ctxItem) {
                  var pt = rawPoints[ctxItem.dataIndex];
                  return [
                    'Open:   $' + pt.open.toFixed(2),
                    'High:   $' + pt.high.toFixed(2),
                    'Low:    $' + pt.low.toFixed(2),
                    'Close:  $' + pt.close.toFixed(2),
                    'Volume: ' + pt.volume.toLocaleString()
                  ];
                }
              }
            }
          },
          scales: {
            x: {
              ticks: { color: '#888', maxTicksLimit: 6, font: { size: 10 } },
              grid: { color: '#222' }
            },
            y: {
              ticks: { color: '#888', font: { size: 10 } },
              grid: { color: '#222' }
            }
          }
        }
      });
    });
}

function onPredSymbolChange() {
  var sym = document.getElementById('predSymbolSelect').value;
  loadPredictChart(sym);
}

function loadPredictChart(symbol) {
  document.getElementById('predCardTitle').textContent = symbol + ' — Predictive Model';
  document.getElementById('predSummaryRight').textContent = 'Running model...';
  fetch('/api/predict?symbol=' + encodeURIComponent(symbol))
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error) {
        document.getElementById('predSummaryRight').textContent = 'Error';
        return;
      }
      document.getElementById('predSummaryLeft').textContent = 'Last Close: $' + data.last_price.toFixed(2);
      document.getElementById('predSummaryRight').innerHTML =
        '7D Forecast: $' + data.target_7d.toFixed(2) + ' ' + arrowHtml(data.direction, data.expected_pct);
      document.getElementById('predEngineNote').textContent = 'Engine: ' + data.engine;

      var histLabels = data.history.map(function(h) { return h.date; });
      var futLabels = data.forecast.map(function(f) { return f.date; });
      var allLabels = histLabels.concat(futLabels);

      var histSeries = data.history.map(function(h) { return h.price; }).concat(new Array(futLabels.length).fill(null));
      var predSeries = new Array(histLabels.length - 1).fill(null)
        .concat([data.history[data.history.length - 1].price])
        .concat(data.forecast.map(function(f) { return f.price; }));

      var ctx = document.getElementById('predChartCanvas').getContext('2d');
      if (predChart) { predChart.destroy(); }

      predChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: allLabels,
          datasets: [
            {
              label: 'Actual (30D)',
              data: histSeries,
              borderColor: '#90caf9',
              borderWidth: 2,
              pointRadius: 0,
              tension: 0.15
            },
            {
              label: 'Predicted (7D)',
              data: predSeries,
              borderColor: '#ffb74d',
              borderDash: [5, 4],
              borderWidth: 2,
              pointRadius: 2,
              tension: 0.15
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: {
              labels: { color: '#bdbdbd', boxWidth: 12, font: { size: 11 } }
            },
            tooltip: {
              backgroundColor: '#1e1e1e',
              titleColor: '#ffffff',
              bodyColor: '#d0d0d0',
              borderColor: '#444',
              borderWidth: 1
            }
          },
          scales: {
            x: {
              ticks: { color: '#888', maxTicksLimit: 6, font: { size: 10 } },
              grid: { color: '#222' }
            },
            y: {
              ticks: { color: '#888', font: { size: 10 } },
              grid: { color: '#222' }
            }
          }
        }
      });
    });
}

updateCarouselUI();
loadOverview();
loadSymbols();
setInterval(loadOverview, 300000);
</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


if __name__ == "__main__":
    init_db()
    ensure_symbols_file()
    app.run(host="0.0.0.0", port=5001)
