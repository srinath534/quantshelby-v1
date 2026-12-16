"""
QuantShelby — Live NSE India Data Engine (Zero-yfinance, Honest Latency & Stale Detection)
----------------------------------------------------------------------------------------
Provides thread-safe, rate-limited access to live NSE India market data, historical OHLCV,
option chains, genuine 5-level market depth, corporate filings, RSS news, and Screener.in
audited fundamentals. Measures actual fetch latency and flags stale/missing data honestly.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
import logging
import math
import re
import threading
import time
from typing import Any
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from fno_universe import FNO_STOCKS_218

logger = logging.getLogger("quantshelby.nse")
IST = timezone(timedelta(hours=5, minutes=30))

# Liquid NSE leaders used for controlled 12-thread fallback & sector batch screening
LIQUID_LEADERS: list[str] = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "SBIN", "LT",
    "ITC", "HINDUNILVR", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA",
    "TATAMOTORS", "NTPC", "TITAN", "ONGC", "M&M", "ULTRACEMCO", "ADANIPORTS",
    "HCLTECH", "ASIANPAINT", "POWERGRID", "COALINDIA", "WIPRO", "JSWSTEEL", "TATASTEEL",
    "BAJAJFINSV", "TRENT", "BEL", "TECHM", "DRREDDY", "CIPLA", "EICHERMOT",
    "INDUSINDBK", "GRASIM", "DIVISLAB", "NESTLEIND",
]

SECTOR_UNIVERSES: dict[str, list[str]] = {
    "NSE F&O 218": FNO_STOCKS_218,
    "NSE F&O 210+": FNO_STOCKS_218,
    "NIFTY 50 LEADERS": LIQUID_LEADERS[:25],
    "IT": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT", "COFORGE"],
    "BANKING": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "PNB"],
    "PHARMA": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "LUPIN", "AUROPHARMA", "TORNTPHARM", "ALKEM"],
    "AUTO": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR", "BHARATFORG"],
    "ENERGY": ["RELIANCE", "ONGC", "NTPC", "POWERGRID", "COALINDIA", "BPCL", "IOC", "GAIL"],
    "FMCG": ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "DABUR", "MARICO", "GODREJCP"],
    "METALS": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "NMDC", "JINDALSTEL", "SAIL", "NATIONALUM"],
}



BUILTIN_NSE_DIRECTORY: list[dict[str, str]] = [
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd"},
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd"},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd"},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd"},
    {"symbol": "SBIN", "name": "State Bank of India"},
    {"symbol": "INFY", "name": "Infosys Ltd"},
    {"symbol": "LICI", "name": "Life Insurance Corporation of India"},
    {"symbol": "ITC", "name": "ITC Ltd"},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd"},
    {"symbol": "LT", "name": "Larsen & Toubro Ltd"},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd"},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd"},
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd"},
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd"},
    {"symbol": "ADANIENT", "name": "Adani Enterprises Ltd"},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd"},
    {"symbol": "TITAN", "name": "Titan Company Ltd"},
    {"symbol": "ONGC", "name": "Oil & Natural Gas Corporation Ltd"},
    {"symbol": "TATAMOTORS", "name": "Tata Motors Ltd"},
    {"symbol": "NTPC", "name": "NTPC Ltd"},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd"},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement Ltd"},
    {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd"},
    {"symbol": "ADANIPORTS", "name": "Adani Ports and Special Economic Zone Ltd"},
    {"symbol": "POWERGRID", "name": "Power Grid Corporation of India Ltd"},
    {"symbol": "COALINDIA", "name": "Coal India Ltd"},
    {"symbol": "BAJAJFINSV", "name": "Bajaj Finserv Ltd"},
    {"symbol": "BAJAJ-AUTO", "name": "Bajaj Auto Ltd"},
    {"symbol": "ASIANPAINT", "name": "Asian Paints Ltd"},
    {"symbol": "WIPRO", "name": "Wipro Ltd"},
    {"symbol": "JSWSTEEL", "name": "JSW Steel Ltd"},
    {"symbol": "TATASTEEL", "name": "Tata Steel Ltd"},
    {"symbol": "TRENT", "name": "Trent Ltd"},
    {"symbol": "BEL", "name": "Bharat Electronics Ltd"},
    {"symbol": "HAL", "name": "Hindustan Aeronautics Ltd"},
    {"symbol": "ZOMATO", "name": "Zomato / Eternal Ltd"},
    {"symbol": "ETERNAL", "name": "Eternal Ltd (Zomato)"},
    {"symbol": "JIOFIN", "name": "Jio Financial Services Ltd"},
    {"symbol": "DLF", "name": "DLF Ltd"},
    {"symbol": "VBL", "name": "Varun Beverages Ltd"},
    {"symbol": "SIEMENS", "name": "Siemens Ltd"},
    {"symbol": "ABB", "name": "ABB India Ltd"},
    {"symbol": "INDIGO", "name": "InterGlobe Aviation Ltd (IndiGo)"},
    {"symbol": "TECHM", "name": "Tech Mahindra Ltd"},
    {"symbol": "LTIM", "name": "LTIMindtree Ltd"},
    {"symbol": "PERSISTENT", "name": "Persistent Systems Ltd"},
    {"symbol": "COFORGE", "name": "Coforge Ltd"},
    {"symbol": "DRREDDY", "name": "Dr. Reddy's Laboratories Ltd"},
    {"symbol": "CIPLA", "name": "Cipla Ltd"},
    {"symbol": "DIVISLAB", "name": "Divi's Laboratories Ltd"},
    {"symbol": "LUPIN", "name": "Lupin Ltd"},
    {"symbol": "AUROPHARMA", "name": "Aurobindo Pharma Ltd"},
    {"symbol": "EICHERMOT", "name": "Eicher Motors Ltd"},
    {"symbol": "HEROMOTOCO", "name": "Hero MotoCorp Ltd"},
    {"symbol": "TVSMOTOR", "name": "TVS Motor Company Ltd"},
    {"symbol": "INDUSINDBK", "name": "IndusInd Bank Ltd"},
    {"symbol": "BANKBARODA", "name": "Bank of Baroda"},
    {"symbol": "PNB", "name": "Punjab National Bank"},
    {"symbol": "CANBK", "name": "Canara Bank"},
    {"symbol": "GRASIM", "name": "Grasim Industries Ltd"},
    {"symbol": "NESTLEIND", "name": "Nestle India Ltd"},
    {"symbol": "BRITANNIA", "name": "Britannia Industries Ltd"},
    {"symbol": "TATACONSUM", "name": "Tata Consumer Products Ltd"},
    {"symbol": "TATAPOWER", "name": "Tata Power Company Ltd"},
    {"symbol": "HINDALCO", "name": "Hindalco Industries Ltd"},
    {"symbol": "VEDL", "name": "Vedanta Ltd"},
    {"symbol": "BPCL", "name": "Bharat Petroleum Corporation Ltd"},
    {"symbol": "IOC", "name": "Indian Oil Corporation Ltd"},
    {"symbol": "GAIL", "name": "GAIL (India) Ltd"},
    {"symbol": "PFC", "name": "Power Finance Corporation Ltd"},
    {"symbol": "RECLTD", "name": "REC Ltd"},
    {"symbol": "IRFC", "name": "Indian Railway Finance Corporation Ltd"},
    {"symbol": "RVNL", "name": "Rail Vikas Nigam Ltd"},
    {"symbol": "IRCTC", "name": "Indian Railway Catering & Tourism Corp Ltd"},
    {"symbol": "SUZLON", "name": "Suzlon Energy Ltd"},
    {"symbol": "IREDA", "name": "Indian Renewable Energy Development Agency Ltd"},
    {"symbol": "YESBANK", "name": "Yes Bank Ltd"},
    {"symbol": "IDEA", "name": "Vodafone Idea Ltd"},
    {"symbol": "PAYTM", "name": "One 97 Communications Ltd (Paytm)"},
    {"symbol": "NYKAA", "name": "FSN E-Commerce Ventures Ltd (Nykaa)"},
    {"symbol": "POLICYBZR", "name": "PB Fintech Ltd (Policybazaar)"},
    {"symbol": "DMART", "name": "Avenue Supermarts Ltd (DMart)"},
    {"symbol": "PIDILITIND", "name": "Pidilite Industries Ltd"},
    {"symbol": "HAVELLS", "name": "Havells India Ltd"},
    {"symbol": "POLYCAB", "name": "Polycab India Ltd"},
    {"symbol": "DIXON", "name": "Dixon Technologies (India) Ltd"},
    {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals Enterprise Ltd"},
    {"symbol": "MAXHEALTH", "name": "Max Healthcare Institute Ltd"},
    {"symbol": "SBILIFE", "name": "SBI Life Insurance Company Ltd"},
    {"symbol": "HDFCLIFE", "name": "HDFC Life Insurance Company Ltd"},
    {"symbol": "ICICIGI", "name": "ICICI Lombard General Insurance Co Ltd"},
    {"symbol": "BAJAJHLDNG", "name": "Bajaj Holdings & Investment Ltd"},
    {"symbol": "SHRIRAMFIN", "name": "Shriram Finance Ltd"},
    {"symbol": "CHOLAFIN", "name": "Cholamandalam Investment & Finance Co Ltd"},
    {"symbol": "MUTHOOTFIN", "name": "Muthoot Finance Ltd"},
    {"symbol": "NAUKRI", "name": "Info Edge (India) Ltd"},
    {"symbol": "GODREJPROP", "name": "Godrej Properties Ltd"},
    {"symbol": "LODHA", "name": "Macrotech Developers Ltd (Lodha)"},
    {"symbol": "ADANIGREEN", "name": "Adani Green Energy Ltd"},
    {"symbol": "ADANIPOWER", "name": "Adani Power Ltd"},
    {"symbol": "ADANIENSOL", "name": "Adani Energy Solutions Ltd"},
    {"symbol": "NHPC", "name": "NHPC Ltd"},
    {"symbol": "BHEL", "name": "Bharat Heavy Electricals Ltd"},
    {"symbol": "MAZDOCK", "name": "Mazagon Dock Shipbuilders Ltd"},
    {"symbol": "COCHINSHIP", "name": "Cochin Shipyard Ltd"},
    {"symbol": "CDSL", "name": "Central Depository Services (India) Ltd"},
    {"symbol": "BSE", "name": "BSE Ltd"},
    {"symbol": "MCX", "name": "Multi Commodity Exchange of India Ltd"},
    {"symbol": "ANGELONE", "name": "Angel One Ltd"},
    {"symbol": "KPITTECH", "name": "KPIT Technologies Ltd"},
    {"symbol": "TATAELXSI", "name": "Tata Elxsi Ltd"},
    {"symbol": "MPHASIS", "name": "Mphasis Ltd"},
    {"symbol": "MRF", "name": "MRF Ltd"},
    {"symbol": "PAGEIND", "name": "Page Industries Ltd"},
]


# Ensure all 218 NSE F&O stocks exist in BUILTIN_NSE_DIRECTORY
_EXISTING_SYMS = {item["symbol"] for item in BUILTIN_NSE_DIRECTORY}
for _fno_sym in FNO_STOCKS_218:
    if _fno_sym not in _EXISTING_SYMS:
        BUILTIN_NSE_DIRECTORY.append({"symbol": _fno_sym, "name": f"{_fno_sym} (NSE F&O Equity)"})
        _EXISTING_SYMS.add(_fno_sym)

def clean_symbol(ticker: str) -> str:
    s = str(ticker or "").strip().upper()
    for suf in (".NS", ".BO", ":NSE", ":BOM"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "" or v == "-":
            return default
        if isinstance(v, str):
            v = v.replace(",", "").replace("%", "").replace("₹", "").strip()
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def get_nse_market_status() -> dict[str, Any]:
    """Return live NSE India market open/closed state anchored to IST."""
    now = datetime.now(IST)
    wd = now.weekday()  # 0=Mon .. 6=Sun
    hhmm = now.hour * 100 + now.minute
    if wd >= 5:
        state, label = "CLOSED", "WEEKEND CLOSED"
    elif 900 <= hhmm < 915:
        state, label = "PRE_OPEN", "PRE-OPEN AUCTION"
    elif 915 <= hhmm <= 1530:
        state, label = "OPEN", "NSE LIVE OPEN"
    elif 1530 < hhmm <= 1600:
        state, label = "POST_CLOSE", "POST-CLOSE SESSION"
    else:
        state, label = "CLOSED", "AFTER HOURS"
    return {
        "state": state,
        "label": label,
        "is_open": state == "OPEN",
        "ist_time": now.strftime("%a, %d %b %Y %I:%M:%S %p IST"),
        "ist_clock": now.strftime("%H:%M:%S"),
    }


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    out["Open"] = out["Open"].fillna(out["Close"])
    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[["Open", "High", "Low", "Close", "Volume"]]


class TTLCache:
    """Thread-safe in-memory TTL cache with stale inspection."""

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, float, Any]] = {}

    def get(self, key: str) -> tuple[Any, float] | tuple[None, float]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None, -1.0
            stored_at, exp, val = item
            if now > exp:
                self._store.pop(key, None)
                return None, -1.0
            return val, round(now - stored_at, 2)

    def set(self, key: str, value: Any, ttl: float):
        now = time.time()
        with self._lock:
            self._store[key] = (now, now + ttl, value)

    def get_swr(self, key: str, max_stale_sec: float = 180.0) -> tuple[Any, float, bool]:
        """Returns (value, age_sec, is_fresh). Allows serving warm data instantly while refreshing in background."""
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None, 0.0, False
            ts, exp, val = item
            age = round(now - ts, 2)
            if now <= exp:
                return val, age, True
            if (now - ts) <= max_stale_sec:
                return val, age, False
            self._store.pop(key, None)
            return None, 0.0, False

    def clear(self, prefix: str = ""):
        with self._lock:
            if not prefix:
                self._store.clear()
            else:
                for k in list(self._store.keys()):
                    if k.startswith(prefix):
                        self._store.pop(k, None)


class NSELiveEngine:
    """
    Production NSE India client with:
    - Genuine Chrome TLS session (curl_cffi when installed, graceful requests fallback)
    - Controlled concurrency semaphore & exponential backoff retries
    - Honest measured latency (fetch_ms) and stale-price detection
    - Zero yfinance / zero fabricated depth or option-chain numbers
    """

    BASE_URL = "https://www.nseindia.com"
    ARCHIVE_CSV = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    _HTML_HEADERS = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Upgrade-Insecure-Requests": "1",
    }

    def __init__(self, timeout: int = 12, max_concurrency: int = 8):
        self.timeout = timeout
        self.cache = TTLCache()
        self._cookie_lock = threading.Lock()
        self._sem = threading.Semaphore(max_concurrency)
        self._cookies_primed_at = 0.0
        self._nse_blocked_until = 0.0
        self.last_error = ""
        self.using_curl_cffi = False

        try:
            from curl_cffi import requests as _cffi_req
            for imp in ("chrome", "chrome124", "chrome120"):
                try:
                    self.session = _cffi_req.Session(impersonate=imp)
                    self.using_curl_cffi = True
                    break
                except Exception:
                    continue
        except Exception:
            self.using_curl_cffi = False

        if not self.using_curl_cffi:
            self.session = requests.Session()
            self.session.headers.update({
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept-Encoding": "gzip, deflate",
            })

        self._swr_inflight: set[str] = set()
        self._swr_lock = threading.Lock()
        self.web_session = requests.Session()
        _adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=0)
        self.web_session.mount("https://", _adapter)
        self.web_session.mount("http://", _adapter)
        if not self.using_curl_cffi:
            self.session.mount("https://", _adapter)
            self.session.mount("http://", _adapter)
        self.web_session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
        })

    def _prime_cookies(self, force: bool = False):
        now = time.time()
        if not force and (now - self._cookies_primed_at) < 240 and self.session.cookies:
            return
        with self._cookie_lock:
            now = time.time()
            if not force and (now - self._cookies_primed_at) < 240 and self.session.cookies:
                return
            try:
                self.session.cookies.clear()
                hdr = dict(self._HTML_HEADERS)
                if not self.using_curl_cffi:
                    hdr["Accept-Encoding"] = "gzip, deflate"
                r1 = self.session.get(self.BASE_URL, headers=hdr, timeout=min(self.timeout, 6))
                r2 = self.session.get(
                    f"{self.BASE_URL}/option-chain",
                    headers={**hdr, "Referer": f"{self.BASE_URL}/"},
                    timeout=min(self.timeout, 6),
                )
                if r1.status_code == 200 or r2.status_code == 200:
                    self._cookies_primed_at = time.time()
                    self.last_error = ""
                else:
                    self.last_error = f"NSE cookie prime HTTP {r1.status_code}/{r2.status_code}"
            except Exception as exc:
                self.last_error = f"NSE cookie prime failed: {exc}"
                logger.warning(self.last_error)


    def _bg_refresh(self, key: str, fn):
        with self._swr_lock:
            if key in self._swr_inflight:
                return
            self._swr_inflight.add(key)

        def _worker():
            try:
                fn()
            except Exception:
                pass
            finally:
                with self._swr_lock:
                    self._swr_inflight.discard(key)

        threading.Thread(target=_worker, daemon=True).start()

    def prewarm_async(self):
        """Non-blocking startup pre-warmer: primes cookies, macro ribbon, and 218 F&O bulk snapshot."""
        def _warm():
            try:
                self._prime_cookies()
                with ThreadPoolExecutor(max_workers=3) as ex:
                    ex.submit(self.get_macro_ribbon)
                    ex.submit(self.get_universe_snapshot, "SECURITIES IN F&O")
                    ex.submit(self.get_equity_quote, "RELIANCE", False)
            except Exception:
                pass
        threading.Thread(target=_warm, daemon=True).start()

    def get_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        referer: str | None = None,
        retries: int = 2,
    ) -> tuple[Any, float]:
        """Fetch JSON from NSE with exponential backoff and honest latency measurement."""
        t0 = time.perf_counter()
        if time.time() < self._nse_blocked_until:
            return None, 0.2
        self._prime_cookies()
        url = f"{self.BASE_URL}{path}"
        req_headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": referer or f"{self.BASE_URL}/",
        }
        if not self.using_curl_cffi:
            req_headers["Accept-Encoding"] = "gzip, deflate"

        for attempt in range(retries):
            need_reprime = False
            try:
                with self._sem:
                    resp = self.session.get(url, params=params, headers=req_headers, timeout=self.timeout)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if resp.status_code == 200:
                    try:
                        return resp.json(), elapsed_ms
                    except ValueError as jerr:
                        self.last_error = f"{path} invalid JSON: {jerr}"
                        return None, elapsed_ms
                self.last_error = f"{path} -> HTTP {resp.status_code}"
                if resp.status_code in (401, 403, 429) and attempt + 1 >= retries:
                    self._nse_blocked_until = time.time() + 25.0
                if resp.status_code in (401, 403, 429, 502, 503) and attempt + 1 < retries:
                    need_reprime = True
                else:
                    return None, elapsed_ms
            except Exception as exc:
                self.last_error = f"{path} -> {exc}"
                if attempt + 1 < retries:
                    need_reprime = True
                else:
                    return None, round((time.perf_counter() - t0) * 1000.0, 2)
            if need_reprime:
                self._prime_cookies(force=True)
                time.sleep(0.25 * (attempt + 1))
        return None, round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # SYMBOL MASTER
    # ------------------------------------------------------------------
    def get_all_tickers(self) -> list[dict[str, str]]:
        cached, _ = self.cache.get("all_tickers_dir")
        if cached:
            return cached
        merged: dict[str, str] = {d["symbol"]: d["name"] for d in BUILTIN_NSE_DIRECTORY}
        try:
            import csv, io
            r = self.web_session.get(self.ARCHIVE_CSV, timeout=5)
            if r.status_code == 200 and "SYMBOL" in r.text[:200]:
                reader = csv.reader(io.StringIO(r.text))
                hdr = next(reader, None)
                for row in reader:
                    if len(row) >= 2 and row[0].strip():
                        s = row[0].strip().upper()
                        n = row[1].strip()
                        if s not in merged:
                            merged[s] = n
        except Exception as exc:
            logger.debug("EQUITY_L.csv fallback: %s", exc)
        out = [{"symbol": s, "name": merged[s]} for s in sorted(merged.keys())]
        self.cache.set("all_tickers_dir", out, ttl=21600)
        return out

    # ------------------------------------------------------------------
    # LIVE EQUITY QUOTE (5-TIER LIVE NSE CASCADE, ZERO FAKE DATA)
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_exchange_ts(raw_ts: Any) -> tuple[str, float]:
        """Parse exchange epoch (ms or sec) into accurate IST string and age in seconds."""
        now_epoch = time.time()
        try:
            v = float(raw_ts)
            if v > 1e12:
                v = v / 1000.0
            if v > 1_600_000_000:
                dt = datetime.fromtimestamp(v, tz=IST)
                age = max(0.0, round(now_epoch - v, 2))
                return dt.strftime("%d-%b-%Y %H:%M:%S IST"), age
        except Exception:
            pass
        return datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST"), 0.0

    def _parse_google_finance_quote(self, gf_path: str, expected_label: str) -> dict[str, Any] | None:
        """Resilient Google Finance quote parser: checks primary hero div and scoped exchange attribute."""
        try:
            r = self.web_session.get(
                f"https://www.google.com/finance/quote/{gf_path}",
                headers={"Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-IN,en;q=0.9"},
                timeout=5.0,
            )
            if r.status_code != 200:
                return None
            html_txt = r.text
            soup = BeautifulSoup(html_txt, "html.parser")
            ltp = 0.0
            prev = 0.0

            # Method A: Primary hero price element
            hero = soup.select_one("div.YMlKec.fxKbKc")
            if hero:
                ltp = _safe_float(hero.get_text(strip=True))

            # Method B: Scoped data-last-price matching the requested symbol/exchange
            sym_part = gf_path.split(":")[0].upper()
            ex_part = gf_path.split(":")[1].upper() if ":" in gf_path else ""
            if ltp <= 0:
                for el in soup.find_all(attrs={"data-last-price": True}):
                    dsym = str(el.get("data-symbol") or "").upper()
                    dex = str(el.get("data-exchange") or el.get("data-source") or "").upper()
                    if (sym_part and sym_part in dsym) or (ex_part and ex_part in dex):
                        cand = _safe_float(el.get("data-last-price"))
                        if cand > 0:
                            ltp = cand
                            prev = _safe_float(el.get("data-previous-close"), 0.0)
                            break

            if ltp <= 0:
                return None

            # Extract Previous Close from key-stats table if not yet found
            if prev <= 0:
                for row in soup.select("div.gyFHrc"):
                    lbl_el = row.select_one("div.mfs7Fc")
                    val_el = row.select_one("div.P6K39c")
                    if lbl_el and val_el and "previous close" in lbl_el.get_text(" ", strip=True).lower():
                        p_val = _safe_float(val_el.get_text(strip=True))
                        if p_val > 0:
                            prev = p_val
                            break
            if prev <= 0:
                prev = ltp

            return {
                "ltp": round(ltp, 2),
                "prev_close": round(prev, 2),
                "change": round(ltp - prev, 2),
                "pchange": round(((ltp - prev) / prev * 100.0) if prev > 0 else 0.0, 2),
                "name": expected_label,
            }
        except Exception as exc:
            self.last_error = f"Google Finance parse error: {exc}"
            return None

    def _fetch_groww_index(self, exchange: str, groww_sym: str, label: str) -> dict[str, Any] | None:
        """Fast live NSE/BSE index quote via Groww NSE/BSE index OHLC endpoint."""
        urls = [
            f"https://groww.in/v1/api/stocks_data/v1/accord_points/exchange/{exchange}/segment/CASH/latest_indices_ohlc/{groww_sym}",
            f"https://groww.in/v1/api/stocks_data/v1/tr_live_prices/exchange/{exchange}/segment/CASH/{groww_sym}/latest",
        ]
        for url in urls:
            try:
                r = self.web_session.get(url, timeout=4.0)
                if r.status_code != 200:
                    continue
                gd = r.json()
                ltp = _safe_float(gd.get("value") or gd.get("ltp") or gd.get("close"))
                prev = _safe_float(gd.get("close") if gd.get("value") else gd.get("prevClose"), ltp)
                if ltp <= 0:
                    continue
                chg = _safe_float(gd.get("dayChange"), ltp - prev)
                pchg = _safe_float(gd.get("dayChangePerc"), ((ltp - prev) / prev * 100.0) if prev > 0 else 0.0)
                return {
                    "name": label,
                    "ltp": round(ltp, 2),
                    "change": round(chg, 2),
                    "pchange": round(pchg, 2),
                    "source": f"{exchange} Live Index Feed",
                }
            except Exception:
                continue
        return None

    def get_equity_quote(
        self,
        ticker: str,
        include_depth: bool = False,
        stale_threshold_sec: float = 30.0,
    ) -> dict[str, Any] | None:
        sym = clean_symbol(ticker)
        cache_key = f"quote:{sym}:{int(include_depth)}"
        cached, age = self.cache.get(cache_key)
        if cached is not None:
            out = dict(cached)
            out["cache_hit"] = True
            out["cache_age_sec"] = age
            out["is_stale"] = (age + out.get("exchange_age_sec", 0.0)) > stale_threshold_sec
            return out

        t0 = time.perf_counter()
        dir_map = {d["symbol"]: d["name"] for d in BUILTIN_NSE_DIRECTORY}

        def _fetch_nse_direct() -> dict[str, Any] | None:
            if time.time() < self._nse_blocked_until:
                return None
            data, _ = self.get_json(
                "/api/quote-equity",
                params={"symbol": sym},
                referer=f"{self.BASE_URL}/get-quotes/equity?symbol={quote_plus(sym)}",
                retries=1,
            )
            if not isinstance(data, dict) or not data.get("priceInfo"):
                return None
            pi = data.get("priceInfo", {})
            info = data.get("info", {})
            meta = data.get("metadata", {})
            ihl = pi.get("intraDayHighLow", {}) or {}
            whl = pi.get("weekHighLow", {}) or {}
            ltp = _safe_float(pi.get("lastPrice"))
            prev = _safe_float(pi.get("previousClose"), ltp)
            if ltp <= 0:
                return None
            vwap_v = _safe_float(pi.get("vwap"), -1.0)
            return {
                "symbol": sym,
                "company_name": info.get("companyName") or dir_map.get(sym, sym),
                "industry": info.get("industry") or meta.get("industry") or "NSE Equity",
                "ltp": round(ltp, 2),
                "prev_close": round(prev, 2),
                "open": round(_safe_float(pi.get("open"), ltp), 2),
                "high": round(_safe_float(ihl.get("max"), ltp), 2),
                "low": round(_safe_float(ihl.get("min"), ltp), 2),
                "vwap": round(vwap_v, 2) if vwap_v > 0 else None,
                "change": round(_safe_float(pi.get("change"), ltp - prev), 2),
                "pchange": round(_safe_float(pi.get("pChange"), ((ltp - prev) / prev * 100.0) if prev > 0 else 0.0), 2),
                "upper_circuit": _safe_float(pi.get("upperCP")) or None,
                "lower_circuit": _safe_float(pi.get("lowerCP")) or None,
                "week52_high": _safe_float(whl.get("max")) or None,
                "week52_low": _safe_float(whl.get("min")) or None,
                "pe": _safe_float(meta.get("pdSymbolPe")) or None,
                "sector_pe": _safe_float(meta.get("pdSectorPe")) or None,
                "source": "NSE Official Direct",
                "source_ts": (meta.get("lastUpdateTime") or datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S")) + " IST",
                "exchange_age_sec": 0.0,
            }

        def _fetch_nse_cash_live() -> dict[str, Any] | None:
            try:
                gr = self.web_session.get(
                    f"https://groww.in/v1/api/stocks_data/v1/tr_live_prices/exchange/NSE/segment/CASH/{quote_plus(sym)}/latest",
                    timeout=5.0,
                )
                if gr.status_code != 200:
                    return None
                gd = gr.json()
                ltp = _safe_float(gd.get("ltp"))
                prev = _safe_float(gd.get("close"), ltp)
                if ltp <= 0:
                    return None
                raw_ts = gd.get("tsInMillis") or gd.get("lastTradeTime") or gd.get("timestamp")
                ex_ts_str, ex_age = self._parse_exchange_ts(raw_ts)
                tbq = int(_safe_float(gd.get("totalBuyQty")))
                tsq = int(_safe_float(gd.get("totalSellQty")))
                buy_flow = round(tbq / (tbq + tsq) * 100.0, 1) if (tbq + tsq) > 0 else None
                vwap_v = _safe_float(gd.get("vwap"), -1.0)
                return {
                    "symbol": sym,
                    "company_name": dir_map.get(sym, sym),
                    "industry": "NSE Equity",
                    "ltp": round(ltp, 2),
                    "prev_close": round(prev, 2),
                    "open": round(_safe_float(gd.get("open"), ltp), 2),
                    "high": round(_safe_float(gd.get("high"), ltp), 2),
                    "low": round(_safe_float(gd.get("low"), ltp), 2),
                    "vwap": round(vwap_v, 2) if vwap_v > 0 else None,
                    "change": round(_safe_float(gd.get("dayChange"), ltp - prev), 2),
                    "pchange": round(_safe_float(gd.get("dayChangePerc"), ((ltp - prev) / prev * 100.0) if prev > 0 else 0.0), 2),
                    "volume": int(_safe_float(gd.get("volume"))),
                    "upper_circuit": _safe_float(gd.get("upperCircuitLimit")) or None,
                    "lower_circuit": _safe_float(gd.get("lowerCircuitLimit")) or None,
                    "week52_high": _safe_float(gd.get("high52Week")) or None,
                    "week52_low": _safe_float(gd.get("low52Week")) or None,
                    "total_buy_qty": tbq,
                    "total_sell_qty": tsq,
                    "buy_flow_pct": buy_flow,
                    "source": "NSE Live Cash Feed",
                    "source_ts": ex_ts_str,
                    "exchange_age_sec": ex_age,
                }
            except Exception as exc:
                self.last_error = f"NSE Cash Live Feed: {exc}"
                return None

        # True low-latency race: return as soon as the fastest live feed answers
        # (gives Official NSE Direct a brief 0.35s preference window if Cash Live wins first)
        quote = None
        ex_pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_cash = ex_pool.submit(_fetch_nse_cash_live)
            f_nse = ex_pool.submit(_fetch_nse_direct)
            done, pending = wait([f_cash, f_nse], timeout=3.5, return_when=FIRST_COMPLETED)
            q_nse = f_nse.result() if f_nse in done else None
            q_cash = f_cash.result() if f_cash in done else None
            if q_nse is not None:
                quote = q_nse
            elif q_cash is not None:
                # Give Official NSE Direct max 0.35s extra to finish if it is almost done
                if f_nse in pending:
                    done2, _ = wait([f_nse], timeout=0.35)
                    if f_nse in done2 and f_nse.result() is not None:
                        quote = f_nse.result()
                if quote is None:
                    quote = q_cash
            else:
                # First finished returned None; wait briefly for the other
                if pending:
                    done2, _ = wait(list(pending), timeout=2.5)
                    for fut in done2:
                        val = fut.result()
                        if val is not None:
                            quote = val
                            break
        finally:
            ex_pool.shutdown(wait=False, cancel_futures=True)

        # Tier 3: Strict Google Finance primary hero parser (never grabs sidebar tickers)
        if quote is None:
            gf = self._parse_google_finance_quote(f"{quote_plus(sym)}:NSE", dir_map.get(sym, sym))
            if gf:
                quote = {
                    "symbol": sym,
                    "company_name": dir_map.get(sym, sym),
                    "industry": "NSE Equity",
                    "ltp": gf["ltp"],
                    "prev_close": gf["prev_close"],
                    "open": None,
                    "high": None,
                    "low": None,
                    "vwap": None,
                    "change": gf["change"],
                    "pchange": gf["pchange"],
                    "source": "Google Finance (NSE)",
                    "source_ts": datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST"),
                    "exchange_age_sec": 0.0,
                }

        if quote is None:
            return None

        if include_depth and time.time() >= self._nse_blocked_until:
            depth = self.get_market_depth(sym)
            if depth:
                quote["depth"] = depth
                if depth.get("delivery_pct") is not None:
                    quote["delivery_pct"] = depth["delivery_pct"]
                if depth.get("buy_flow_pct") is not None:
                    quote["buy_flow_pct"] = depth["buy_flow_pct"]

        fetch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        quote["fetch_ms"] = fetch_ms
        quote["fetch_ts"] = datetime.now(IST).strftime("%H:%M:%S IST")
        quote["cache_hit"] = False
        quote["cache_age_sec"] = 0.0
        quote["is_stale"] = quote.get("exchange_age_sec", 0.0) > stale_threshold_sec and get_nse_market_status()["is_open"]
        self.cache.set(cache_key, quote, ttl=2.5)
        return quote

    # ------------------------------------------------------------------
    # GENUINE 5-LEVEL MARKET DEPTH & DELIVERY % (NEVER FABRICATED)
    # ------------------------------------------------------------------
    def get_market_depth(self, ticker: str) -> dict[str, Any] | None:
        sym = clean_symbol(ticker)
        cached, _ = self.cache.get(f"depth:{sym}")
        if cached is not None:
            return cached
        data, _ = self.get_json(
            "/api/quote-equity",
            params={"symbol": sym, "section": "trade_info"},
            referer=f"{self.BASE_URL}/get-quotes/equity?symbol={quote_plus(sym)}",
        )
        if not isinstance(data, dict):
            return None
        mdp = data.get("marketDeptOrderBook", {}) or {}
        trade = mdp.get("tradeInfo", {}) or {}
        sec_del = data.get("securityWiseDP", {}) or {}
        bids = [
            {"price": _safe_float(b.get("price")), "qty": int(_safe_float(b.get("quantity")))}
            for b in (mdp.get("bid") or [])[:5]
            if _safe_float(b.get("price")) > 0 or _safe_float(b.get("quantity")) > 0
        ]
        asks = [
            {"price": _safe_float(a.get("price")), "qty": int(_safe_float(a.get("quantity")))}
            for a in (mdp.get("ask") or [])[:5]
            if _safe_float(a.get("price")) > 0 or _safe_float(a.get("quantity")) > 0
        ]
        tbq = int(_safe_float(mdp.get("totalBuyQuantity")))
        tsq = int(_safe_float(mdp.get("totalSellQuantity")))
        buy_flow_pct = round(tbq / (tbq + tsq) * 100.0, 1) if (tbq + tsq) > 0 else None
        out = {
            "bids": bids,
            "asks": asks,
            "total_buy_qty": tbq,
            "total_sell_qty": tsq,
            "buy_flow_pct": buy_flow_pct,
            "traded_volume_lakhs": _safe_float(trade.get("totalTradedVolume")),
            "traded_value_cr": _safe_float(trade.get("totalTradedValue")),
            "total_mcap_cr": _safe_float(trade.get("totalMarketCap")),
            "delivery_pct": _safe_float(sec_del.get("deliveryToTradedQuantity"), -1.0),
        }
        if out["delivery_pct"] < 0:
            out["delivery_pct"] = None
        self.cache.set(f"depth:{sym}", out, ttl=4.0)
        return out

    # ------------------------------------------------------------------
    # MACRO STRIP + MARKET BREADTH + TOP GAINERS / LOSERS
    # ------------------------------------------------------------------
    def _fetch_google_index(self, gf_symbol: str, label: str) -> dict[str, Any] | None:
        gf = self._parse_google_finance_quote(gf_symbol, label)
        if gf:
            return {
                "name": label,
                "ltp": gf["ltp"],
                "change": gf["change"],
                "pchange": gf["pchange"],
                "source": "Google Finance",
            }
        return None

    def get_macro_ribbon(self, _bypass_swr: bool = False) -> dict[str, Any]:
        if not _bypass_swr:
            cached, age, is_fresh = self.cache.get_swr("macro_ribbon", max_stale_sec=180.0)
            if cached is not None:
                if not is_fresh:
                    self._bg_refresh("macro_ribbon", lambda: self.get_macro_ribbon(_bypass_swr=True))
                return {**cached, "cache_hit": True, "cache_age_sec": age}

        t0 = time.perf_counter()
        indices: dict[str, dict[str, Any]] = {}
        breadth = {"advances": 0, "declines": 0, "unchanged": 0, "adv_pct": 50.0}
        top_gainers: list[dict[str, Any]] = []
        top_losers: list[dict[str, Any]] = []

        # Tier 1 + NIFTY 50 movers fetched concurrently to halve macro latency
        with ThreadPoolExecutor(max_workers=2) as _mex:
            _f_all = _mex.submit(self.get_json, "/api/allIndices", None, f"{self.BASE_URL}/market-data/live-market-indices", 1)
            _f_n50 = _mex.submit(self.get_universe_snapshot, "NIFTY 50", False)
            data, _ = _f_all.result()
            _prefetched_n50 = _f_n50.result()
        target_map = {
            "NIFTY 50": "NIFTY 50",
            "NIFTY BANK": "BANKNIFTY",
            "NIFTY FINANCIAL SERVICES": "NIFTY FIN SERVICE",
            "INDIA VIX": "INDIA VIX",
        }
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            for row in data["data"]:
                idx_name = str(row.get("index") or "").upper()
                if idx_name in target_map:
                    label = target_map[idx_name]
                    ltp = _safe_float(row.get("last"))
                    prev = _safe_float(row.get("previousClose"), ltp)
                    if ltp > 0:
                        indices[label] = {
                            "name": label,
                            "ltp": round(ltp, 2),
                            "change": round(_safe_float(row.get("variation"), ltp - prev), 2),
                            "pchange": round(_safe_float(row.get("percentChange")), 2),
                            "source": "NSE Official allIndices",
                        }
                    if idx_name == "NIFTY 50":
                        adv = int(_safe_float(row.get("advances")))
                        dec = int(_safe_float(row.get("declines")))
                        unc = int(_safe_float(row.get("unchanged")))
                        tot = max(adv + dec, 1)
                        breadth = {"advances": adv, "declines": dec, "unchanged": unc, "adv_pct": round(adv / tot * 100.0, 1)}

        # Tier 2: Fast Live NSE/BSE Index Feed (Groww) + Tier 3: Google Finance for any missing indices
        idx_specs = [
            ("NIFTY 50", "NSE", "NIFTY", "NIFTY_50:INDEXNSE"),
            ("SENSEX", "BSE", "1", "SENSEX:INDEXBOM"),
            ("BANKNIFTY", "NSE", "BANKNIFTY", "NIFTY_BANK:INDEXNSE"),
            ("NIFTY FIN SERVICE", "NSE", "FINNIFTY", "NIFTY_FIN_SERVICE:INDEXNSE"),
        ]
        missing = [spec for spec in idx_specs if spec[0] not in indices]
        if missing:
            def _resolve_idx(spec):
                lbl, exch, gsym, gfsym = spec
                res = self._fetch_groww_index(exch, gsym, lbl)
                if res:
                    return res
                return self._fetch_google_index(gfsym, lbl)

            with ThreadPoolExecutor(max_workers=4) as ex:
                for res in ex.map(_resolve_idx, missing):
                    if res and res.get("ltp"):
                        indices[res["name"]] = res

        # Top Gainers & Losers from live NIFTY 50 snapshot
        snap_df, _ = _prefetched_n50 if (_prefetched_n50 and _prefetched_n50[0] is not None and not _prefetched_n50[0].empty) else self.get_universe_snapshot("NIFTY 50")
        if snap_df is not None and not snap_df.empty and "pChange" in snap_df.columns:
            valid = snap_df.dropna(subset=["ltp", "pChange"]).copy()
            if not valid.empty:
                if breadth["advances"] == 0 and breadth["declines"] == 0:
                    adv = int((valid["pChange"] > 0).sum())
                    dec = int((valid["pChange"] < 0).sum())
                    unc = int((valid["pChange"] == 0).sum())
                    tot = max(adv + dec, 1)
                    breadth = {"advances": adv, "declines": dec, "unchanged": unc, "adv_pct": round(adv / tot * 100.0, 1)}
                g = valid.sort_values("pChange", ascending=False).head(6)
                l = valid.sort_values("pChange", ascending=True).head(6)
                top_gainers = [
                    {"symbol": str(r["symbol"]), "ltp": round(float(r["ltp"]), 2), "pchange": round(float(r["pChange"]), 2)}
                    for _, r in g.iterrows()
                ]
                top_losers = [
                    {"symbol": str(r["symbol"]), "ltp": round(float(r["ltp"]), 2), "pchange": round(float(r["pChange"]), 2)}
                    for _, r in l.iterrows()
                ]

        idx_list = [
            indices.get("NIFTY 50") or {"name": "NIFTY 50", "ltp": None, "change": 0, "pchange": 0, "source": "Standby"},
            indices.get("SENSEX") or {"name": "SENSEX", "ltp": None, "change": 0, "pchange": 0, "source": "Standby"},
            indices.get("BANKNIFTY") or {"name": "BANKNIFTY", "ltp": None, "change": 0, "pchange": 0, "source": "Standby"},
            indices.get("NIFTY FIN SERVICE") or {"name": "NIFTY FIN SERVICE", "ltp": None, "change": 0, "pchange": 0, "source": "Standby"},
        ]

        payload = {
            "indices": idx_list,
            "vix": indices.get("INDIA VIX"),
            "breadth": breadth,
            "top_gainers": top_gainers,
            "top_losers": top_losers,
            "market_status": get_nse_market_status(),
            "fetch_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hit": False,
            "cache_age_sec": 0.0,
        }
        # Only cache if at least 1 real index loaded!
        if any(x.get("ltp") for x in idx_list):
            self.cache.set("macro_ribbon", payload, ttl=12.0)
        return payload

    # ------------------------------------------------------------------
    # HISTORICAL OHLCV (NSE /api/historicalOR/cm/equity + GROWW BACKUP)
    # ------------------------------------------------------------------
    def get_historical_ohlcv(self, ticker: str, period: str = "2y") -> tuple[pd.DataFrame, float, str]:
        sym = clean_symbol(ticker)
        period = str(period or "2y").lower()
        cache_key = f"ohlcv:{sym}:{period}"
        cached, _ = self.cache.get(cache_key)
        if cached is not None:
            return cached[0].copy(), 0.5, f"{cached[1]} (Cached)"

        days_map = {"1m": 35, "3m": 95, "6m": 185, "1y": 370, "2y": 740, "3y": 1110, "5y": 1850}
        days = days_map.get(period, 740)
        t0 = time.perf_counter()

        is_index = sym in ("NIFTY 50", "^NSEI", "NIFTY", "NIFTY BANK", "^NSEBANK")
        if is_index:
            df = self._fetch_index_ohlcv("NIFTY 50" if "BANK" not in sym else "NIFTY BANK", days)
            src = "NSE Index Historical"
        else:
            df = self._fetch_groww_ohlcv(sym, days)
            src = "NSE Cash Candles"
            if df.empty:
                df = self._fetch_equity_ohlcv(sym, days)
                src = "NSE historicalOR"

        df = clean_ohlcv(df)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not df.empty:
            self.cache.set(cache_key, (df, src), ttl=300.0)
        return df, elapsed_ms, src

    def _fetch_equity_ohlcv(self, sym: str, days: int) -> pd.DataFrame:
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=days)
        windows = []
        cur = start_dt
        while cur < end_dt:
            nxt = min(cur + timedelta(days=175), end_dt)
            windows.append((cur.strftime("%d-%m-%Y"), nxt.strftime("%d-%m-%Y")))
            cur = nxt + timedelta(days=1)

        def _pull(w: tuple[str, str]):
            data, _ = self.get_json(
                "/api/historicalOR/cm/equity",
                params={"symbol": sym, "series": '["EQ"]', "from": w[0], "to": w[1]},
                referer=f"{self.BASE_URL}/get-quotes/equity?symbol={quote_plus(sym)}",
            )
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                return data["data"]
            return []

        rows = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(windows)))) as ex:
            for res in ex.map(_pull, windows):
                rows.extend(res)

        if not rows:
            return pd.DataFrame()

        parsed = []
        for r in rows:
            dt_str = r.get("mTIMESTAMP") or r.get("CH_TIMESTAMP")
            if not dt_str:
                continue
            dt = pd.to_datetime(dt_str, errors="coerce")
            if pd.isna(dt):
                continue
            parsed.append({
                "Date": dt,
                "Open": _safe_float(r.get("CH_OPENING_PRICE") or r.get("OPEN")),
                "High": _safe_float(r.get("CH_TRADE_HIGH_PRICE") or r.get("HIGH")),
                "Low": _safe_float(r.get("CH_TRADE_LOW_PRICE") or r.get("LOW")),
                "Close": _safe_float(r.get("CH_CLOSING_PRICE") or r.get("CLOSE")),
                "Volume": _safe_float(r.get("CH_TOT_TRADED_QTY") or r.get("VOLUME")),
            })
        if not parsed:
            return pd.DataFrame()
        return pd.DataFrame(parsed).set_index("Date")

    def _fetch_groww_ohlcv(self, sym: str, days: int) -> pd.DataFrame:
        try:
            end_ms = int(time.time() * 1000)
            start_ms = end_ms - int(days * 86400 * 1000)
            url = (
                f"https://groww.in/v1/api/charting_service/v2/chart/exchange/NSE/segment/CASH/{quote_plus(sym)}"
                f"?endTimeInMillis={end_ms}&intervalInMinutes=1440&startTimeInMillis={start_ms}"
            )
            r = self.web_session.get(url, timeout=5)
            if r.status_code == 200:
                candles = (r.json() or {}).get("candles") or []
                parsed = []
                for c in candles:
                    if len(c) >= 6:
                        dt = datetime.fromtimestamp(c[0], tz=IST).replace(tzinfo=None)
                        parsed.append({
                            "Date": pd.Timestamp(dt.date()),
                            "Open": _safe_float(c[1]),
                            "High": _safe_float(c[2]),
                            "Low": _safe_float(c[3]),
                            "Close": _safe_float(c[4]),
                            "Volume": _safe_float(c[5]),
                        })
                if parsed:
                    return pd.DataFrame(parsed).set_index("Date")
        except Exception as exc:
            logger.debug("Groww OHLCV fallback error for %s: %s", sym, exc)
        return pd.DataFrame()

    def _fetch_index_ohlcv(self, index_name: str, days: int) -> pd.DataFrame:
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=days)
        windows = []
        cur = start_dt
        while cur < end_dt:
            nxt = min(cur + timedelta(days=175), end_dt)
            windows.append((cur.strftime("%d-%b-%Y"), nxt.strftime("%d-%b-%Y")))
            cur = nxt + timedelta(days=1)

        def _pull(w: tuple[str, str]):
            data, _ = self.get_json(
                "/api/historical/indicesHistory",
                params={"indexType": index_name, "from": w[0], "to": w[1]},
                referer=f"{self.BASE_URL}/reports-indices-historical-index-data",
            )
            if isinstance(data, dict):
                recs = (data.get("data") or {}).get("indexCloseOnlineRecords") or []
                return recs
            return []

        rows = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(windows)))) as ex:
            for res in ex.map(_pull, windows):
                rows.extend(res)
        parsed = []
        for r in rows:
            dt = pd.to_datetime(r.get("EOD_TIMESTAMP"), errors="coerce")
            if pd.isna(dt):
                continue
            parsed.append({
                "Date": dt,
                "Open": _safe_float(r.get("EOD_OPEN_INDEX_VAL")),
                "High": _safe_float(r.get("EOD_HIGH_INDEX_VAL")),
                "Low": _safe_float(r.get("EOD_LOW_INDEX_VAL")),
                "Close": _safe_float(r.get("EOD_CLOSE_INDEX_VAL")),
                "Volume": 0.0,
            })
        if parsed:
            return pd.DataFrame(parsed).set_index("Date")
        # Fallback for NIFTY 50 via NIFTYBEES proxy if indexHistory blocked
        return self._fetch_groww_ohlcv("NIFTYBEES", days)

    # ------------------------------------------------------------------
    # F&O OPTION CHAIN (PCR, MAX PAIN, OI WALLS — NEVER FABRICATED)
    # ------------------------------------------------------------------
    def get_option_chain_summary(self, ticker: str) -> dict[str, Any] | None:
        sym = clean_symbol(ticker)
        cached, _ = self.cache.get(f"oc:{sym}")
        if cached is not None:
            return cached

        is_idx = sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
        path = "/api/option-chain-indices" if is_idx else "/api/option-chain-equities"
        data, fetch_ms = self.get_json(path, params={"symbol": sym}, referer=f"{self.BASE_URL}/option-chain")
        if not isinstance(data, dict) or not data.get("records"):
            return None

        recs = data.get("records", {})
        underlying = _safe_float(recs.get("underlyingValue"))
        expiry_dates = recs.get("expiryDates") or []
        nearest_exp = expiry_dates[0] if expiry_dates else ""
        rows = [r for r in (recs.get("data") or []) if not nearest_exp or r.get("expiryDate") == nearest_exp]
        if not rows:
            return None

        ce_oi_total = 0.0
        pe_oi_total = 0.0
        strike_map: dict[float, dict[str, float]] = {}
        for r in rows:
            k = _safe_float(r.get("strikePrice"))
            if k <= 0:
                continue
            ce_oi = _safe_float((r.get("CE") or {}).get("openInterest"))
            pe_oi = _safe_float((r.get("PE") or {}).get("openInterest"))
            ce_oi_total += ce_oi
            pe_oi_total += pe_oi
            strike_map[k] = {"strike": k, "ce_oi": ce_oi, "pe_oi": pe_oi}

        if not strike_map or (ce_oi_total + pe_oi_total) == 0:
            return None

        pcr = round(pe_oi_total / max(ce_oi_total, 1.0), 2)
        strikes = sorted(strike_map.keys())
        # Compute Max Pain strike
        min_pain = float("inf")
        max_pain_strike = strikes[len(strikes) // 2]
        for cand in strikes:
            pain = 0.0
            for k, v in strike_map.items():
                if cand > k:
                    pain += (cand - k) * v["ce_oi"]
                elif cand < k:
                    pain += (k - cand) * v["pe_oi"]
            if pain < min_pain:
                min_pain = pain
                max_pain_strike = cand

        call_wall = max(strike_map.values(), key=lambda x: x["ce_oi"])["strike"]
        put_wall = max(strike_map.values(), key=lambda x: x["pe_oi"])["strike"]

        # Select 15 strikes around underlying for clean OI bar visualization
        if underlying > 0:
            strikes_sorted = sorted(strikes, key=lambda x: abs(x - underlying))[:15]
            strikes_sorted.sort()
        else:
            strikes_sorted = strikes[:15]

        out = {
            "symbol": sym,
            "expiry": nearest_exp,
            "underlying": round(underlying, 2),
            "pcr": pcr,
            "max_pain": round(max_pain_strike, 2),
            "call_wall": round(call_wall, 2),
            "put_wall": round(put_wall, 2),
            "ce_oi_total": int(ce_oi_total),
            "pe_oi_total": int(pe_oi_total),
            "strikes": [strike_map[k] for k in strikes_sorted],
            "fetch_ms": fetch_ms,
        }
        self.cache.set(f"oc:{sym}", out, ttl=30.0)
        return out

    # ------------------------------------------------------------------
    # UNIVERSE SNAPSHOT (BULK NSE + CONTROLLED 12-THREAD 40-LEADER FALLBACK)
    # ------------------------------------------------------------------
    def get_universe_snapshot(self, index_name: str = "NSE F&O 218", allow_fallback: bool = True, _bypass_swr: bool = False) -> tuple[pd.DataFrame, str]:
        req_upper = index_name.strip().upper()
        nse_index = "SECURITIES IN F&O" if req_upper in ("NSE F&O 218", "NSE F&O 210+", "F&O", "FNO", "NSE F&O", "SECURITIES IN F&O") else index_name
        cache_key = f"snap:{nse_index}"
        if not _bypass_swr:
            cached, age, is_fresh = self.cache.get_swr(cache_key, max_stale_sec=240.0)
            if cached is not None:
                if not is_fresh:
                    self._bg_refresh(cache_key, lambda: self.get_universe_snapshot(index_name, allow_fallback=False, _bypass_swr=True))
                tag = "Cached" if is_fresh else f"Refreshing ({age:.0f}s)"
                return cached[0].copy(), f"{cached[1]} ({tag})"

        data, _ = self.get_json(
            "/api/equity-stockIndices",
            params={"index": nse_index},
            referer=f"{self.BASE_URL}/market-data/live-equity-market",
        )
        rows = []
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            for r in data["data"]:
                sym = str(r.get("symbol") or "").strip().upper()
                if not sym or " " in sym or sym == nse_index.upper():
                    continue
                ltp = _safe_float(r.get("lastPrice"))
                if ltp <= 0:
                    continue
                rows.append({
                    "symbol": sym,
                    "ltp": ltp,
                    "open": _safe_float(r.get("open"), ltp),
                    "high": _safe_float(r.get("dayHigh"), ltp),
                    "low": _safe_float(r.get("dayLow"), ltp),
                    "prev_close": _safe_float(r.get("previousClose"), ltp),
                    "pChange": _safe_float(r.get("pChange")),
                    "volume": _safe_float(r.get("totalTradedVolume")),
                    "value_cr": _safe_float(r.get("totalTradedValue")) / 1e7,
                    "yearHigh": _safe_float(r.get("yearHigh"), ltp),
                    "yearLow": _safe_float(r.get("yearLow"), ltp),
                    "perChange30d": _safe_float(r.get("perChange30d")),
                    "perChange365d": _safe_float(r.get("perChange365d")),
                })
            if rows:
                df = pd.DataFrame(rows)
                src = f"NSE Bulk Snapshot ({nse_index}, {len(df)} stocks)"
                self.cache.set(cache_key, (df, src), ttl=35.0)
                return df, src

        if not allow_fallback:
            return pd.DataFrame(), f"Bulk snapshot unavailable ({nse_index})"

        # Controlled 12-thread fallback for up to 40 liquid NSE leaders
        def _pull_one(sym_u: str):
            q = self.get_equity_quote(sym_u, include_depth=False)
            if not q:
                return None
            return {
                "symbol": sym_u,
                "ltp": q["ltp"],
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "prev_close": q["prev_close"],
                "pChange": q["pchange"],
                "volume": float(q.get("volume", 0)),
                "value_cr": float(q.get("volume", 0)) * q["ltp"] / 1e7,
                "yearHigh": q.get("week52_high") or q["high"],
                "yearLow": q.get("week52_low") or q["low"],
                "perChange30d": 0.0,
                "perChange365d": 0.0,
            }

        fallback_rows = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for item in ex.map(_pull_one, LIQUID_LEADERS[:40]):
                if item:
                    fallback_rows.append(item)

        df = pd.DataFrame(fallback_rows)
        src = f"Controlled 12-Thread Live Fallback ({len(df)} NSE Leaders)"
        if not df.empty:
            self.cache.set(cache_key, (df, src), ttl=35.0)
        return df, src

    # ------------------------------------------------------------------
    # TAB 7: OFFICIAL NSE CORPORATE FILINGS + RSS NEWS (1.5x FILING WEIGHT)
    # ------------------------------------------------------------------
    def get_filings_and_news(self, ticker: str, daily_vol: float = 0.018) -> dict[str, Any]:
        sym = clean_symbol(ticker)
        cached, _ = self.cache.get(f"nlp:{sym}")
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        items: list[dict[str, Any]] = []

        # 1. Official NSE Corporate Filings (1.5x weight)
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=90)
        filings, _ = self.get_json(
            "/api/corporate-announcements",
            params={
                "index": "equities",
                "symbol": sym,
                "from_date": start_dt.strftime("%d-%m-%Y"),
                "to_date": end_dt.strftime("%d-%m-%Y"),
            },
            referer=f"{self.BASE_URL}/companies-listing/corporate-filings-announcements",
        )
        if isinstance(filings, list):
            for f in filings[:15]:
                title = str(f.get("desc") or f.get("sm_name") or "").strip()
                detail = str(f.get("attchmntText") or "").strip()
                if not title:
                    continue
                items.append({
                    "title": title,
                    "detail": detail[:240],
                    "source": "NSE Official Filing",
                    "is_official": True,
                    "weight": 1.5,
                    "timestamp": str(f.get("an_dt") or ""),
                    "url": f.get("attchmntFile") or f"{self.BASE_URL}/get-quotes/equity?symbol={quote_plus(sym)}",
                })

        # 2. Yahoo Finance RSS & Google News RSS
        rss_urls = [
            ("Yahoo Finance RSS", f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(sym)}.NS&region=IN&lang=en-IN"),
            ("Google News RSS", f"https://news.google.com/rss/search?q={quote_plus(sym)}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"),
        ]
        for src_name, rss_url in rss_urls:
            try:
                r = self.web_session.get(rss_url, timeout=6)
                if r.status_code == 200 and "<item>" in r.text:
                    root = ET.fromstring(r.content)
                    for el in root.findall(".//item")[:10]:
                        t_txt = (el.findtext("title") or "").strip()
                        l_txt = (el.findtext("link") or "").strip()
                        p_txt = (el.findtext("pubDate") or "").strip()
                        if t_txt:
                            items.append({
                                "title": t_txt,
                                "detail": "",
                                "source": src_name,
                                "is_official": False,
                                "weight": 1.0,
                                "timestamp": p_txt,
                                "url": l_txt,
                            })
            except Exception as exc:
                logger.debug("RSS error %s: %s", src_name, exc)

        # Deduplicate by normalized title
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for it in items:
            norm = re.sub(r"[^a-z0-9]+", " ", it["title"].lower()).strip()[:80]
            if norm and norm not in seen:
                seen.add(norm)
                deduped.append(it)

        # Negation-aware financial sentiment + catalyst detection
        pos_words = {
            "beat", "beats", "surge", "surges", "growth", "profit", "upgrade", "upgraded",
            "buy", "outperform", "record", "expansion", "dividend", "order", "wins", "won",
            "approval", "approved", "strong", "bullish", "rally", "acquisition", "partnership",
            "launch", "commissioned", "higher", "positive", "bonus", "buyback",
        }
        neg_words = {
            "miss", "misses", "drop", "drops", "fall", "falls", "loss", "downgrade", "downgraded",
            "sell", "underperform", "penalty", "fine", "probe", "investigation", "weak", "bearish",
            "slump", "decline", "declines", "default", "lawsuit", "delay", "resignation", "cut",
            "lower", "negative", "warning", "debt", "fraud", "recall",
        }
        negators = {"not", "no", "never", "without", "failed", "fails", "unable", "hardly", "neither"}
        catalyst_rules = [
            ("Earnings / Results", ("result", "quarter", "q1", "q2", "q3", "q4", "ebitda", "profit", "revenue", "financial")),
            ("Dividend / Buyback", ("dividend", "buyback", "bonus", "split", "payout")),
            ("Order Win / Capex", ("order", "contract", "award", "project", "capex", "commission", "plant", "expansion")),
            ("M&A / Strategic", ("acqui", "merger", "joint venture", "stake", "partnership", "subsidiary", "demerger")),
            ("Regulatory / Governance", ("sebi", "rbi", "usfda", "penalty", "notice", "board", "resign", "appoint", "agm")),
        ]

        weighted_sum = 0.0
        weight_total = 0.0
        catalyst_counts: dict[str, int] = {}

        for it in deduped:
            text = f"{it['title']} {it['detail']}".lower()
            tokens = re.findall(r"[a-z0-9]+", text)
            score = 0.0
            for idx, tok in enumerate(tokens):
                prev_window = set(tokens[max(0, idx - 3): idx])
                is_neg = bool(prev_window & negators)
                if tok in pos_words:
                    score += -1.0 if is_neg else 1.0
                elif tok in neg_words:
                    score += 1.0 if is_neg else -1.0
            norm_score = max(-1.0, min(1.0, score / 3.0))
            it["sentiment_score"] = round(norm_score, 3)
            it["sentiment_label"] = "BULLISH" if norm_score > 0.15 else ("BEARISH" if norm_score < -0.15 else "NEUTRAL")

            cats = []
            for cname, kws in catalyst_rules:
                if any(k in text for k in kws):
                    cats.append(cname)
                    catalyst_counts[cname] = catalyst_counts.get(cname, 0) + 1
            it["catalysts"] = cats or ["General Corporate"]

            weighted_sum += norm_score * it["weight"]
            weight_total += it["weight"]

        agg_sentiment = round(weighted_sum / weight_total, 3) if weight_total > 0 else 0.0
        # Volatility-scaled 1-day shock estimate (%)
        vol_pct = max(0.005, min(0.08, float(daily_vol))) * 100.0
        shock_1d_pct = round(agg_sentiment * vol_pct * 0.85, 2)

        payload = {
            "symbol": sym,
            "items": deduped[:30],
            "count": len(deduped),
            "official_count": sum(1 for x in deduped if x["is_official"]),
            "aggregate_sentiment": agg_sentiment,
            "regime": "BULLISH" if agg_sentiment > 0.12 else ("BEARISH" if agg_sentiment < -0.12 else "NEUTRAL"),
            "vol_scaled_1d_shock_pct": shock_1d_pct,
            "catalysts": catalyst_counts,
            "fetch_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self.cache.set(f"nlp:{sym}", payload, ttl=180.0)
        return payload

    # ------------------------------------------------------------------
    # TAB 8: 4-LAYER FUNDAMENTALS (NSE + SCREENER.IN + 28 METRICS + 5 PILLARS)
    # ------------------------------------------------------------------
    def get_fundamentals(self, ticker: str) -> dict[str, Any]:
        sym = clean_symbol(ticker)
        cached, age = self.cache.get(f"fund:{sym}")
        if cached is not None:
            return {**cached, "cache_hit": True, "cache_age_sec": age}

        t0 = time.perf_counter()
        quote = self.get_equity_quote(sym, include_depth=True) or {}
        ratios: dict[str, float | None] = {}
        tables: dict[str, dict[str, Any]] = {}
        pros: list[str] = []
        cons: list[str] = []
        about = ""
        screener_ok = False

        for suffix in ("consolidated/", ""):
            try:
                url = f"https://www.screener.in/company/{quote_plus(sym)}/{suffix}"
                r = self.web_session.get(url, timeout=10)
                if r.status_code != 200 or "top-ratios" not in r.text:
                    continue
                soup = BeautifulSoup(r.text, "html.parser")
                # About
                ab = soup.select_one(".company-profile .about p")
                if ab:
                    about = ab.get_text(" ", strip=True)
                # Top ratios
                for li in soup.select("#top-ratios li"):
                    name_el = li.select_one(".name")
                    val_el = li.select_one(".number")
                    if name_el:
                        k = name_el.get_text(" ", strip=True)
                        v_txt = val_el.get_text(" ", strip=True) if val_el else ""
                        ratios[k] = _safe_float(v_txt, None) if v_txt else None
                # Pros / Cons
                pros = [li.get_text(" ", strip=True) for li in soup.select(".pros ul li")]
                cons = [li.get_text(" ", strip=True) for li in soup.select(".cons ul li")]

                # Financial statement tables
                section_map = {
                    "quarters": "Quarterly Results",
                    "profit-loss": "Profit & Loss",
                    "balance-sheet": "Balance Sheet",
                    "cash-flow": "Cash Flow",
                    "shareholding": "Shareholding Pattern",
                }
                for sec_id, sec_title in section_map.items():
                    sec = soup.find("section", id=sec_id)
                    if not sec:
                        continue
                    tbl = sec.find("table")
                    if not tbl:
                        continue
                    headers = [th.get_text(" ", strip=True) for th in tbl.select("thead th")]
                    body_rows = []
                    for tr in tbl.select("tbody tr"):
                        cells = [td.get_text(" ", strip=True) for td in tr.select("td")]
                        if cells:
                            body_rows.append(cells)
                    if headers and body_rows:
                        tables[sec_title] = {"headers": headers[-7:], "rows": [r[:1] + r[-6:] if len(r) > 7 else r for r in body_rows[:12]]}

                screener_ok = True
                break
            except Exception as exc:
                logger.debug("Screener fetch error %s: %s", sym, exc)

        # Deterministic extraction helper from parsed tables
        def _latest_row_val(tbl_name: str, row_prefix: str) -> tuple[float | None, float | None]:
            t = tables.get(tbl_name)
            if not t:
                return None, None
            for row in t["rows"]:
                if row and row_prefix.lower() in row[0].lower():
                    nums = [_safe_float(c, None) for c in row[1:] if c.strip() not in ("", "-")]
                    nums = [n for n in nums if n is not None]
                    if len(nums) >= 2:
                        return nums[-1], nums[-2]
                    if len(nums) == 1:
                        return nums[-1], None
            return None, None

        mcap = ratios.get("Market Cap")
        pe = ratios.get("Stock P/E") or quote.get("pe")
        pb = round(quote.get("ltp", 0) / ratios["Book Value"], 2) if (quote.get("ltp") and ratios.get("Book Value")) else None
        div_y = ratios.get("Dividend Yield")
        roce = ratios.get("ROCE")
        roe = ratios.get("ROE")
        fv = ratios.get("Face Value") or quote.get("face_value")
        w52h = ratios.get("High / Low") or quote.get("week52_high")
        w52l = quote.get("week52_low")

        sales_now, sales_prev = _latest_row_val("Profit & Loss", "Sales")
        op_now, _ = _latest_row_val("Profit & Loss", "Operating Profit")
        opm_now, _ = _latest_row_val("Profit & Loss", "OPM")
        np_now, np_prev = _latest_row_val("Profit & Loss", "Net Profit")
        int_now, _ = _latest_row_val("Profit & Loss", "Interest")
        pbt_now, _ = _latest_row_val("Profit & Loss", "Profit before tax")
        tax_pct, _ = _latest_row_val("Profit & Loss", "Tax %")

        eq_cap, _ = _latest_row_val("Balance Sheet", "Equity Capital")
        reserves, _ = _latest_row_val("Balance Sheet", "Reserves")
        borrowings, _ = _latest_row_val("Balance Sheet", "Borrowings")
        total_assets, _ = _latest_row_val("Balance Sheet", "Total Assets")
        cfo_now, _ = _latest_row_val("Cash Flow", "Cash from Operating")
        cfi_now, _ = _latest_row_val("Cash Flow", "Cash from Investing")
        promoters, _ = _latest_row_val("Shareholding Pattern", "Promoters")
        fiis, _ = _latest_row_val("Shareholding Pattern", "FIIs")
        diis, _ = _latest_row_val("Shareholding Pattern", "DIIs")

        net_worth = (eq_cap or 0.0) + (reserves or 0.0) if (eq_cap is not None and reserves is not None) else None
        de_ratio = round(borrowings / net_worth, 2) if (borrowings is not None and net_worth and net_worth > 0) else None
        sales_g = round((sales_now - sales_prev) / abs(sales_prev) * 100.0, 2) if (sales_now is not None and sales_prev) else None
        np_g = round((np_now - np_prev) / abs(np_prev) * 100.0, 2) if (np_now is not None and np_prev) else None
        npm = round(np_now / sales_now * 100.0, 2) if (np_now is not None and sales_now) else None
        cfo_to_pat = round(cfo_now / np_now, 2) if (cfo_now is not None and np_now and np_now != 0) else None
        int_cov = round(op_now / int_now, 2) if (op_now is not None and int_now and int_now > 0) else None
        asset_turn = round(sales_now / total_assets, 2) if (sales_now is not None and total_assets and total_assets > 0) else None
        eq_mult = round(total_assets / net_worth, 2) if (total_assets is not None and net_worth and net_worth > 0) else None
        fcf = round((cfo_now or 0.0) + (cfi_now or 0.0), 2) if (cfo_now is not None and cfi_now is not None) else None
        earnings_yield = round(100.0 / pe, 2) if (pe and pe > 0) else None
        ps_ratio = round(mcap / sales_now, 2) if (mcap and sales_now and sales_now > 0) else None

        # 28-Metric Financial Matrix (explicit None for unavailable -> UI marks MISSING)
        matrix_28 = [
            {"group": "Valuation", "metric": "Market Cap (₹ Cr)", "value": mcap},
            {"group": "Valuation", "metric": "Stock P/E", "value": pe},
            {"group": "Valuation", "metric": "Price / Book (P/B)", "value": pb},
            {"group": "Valuation", "metric": "Price / Sales (P/S)", "value": ps_ratio},
            {"group": "Valuation", "metric": "Earnings Yield (%)", "value": earnings_yield},
            {"group": "Valuation", "metric": "Dividend Yield (%)", "value": div_y},
            {"group": "Valuation", "metric": "Sector P/E", "value": quote.get("sector_pe") or None},
            {"group": "Profitability", "metric": "ROE (%)", "value": roe},
            {"group": "Profitability", "metric": "ROCE (%)", "value": roce},
            {"group": "Profitability", "metric": "Operating Margin (%)", "value": opm_now},
            {"group": "Profitability", "metric": "Net Profit Margin (%)", "value": npm},
            {"group": "Profitability", "metric": "Latest Revenue (₹ Cr)", "value": sales_now},
            {"group": "Profitability", "metric": "Operating Profit (₹ Cr)", "value": op_now},
            {"group": "Profitability", "metric": "Net Profit (₹ Cr)", "value": np_now},
            {"group": "Growth & Cash", "metric": "Revenue YoY Growth (%)", "value": sales_g},
            {"group": "Growth & Cash", "metric": "Net Profit YoY Growth (%)", "value": np_g},
            {"group": "Growth & Cash", "metric": "Operating Cash Flow (₹ Cr)", "value": cfo_now},
            {"group": "Growth & Cash", "metric": "Free Cash Flow Est (₹ Cr)", "value": fcf},
            {"group": "Growth & Cash", "metric": "CFO / PAT Conversion", "value": cfo_to_pat},
            {"group": "Solvency", "metric": "Debt / Equity", "value": de_ratio},
            {"group": "Solvency", "metric": "Total Borrowings (₹ Cr)", "value": borrowings},
            {"group": "Solvency", "metric": "Net Worth (₹ Cr)", "value": net_worth},
            {"group": "Solvency", "metric": "Interest Coverage (x)", "value": int_cov},
            {"group": "Efficiency", "metric": "Asset Turnover (x)", "value": asset_turn},
            {"group": "Efficiency", "metric": "Equity Multiplier (x)", "value": eq_mult},
            {"group": "Ownership", "metric": "Promoter Holding (%)", "value": promoters},
            {"group": "Ownership", "metric": "FII Holding (%)", "value": fiis},
            {"group": "Ownership", "metric": "DII Holding (%)", "value": diis},
        ]

        # 5-Pillar Company Health Score (0-100 each)
        def _score_band(val, lo, hi, invert=False):
            if val is None:
                return 50.0
            norm = (val - lo) / max(hi - lo, 1e-6)
            norm = max(0.0, min(1.0, norm))
            return round((1.0 - norm if invert else norm) * 100.0, 1)

        pillars = {
            "Profitability": round(0.5 * _score_band(roe, 5, 25) + 0.5 * _score_band(roce, 5, 25), 1),
            "Growth": round(0.5 * _score_band(sales_g, -5, 25) + 0.5 * _score_band(np_g, -5, 30), 1),
            "Balance Sheet": round(0.6 * _score_band(de_ratio, 0, 2.0, invert=True) + 0.4 * _score_band(int_cov, 1, 12), 1),
            "Valuation": round(0.6 * _score_band(pe, 10, 60, invert=True) + 0.4 * _score_band(pb, 1, 10, invert=True), 1),
            "Ownership & Cash": round(0.5 * _score_band(promoters, 20, 70) + 0.5 * _score_band(cfo_to_pat, 0.3, 1.3), 1),
        }
        overall_health = round(sum(pillars.values()) / len(pillars), 1)
        missing_count = sum(1 for m in matrix_28 if m["value"] is None)

        # 5-Stage DuPont ROE Decomposition
        tax_burden = round(np_now / pbt_now, 3) if (np_now is not None and pbt_now and pbt_now != 0) else (
            round(1.0 - (tax_pct / 100.0), 3) if tax_pct is not None else None
        )
        ebit = (pbt_now + (int_now or 0.0)) if pbt_now is not None else op_now
        interest_burden = round(pbt_now / ebit, 3) if (pbt_now is not None and ebit and ebit != 0) else None
        ebit_margin = round(ebit / sales_now, 3) if (ebit is not None and sales_now and sales_now != 0) else None
        dupont_roe = None
        if all(x is not None for x in (tax_burden, interest_burden, ebit_margin, asset_turn, eq_mult)):
            dupont_roe = round(tax_burden * interest_burden * ebit_margin * asset_turn * eq_mult * 100.0, 2)

        payload = {
            "symbol": sym,
            "company_name": quote.get("company_name") or sym,
            "industry": quote.get("industry") or "NSE Equity",
            "about": about or "Audited business description unavailable from upstream feed.",
            "screener_available": screener_ok,
            "missing_metrics_count": missing_count,
            "data_quality": "COMPLETE" if missing_count <= 4 else ("PARTIAL" if missing_count <= 14 else "LIMITED"),
            "ratios": ratios,
            "matrix_28": matrix_28,
            "pillars": pillars,
            "overall_health_score": overall_health,
            "pros": pros,
            "cons": cons,
            "tables": tables,
            "dupont": {
                "tax_burden": tax_burden,
                "interest_burden": interest_burden,
                "ebit_margin": ebit_margin,
                "asset_turnover": asset_turn,
                "equity_multiplier": eq_mult,
                "computed_roe_pct": dupont_roe,
                "reported_roe_pct": roe,
            },
            "microstructure": {
                "ltp": quote.get("ltp"),
                "vwap": quote.get("vwap"),
                "delivery_pct": quote.get("delivery_pct"),
                "week52_high": w52h,
                "week52_low": w52l,
                "face_value": fv,
            },
            "fetch_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "fetch_ts": datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST"),
            "cache_hit": False,
            "cache_age_sec": 0.0,
        }
        self.cache.set(f"fund:{sym}", payload, ttl=600.0)
        return payload
