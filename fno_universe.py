"""
QuantShelby — Full NSE F&O Equity Universe (218 Active Stocks) & Stat-Arb Pairs
-------------------------------------------------------------------------------
Maintains the full NSE Futures & Options single-stock universe with live sync
from Zerodha Kite's public NFO contract dump (https://api.kite.trade/instruments/NFO)
and an offline 218-stock built-in registry so scanners never break offline.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any
import pandas as pd
import requests

INDEX_UNDERLYINGS = {
    "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX", "BANKEX"
}

# Built-in 218-stock NSE F&O Equity Universe (Active NSE Derivatives Segment)
FNO_STOCKS_218: list[str] = [
    "360ONE", "ABB", "ABCAPITAL", "ABFRL", "ACC", "ADANIENSOL", "ADANIENT", "ADANIGREEN",
    "ADANIPORTS", "ADANIPOWER", "ALKEM", "AMBER", "AMBUJACEM", "ANGELONE", "APLAPOLLO",
    "APOLLOHOSP", "APOLLOTYRE", "ASHOKLEY", "ASIANPAINT", "ASTRAL", "ATGL", "AUBANK",
    "AUROPHARMA", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE", "BALKRISIND",
    "BANDHANBNK", "BANKBARODA", "BANKINDIA", "BDL", "BEL", "BHARATFORG", "BHARTIARTL",
    "BHEL", "BIOCON", "BLUESTARCO", "BOSCHLTD", "BPCL", "BRITANNIA", "BSE", "BSOFT",
    "CAMS", "CANBK", "CDSL", "CESC", "CGPOWER", "CHAMBLFERT", "CHOLAFIN", "CIPLA",
    "COALINDIA", "COCHINSHIP", "COFORGE", "COLPAL", "CONCOR", "CROMPTON", "CUMMINSIND",
    "CYIENT", "DABUR", "DALBHARAT", "DEEPAKNTR", "DELHIVERY", "DIVISLAB", "DIXON",
    "DLF", "DMART", "DRREDDY", "EICHERMOT", "ESCORTS", "ETERNAL", "EXIDEIND",
    "FEDERALBNK", "FORTIS", "GAIL", "GLENMARK", "GMRAIRPORT", "GNFC", "GODREJCP",
    "GODREJPROP", "GRANULES", "GRASIM", "GUJGASLTD", "HAL", "HAVELLS", "HCLTECH",
    "HDFCAMC", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HFCL", "HINDALCO", "HINDCOPPER",
    "HINDPETRO", "HINDUNILVR", "HUDCO", "ICICIBANK", "ICICIGI", "ICICIPRULI", "IDEA",
    "IDFCFIRSTB", "IEX", "IGL", "IIFL", "INDHOTEL", "INDIANB", "INDIGO", "INDUSINDBK",
    "INDUSTOWER", "INFY", "INOXWIND", "IOC", "IPCALAB", "IRCTC", "IREDA", "IRFC",
    "ITC", "JINDALSTEL", "JIOFIN", "JKCEMENT", "JSL", "JSWENERGY", "JSWSTEEL",
    "JUBLFOOD", "KALYANKJIL", "KAYNES", "KEI", "KFINTECH", "KOTAKBANK", "KPITTECH",
    "LAURUSLABS", "LICHSGFIN", "LICI", "LODHA", "LT", "LTF", "LTIM", "LTTS",
    "LUPIN", "M&M", "M&MFIN", "MANAPPURAM", "MANKIND", "MARICO", "MARUTI", "MAXHEALTH",
    "MAZDOCK", "MCX", "METROPOLIS", "MFSL", "MGL", "MOTHERSON", "MPHASIS", "MRF",
    "MUTHOOTFIN", "NATIONALUM", "NAUKRI", "NAVINFLUOR", "NBCC", "NCC", "NESTLEIND",
    "NHPC", "NMDC", "NTPC", "NUVAMA", "NYKAA", "OBEROIRLTY", "OFSS", "OIL",
    "ONGC", "PAGEIND", "PATANJALI", "PAYTM", "PEL", "PERSISTENT", "PETRONET", "PFC",
    "PGEL", "PHOENIXLTD", "PIDILITIND", "PIIND", "PNB", "PNBHOUSING", "POLICYBZR",
    "POLYCAB", "POONAWALLA", "POWERGRID", "PPLPHARMA", "PRESTIGE", "PVRINOX", "RAMCOCEM",
    "RBLBANK", "RECLTD", "RELIANCE", "RVNL", "SAIL", "SAMMAANCAP", "SBICARD", "SBILIFE",
    "SBIN", "SHREECEM", "SHRIRAMFIN", "SIEMENS", "SJVN", "SOLARINDS", "SONACOMS",
    "SRF", "SUNPHARMA", "SUPREMEIND", "SUZLON", "SYNGENE", "TATACHEM", "TATACOMM",
    "TATACONSUM", "TATAELXSI", "TATAMOTORS", "TATAPOWER", "TATASTEEL",
]


# NSE Circular (Dec 9, 2026): 7 New Securities Joining F&O Segment Effective Dec 30, 2026
FNO_UPCOMING_DEC30_2026: list[str] = [
    "CUPID", "GROWW", "HBLENGINE", "LENSKART", "LLOYDSME", "TDPOWERSYS", "WOCKPHARMA"
]

# High-Liquidity Intra-Sector Stat-Arb Cointegration Pairs (NSE F&O)
FNO_STAT_ARB_PAIRS: list[tuple[str, str, str]] = [
    ("HDFCBANK", "ICICIBANK", "PRIVATE_BANKS"),
    ("SBIN", "BANKBARODA", "PSU_BANKS"),
    ("TCS", "INFY", "IT_SERVICES"),
    ("HCLTECH", "TECHM", "IT_SERVICES"),
    ("TATASTEEL", "JSWSTEEL", "METALS"),
    ("HINDALCO", "VEDL", "METALS"),
    ("SUNPHARMA", "CIPLA", "PHARMA"),
    ("DRREDDY", "LUPIN", "PHARMA"),
    ("MARUTI", "M&M", "AUTO"),
    ("BAJAJ-AUTO", "EICHERMOT", "AUTO"),
    ("RELIANCE", "ONGC", "ENERGY"),
    ("BPCL", "IOC", "OMCS"),
    ("BAJFINANCE", "BAJAJFINSV", "NBFC"),
    ("PFC", "RECLTD", "POWER_FIN"),
    ("LT", "SIEMENS", "CAP_GOODS"),
    ("DLF", "GODREJPROP", "REALTY"),
    ("ULTRACEMCO", "GRASIM", "CEMENT"),
    ("ITC", "HINDUNILVR", "FMCG"),
    ("HAL", "BEL", "DEFENCE"),
    ("BSE", "CDSL", "CAPITAL_MKTS"),
]


class NSEFnOUniverse:
    """Syncs all active NSE F&O stocks (218+ equities) & exact lot sizes from Kite NFO master."""

    KITE_NFO_URL = "https://api.kite.trade/instruments/NFO"

    def __init__(self, cache_path: str | Path | None = None):
        here = Path(__file__).resolve().parent
        self.cache_path = Path(cache_path) if cache_path else (here / "fno_universe_cache.json")
        self.universe: dict[str, dict[str, Any]] = {}
        self.source: str = "Built-in 218 F&O Registry"
        self.synced_at: float = 0.0
        self._load_builtin()

    def _load_builtin(self) -> None:
        self.universe = {
            sym: {
                "symbol": sym,
                "lot_size": 1,
                "near_fut_symbol": f"{sym}FUT",
                "near_expiry": "",
                "tick_size": 0.05,
                "segment": "NFO",
            }
            for sym in FNO_STOCKS_218
        }

    def sync(self, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        if not force_refresh and self.cache_path.exists():
            try:
                age = time.time() - self.cache_path.stat().st_mtime
                if age < 14400:
                    data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and len(data) >= 180:
                        self.universe = data
                        self.source = f"Kite NFO Cache ({len(data)} F&O Stocks)"
                        self.synced_at = self.cache_path.stat().st_mtime
                        return self.universe
            except Exception:
                pass

        try:
            resp = requests.get(self.KITE_NFO_URL, timeout=12)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            fut_df = df[(df["instrument_type"] == "FUT") & (~df["name"].isin(INDEX_UNDERLYINGS))].copy()
            fut_df = fut_df.sort_values("expiry").drop_duplicates(subset=["name"], keep="first")

            if len(fut_df) >= 150:
                synced: dict[str, dict[str, Any]] = {}
                for _, row in fut_df.iterrows():
                    sym = str(row["name"]).strip().upper()
                    if not sym or " " in sym:
                        continue
                    synced[sym] = {
                        "symbol": sym,
                        "lot_size": int(row["lot_size"]),
                        "near_fut_symbol": str(row["tradingsymbol"]),
                        "near_expiry": str(row["expiry"]),
                        "tick_size": float(row.get("tick_size", 0.05) or 0.05),
                        "segment": "NFO",
                    }
                self.universe = synced
                self.source = f"Live Kite NFO Master ({len(synced)} F&O Stocks)"
                self.synced_at = time.time()
                try:
                    self.cache_path.write_text(json.dumps(synced, indent=2), encoding="utf-8")
                except Exception:
                    pass
                return self.universe
        except Exception:
            pass

        self.source = f"Built-in NSE F&O Registry ({len(self.universe)} Stocks)"
        return self.universe

    def get_symbols(self) -> list[str]:
        return sorted(self.universe.keys())

    def get_lot_size(self, symbol: str) -> int:
        info = self.universe.get(symbol.upper())
        return int(info.get("lot_size", 1)) if info else 1
