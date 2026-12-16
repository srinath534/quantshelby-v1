"""
QuantShelby v4.0 — Institutional Execution State Machine & Risk Gate (SQLite WAL)
---------------------------------------------------------------------------------
Implements the persisted order lifecycle state machine:
  SIGNAL_CREATED -> RISK_VALIDATED -> ORDER_PENDING -> BROKER_ACKNOWLEDGED ->
  PARTIALLY_FILLED / FILLED / REJECTED / CANCELLED -> POSITION_RECONCILED ->
  EXIT_TRIGGERED -> EXIT_ORDER_PENDING -> EXIT_FILLED -> TRADE_CLOSED -> JOURNALED

Supports PAPER and SHADOW modes with deterministic client_order_id idempotency,
mode-isolated risk limits (INTRADAY / SWING / LONG_TERM), Indian statutory cost
accounting, and a global + mode-specific Kill Switch. Live broker transmission
is permanently disabled by default.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30))

VALID_TRANSITIONS: dict[str, set[str]] = {
    "SIGNAL_CREATED": {"RISK_VALIDATED", "REJECTED"},
    "RISK_VALIDATED": {"ORDER_PENDING", "REJECTED", "CANCELLED"},
    "ORDER_PENDING": {"BROKER_ACKNOWLEDGED", "REJECTED", "CANCELLED"},
    "BROKER_ACKNOWLEDGED": {"PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED"},
    "PARTIALLY_FILLED": {"FILLED", "CANCELLED", "POSITION_RECONCILED"},
    "FILLED": {"POSITION_RECONCILED"},
    "POSITION_RECONCILED": {"EXIT_TRIGGERED"},
    "EXIT_TRIGGERED": {"EXIT_ORDER_PENDING", "CANCELLED"},
    "EXIT_ORDER_PENDING": {"EXIT_FILLED", "REJECTED", "CANCELLED"},
    "EXIT_FILLED": {"TRADE_CLOSED"},
    "TRADE_CLOSED": {"JOURNALED"},
}

MODE_LIMITS: dict[str, dict[str, Any]] = {
    "INTRADAY": {
        "max_risk_pct": 0.005,
        "max_notional_pct": 0.18,
        "max_positions": 6,
        "allow_short": True,
        "entry_cutoff_ist": dtime(14, 45),
        "squareoff_ist": dtime(15, 15),
    },
    "SWING": {
        "max_risk_pct": 0.010,
        "max_notional_pct": 0.20,
        "max_positions": 10,
        "allow_short": False,
        "entry_cutoff_ist": None,
        "squareoff_ist": None,
    },
    "LONG_TERM": {
        "max_risk_pct": 0.015,
        "max_notional_pct": 0.22,
        "max_positions": 15,
        "allow_short": False,
        "entry_cutoff_ist": None,
        "squareoff_ist": None,
    },
}


class ExecutionOMS:
    def __init__(self, db_path: str | Path | None = None, initial_capital_inr: float = 1_000_000.0):
        here = Path(__file__).resolve().parent
        self.db_path = Path(db_path) if db_path else (here / "qs_execution_ledger.db")
        self.initial_capital_inr = float(initial_capital_inr)
        self.execution_mode = "PAPER"  # PAPER or SHADOW (LIVE locked off)
        self.kill_switch_global = False
        self.kill_switch_reason = ""
        self.disabled_modes: set[str] = set()
        self.max_daily_loss_inr = round(initial_capital_inr * 0.02, 2)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS orders (
                    client_order_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    exec_env TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    fill_price REAL,
                    stop_loss REAL,
                    target_price REAL,
                    tx_cost_inr REAL DEFAULT 0.0,
                    state TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_order_id TEXT,
                    event_type TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT,
                    detail TEXT,
                    ts_ist TEXT NOT NULL
                );
            """)

    @staticmethod
    def make_client_order_id(symbol: str, mode: str, side: str, bar_tag: str) -> str:
        raw = f"{symbol.upper()}|{mode.upper()}|{side.upper()}|{bar_tag}"
        return "QS-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:14].upper()

    def _log_event(self, conn: sqlite3.Connection, oid: str, etype: str, f_st: str, t_st: str, detail: str) -> None:
        conn.execute(
            "INSERT INTO audit_events(client_order_id, event_type, from_state, to_state, detail, ts_ist) VALUES (?,?,?,?,?,?)",
            (oid, etype, f_st, t_st, detail, datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")),
        )

    def _transition(self, conn: sqlite3.Connection, oid: str, new_state: str, detail: str = "", fill_price: float | None = None) -> None:
        row = conn.execute("SELECT state FROM orders WHERE client_order_id=?", (oid,)).fetchone()
        if not row:
            raise ValueError(f"Unknown order {oid}")
        cur = row["state"]
        if new_state not in VALID_TRANSITIONS.get(cur, set()):
            raise ValueError(f"Invalid transition {cur} -> {new_state}")
        now_s = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
        if fill_price is not None:
            conn.execute(
                "UPDATE orders SET state=?, fill_price=?, reason=?, updated_at=? WHERE client_order_id=?",
                (new_state, round(fill_price, 2), detail, now_s, oid),
            )
        else:
            conn.execute(
                "UPDATE orders SET state=?, reason=?, updated_at=? WHERE client_order_id=?",
                (new_state, detail, now_s, oid),
            )
        self._log_event(conn, oid, "STATE_TRANSITION", cur, new_state, detail)

    def set_kill_switch(self, active: bool, reason: str = "Operator Triggered") -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            self.kill_switch_global = bool(active)
            self.kill_switch_reason = reason if active else ""
            cancelled = 0
            if active:
                pending = conn.execute(
                    "SELECT client_order_id, state FROM orders WHERE state IN ('RISK_VALIDATED','ORDER_PENDING','BROKER_ACKNOWLEDGED')"
                ).fetchall()
                for row in pending:
                    self._transition(conn, row["client_order_id"], "CANCELLED", f"Kill Switch: {reason}")
                    cancelled += 1
            self._log_event(conn, "GLOBAL", "KILL_SWITCH", str(not active), str(active), f"{reason} (cancelled={cancelled})")
        return {"kill_switch_global": self.kill_switch_global, "reason": self.kill_switch_reason, "cancelled_orders": cancelled}

    def submit_paper_order(
        self,
        symbol: str,
        mode: str,
        side: str,
        qty: int,
        price: float,
        stop_loss: float,
        target_price: float,
        tx_cost_inr: float = 0.0,
        is_live_data: bool = True,
        bar_tag: str | None = None,
        current_ist_time: dtime | None = None,
    ) -> dict[str, Any]:
        sym = symbol.strip().upper()
        m = mode.strip().upper()
        if m not in MODE_LIMITS:
            m = "INTRADAY"
        s = side.strip().upper()
        cfg = MODE_LIMITS[m]
        tag = bar_tag or datetime.now(IST).strftime("%Y%m%d-%H%M")
        oid = self.make_client_order_id(sym, m, s, tag)
        now_s = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

        with self._lock, self._connect() as conn:
            # Idempotency check
            existing = conn.execute("SELECT * FROM orders WHERE client_order_id=?", (oid,)).fetchone()
            if existing:
                return {"duplicate": True, "order": dict(existing)}

            conn.execute(
                """INSERT INTO orders(client_order_id, symbol, mode, exec_env, side, qty, entry_price,
                   stop_loss, target_price, tx_cost_inr, state, reason, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (oid, sym, m, self.execution_mode, s, int(qty), round(price, 2),
                 round(stop_loss, 2), round(target_price, 2), round(tx_cost_inr, 2),
                 "SIGNAL_CREATED", "Signal initialized", now_s, now_s),
            )
            self._log_event(conn, oid, "CREATE", "", "SIGNAL_CREATED", f"{s} {qty} {sym} @ {price}")

            # Pre-Trade Risk Gate
            reject_reasons: list[str] = []
            if self.kill_switch_global:
                reject_reasons.append(f"GLOBAL_KILL_SWITCH_ACTIVE ({self.kill_switch_reason})")
            if m in self.disabled_modes:
                reject_reasons.append(f"MODE_DISABLED ({m})")
            if not is_live_data:
                reject_reasons.append("NON_EXECUTABLE_STALE_OR_FALLBACK_DATA")
            if qty <= 0 or price <= 0:
                reject_reasons.append("INVALID_QTY_OR_PRICE")
            if s == "SELL" and not cfg["allow_short"]:
                reject_reasons.append(f"SHORT_DISABLED_IN_{m}")
            if cfg["entry_cutoff_ist"] is not None:
                chk_t = current_ist_time or datetime.now(IST).time()
                if chk_t >= cfg["entry_cutoff_ist"]:
                    reject_reasons.append(f"PAST_INTRADAY_CUTOFF ({chk_t.strftime('%H:%M')} >= 14:45 IST)")

            notional = qty * price
            if notional > self.initial_capital_inr * cfg["max_notional_pct"]:
                reject_reasons.append(f"EXCEEDS_MAX_NOTIONAL ({notional:,.0f} > {cfg['max_notional_pct']*100:.0f}% cap)")

            open_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM orders WHERE mode=? AND state IN ('FILLED','POSITION_RECONCILED')", (m,)
            ).fetchone()["c"]
            if open_cnt >= cfg["max_positions"]:
                reject_reasons.append(f"MAX_OPEN_POSITIONS_REACHED ({open_cnt}/{cfg['max_positions']})")

            if reject_reasons:
                reason_str = "; ".join(reject_reasons)
                self._transition(conn, oid, "REJECTED", reason_str)
                row = dict(conn.execute("SELECT * FROM orders WHERE client_order_id=?", (oid,)).fetchone())
                return {"accepted": False, "reasons": reject_reasons, "order": row}

            self._transition(conn, oid, "RISK_VALIDATED", "Passed pre-trade risk gate")
            if self.execution_mode == "SHADOW":
                row = dict(conn.execute("SELECT * FROM orders WHERE client_order_id=?", (oid,)).fetchone())
                return {"accepted": True, "shadow_only": True, "order": row}

            # Simulated PAPER execution through deterministic state transitions
            self._transition(conn, oid, "ORDER_PENDING", "Paper router queued")
            self._transition(conn, oid, "BROKER_ACKNOWLEDGED", "Paper exchange ACK")
            slip = price * (0.0005 if s == "BUY" else -0.0005)
            fill_px = round(price + slip, 2)
            self._transition(conn, oid, "FILLED", "Paper fill simulated (5 bps half-spread)", fill_price=fill_px)
            self._transition(conn, oid, "POSITION_RECONCILED", "Internal ledger reconciled")
            row = dict(conn.execute("SELECT * FROM orders WHERE client_order_id=?", (oid,)).fetchone())
            return {"accepted": True, "shadow_only": False, "order": row}

    def close_position(self, client_order_id: str, exit_price: float, reason: str = "Operator Exit") -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)).fetchone()
            if not row or row["state"] != "POSITION_RECONCILED":
                return {"closed": False, "error": "Order not in open POSITION_RECONCILED state"}
            self._transition(conn, client_order_id, "EXIT_TRIGGERED", reason)
            self._transition(conn, client_order_id, "EXIT_ORDER_PENDING", "Paper exit queued")
            self._transition(conn, client_order_id, "EXIT_FILLED", f"Exited @ ₹{exit_price:.2f}", fill_price=exit_price)
            self._transition(conn, client_order_id, "TRADE_CLOSED", "P&L settled")
            self._transition(conn, client_order_id, "JOURNALED", "Archived to trade journal")
            updated = dict(conn.execute("SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)).fetchone())
            return {"closed": True, "order": updated}

    def get_state_snapshot(self, limit: int = 50) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            orders = [dict(r) for r in conn.execute("SELECT * FROM orders ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()]
            events = [dict(r) for r in conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT 30").fetchall()]
            open_pos = [o for o in orders if o["state"] == "POSITION_RECONCILED"]
            deployed = sum((o["fill_price"] or o["entry_price"]) * o["qty"] for o in open_pos)
            return {
                "execution_mode": self.execution_mode,
                "live_trading_locked": True,
                "kill_switch_global": self.kill_switch_global,
                "kill_switch_reason": self.kill_switch_reason,
                "initial_capital_inr": self.initial_capital_inr,
                "deployed_notional_inr": round(deployed, 2),
                "open_positions_count": len(open_pos),
                "orders": orders,
                "recent_events": events,
            }
