/* QuantShelby v4.0 — Clean Institutional Frontend Controller */
(() => {
  const $ = (id) => document.getElementById(id);
  const fmtINR = (v) => (v == null || isNaN(v)) ? "--" : "₹" + Number(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmtNum = (v, d = 2) => (v == null || isNaN(v)) ? "--" : Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });

  const state = {
    symbol: "RELIANCE", period: "1y", activeTab: "term", ws: null,
    termData: null, macroData: null, aiData: null, aiMode: "intraday", aiFilter: "ALL",
    fnoData: null, fnoMode: "intraday", fnoFilter: "ALL",
    advData: null, blkData: null, blkRegime: "ALL", nlpData: null, nlpFilter: "ALL",
    moversMode: "gainers", killSwitch: false, tickers: [],
    watchlist: JSON.parse(localStorage.getItem("qs_watchlist") || '["RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY"]'),
  };

  const _ctrls = {};
  const _cache = new Map();

  function toast(msg, type = "") {
    const c = $("toast-container");
    if (!c) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function errBox(msg, retryJs) {
    return `<div class="muted" style="padding:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;border:1px dashed var(--border-strong);border-radius:6px;">
      <span class="dn">${msg || "Live feed temporarily unavailable."}</span>
      <button class="btn-primary" onclick="${retryJs}">Retry</button>
    </div>`;
  }

  async function safeFetch(url, key = null, timeoutMs = 45000, ttlMs = 15000) {
    const force = url.includes("force=true") || url.includes("refresh_lots=true");
    if (!force && ttlMs > 0) {
      const hit = _cache.get(url);
      if (hit && (Date.now() - hit.ts) < ttlMs) return hit.data;
    }
    if (key && _ctrls[key]) { try { _ctrls[key].abort(); } catch (_) {} }
    const ctrl = new AbortController();
    if (key) _ctrls[key] = ctrl;
    let timedOut = false;
    const tm = setTimeout(() => { timedOut = true; try { ctrl.abort(); } catch (_) {} }, timeoutMs);
    try {
      const r = await fetch(url, { signal: ctrl.signal });
      const txt = await r.text();
      let d = {};
      try { d = txt ? JSON.parse(txt) : {}; } catch (_) { d = { error: `Invalid JSON (HTTP ${r.status})` }; }
      if (!r.ok) return { __err: true, error: d.error || d.detail || `HTTP ${r.status}` };
      if (ttlMs > 0 && !d.error) {
        _cache.set(url, { ts: Date.now(), data: d });
        if (_cache.size > 40) _cache.delete(_cache.keys().next().value);
      }
      return d;
    } catch (e) {
      if (timedOut) return { __err: true, error: `Timed out after ${Math.round(timeoutMs / 1000)}s — click Retry.` };
      if (e && e.name === "AbortError") return { __aborted: true };
      return { __err: true, error: e ? e.message : "Network error" };
    } finally { clearTimeout(tm); }
  }

  function downloadBlob(content, filename, mime) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([content], { type: mime }));
    a.download = filename; a.click();
    toast(`Exported ${filename}`, "ok");
  }

  // CLOCK, HEALTH & KILL SWITCH
  function startClock() {
    const tick = () => {
      const now = new Date();
      $("ist-clock").textContent = `${now.toLocaleDateString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short" })} • ${now.toLocaleTimeString("en-IN", { timeZone: "Asia/Kolkata", hour12: false })} IST`;
    };
    tick(); setInterval(tick, 1000);
  }

  async function loadHealth() {
    const h = await safeFetch("/api/health", null, 8000, 0);
    if (!h.__err) {
      $("foot-engine").textContent = `Engine: ${h.cpp_engine}`;
      if (h.market_status) $("market-status-badge").textContent = h.market_status.is_open ? "NSE OPEN" : h.market_status.state;
      state.killSwitch = Boolean(h.kill_switch_global);
      updateKillBtn();
    }
    const t = await safeFetch("/api/tickers", null, 8000, 300000);
    if (!t.__err) state.tickers = t.tickers || [];
    $("wl-count").textContent = state.watchlist.length;
  }

  function updateKillBtn() {
    const b = $("btn-kill-switch");
    b.textContent = state.killSwitch ? "KILL ACTIVE (RESET)" : "KILL SWITCH";
    b.style.background = state.killSwitch ? "#b91c1c" : "";
  }

  function connectWS(sym) {
    if (state.ws) { try { state.ws.close(); } catch (_) {} }
    try {
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live/${encodeURIComponent(sym)}`);
      state.ws = ws;
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "quote" && msg.data && msg.data.symbol === state.symbol) applyQuote(msg.data);
        } catch (_) {}
      };
    } catch (_) {}
  }

  function applyQuote(q) {
    if (!q) return;
    $("sym-title").textContent = q.symbol || state.symbol;
    $("sym-avatar").textContent = (q.symbol || state.symbol).charAt(0);
    $("sym-company").textContent = q.company_name || "";
    $("sym-price").textContent = fmtINR(q.ltp);
    const chg = Number(q.change || 0), pc = Number(q.pchange || 0);
    const chgEl = $("sym-change");
    chgEl.textContent = `${chg >= 0 ? "+" : ""}${fmtNum(chg)} (${pc >= 0 ? "+" : ""}${fmtNum(pc)}%)`;
    chgEl.className = `mono ${chg >= 0 ? "up" : "dn"}`;
    $("sym-source").textContent = `${q.source || "NSE"} • ${q.source_ts || ""}`;
    $("k-open").textContent = fmtINR(q.open);
    $("k-high").textContent = fmtINR(q.high);
    $("k-low").textContent = fmtINR(q.low);
    $("k-vwap").textContent = q.vwap ? fmtINR(q.vwap) : "--";
    $("k-52w").textContent = q.week52_high ? `${fmtNum(q.week52_high, 0)} / ${fmtNum(q.week52_low, 0)}` : "--";
    $("k-flow").textContent = q.buy_flow_pct != null ? `${q.buy_flow_pct}% Buy` : "--";
    $("k-deliv").textContent = q.delivery_pct != null ? `${q.delivery_pct}%` : "--";
    $("foot-updated").textContent = `Exchange Tick: ${q.source_ts || "--"}`;
  }

  // MACRO RIBBON & MOVERS
  async function loadMacro() {
    const m = await safeFetch("/api/macro", "macro", 25000, 12000);
    if (m.__aborted || m.__err) return;
    state.macroData = m;
    const cards = (m.indices || []).map((ix) => {
      const up = Number(ix.pchange || 0) >= 0;
      return `<div class="macro-card ${ix.ltp ? (up ? "is-up" : "is-dn") : ""}">
        <div class="macro-name">${ix.name}</div>
        <div class="macro-val mono">${ix.ltp != null ? fmtNum(ix.ltp) : "Standby"}</div>
        <div class="macro-chg mono ${ix.ltp ? (up ? "up" : "dn") : "muted"}">${ix.ltp != null ? `${up ? "+" : ""}${fmtNum(ix.change)} (${up ? "+" : ""}${fmtNum(ix.pchange)}%)` : "Retrying feed..."}</div>
      </div>`;
    });
    const b = m.breadth || { advances: 0, declines: 0, adv_pct: 50 };
    cards.push(`<div class="macro-card">
      <div class="macro-name">MARKET BREADTH</div>
      <div class="mono" style="font-size:12px;margin-top:2px;"><span class="up">▲ ${b.advances}</span> / <span class="dn">▼ ${b.declines}</span></div>
      <div class="breadth-bar"><div class="breadth-fill" style="width:${b.adv_pct}%"></div></div>
      <div class="mono muted" style="font-size:10px;">${b.adv_pct}% Advancing</div>
    </div>`);
    $("macro-ribbon").innerHTML = cards.join("");
    renderMovers();
  }

  function renderMovers() {
    if (!state.macroData) return;
    const arr = state.moversMode === "gainers" ? (state.macroData.top_gainers || []) : (state.macroData.top_losers || []);
    $("movers-tbody").innerHTML = arr.length ? arr.map((r) => `<tr>
      <td><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
      <td class="mono" style="text-align:right;">${fmtINR(r.ltp)}</td>
      <td class="mono ${r.pchange >= 0 ? "up" : "dn"}" style="text-align:right;">${r.pchange >= 0 ? "+" : ""}${fmtNum(r.pchange)}%</td>
    </tr>`).join("") : '<tr><td colspan="3" class="muted">No live movers available.</td></tr>';
  }

  // TAB 1: TERMINAL
  async function loadTerminal(force = false) {
    const sym = state.symbol;
    const t0 = performance.now();
    const d = await safeFetch(`/api/terminal/${encodeURIComponent(sym)}?period=${state.period}&force=${force}`, "term", 30000, 15000);
    if (d.__aborted) return;
    if (d.__err || d.error) {
      $("term-chart").innerHTML = errBox(d.error, `loadSymbol('${sym}')`);
      return;
    }
    state.termData = d;
    applyQuote(d.quote);
    QSCharts.drawTerminal("term-chart", d.chart, sym);
    renderForecastAndKelly(d.ml_xai);
    renderXAI(d.ml_xai);
    const uiMs = (performance.now() - t0).toFixed(0);
    const tel = d.telemetry || {};
    $("live-pill-txt").textContent = `(v4.0 • ${tel.server_total_ms || uiMs}ms)`;
    $("foot-latency").textContent = `Latency: Fetch ${tel.fetch_ms ?? 0}ms | Proc ${tel.proc_ms ?? 0}ms | UI ${uiMs}ms`;
    loadExtras(sym);
  }

  async function loadExtras(sym) {
    const ex = await safeFetch(`/api/extras/${encodeURIComponent(sym)}`, "extras", 14000, 20000);
    if (ex.__aborted || ex.__err || sym !== state.symbol) return;
    const dp = ex.depth;
    if (dp && (dp.bids?.length || dp.asks?.length)) {
      $("depth-status").textContent = "Live L2"; $("depth-status").className = "badge badge-green";
      const rows = Math.max(dp.bids.length, dp.asks.length);
      let h = '<table class="data-tbl"><thead><tr><th>Bid Qty</th><th>Bid ₹</th><th>Ask ₹</th><th style="text-align:right;">Ask Qty</th></tr></thead><tbody>';
      for (let i = 0; i < rows; i++) {
        const b = dp.bids[i] || {}, a = dp.asks[i] || {};
        h += `<tr><td class="mono muted">${b.qty ?? "--"}</td><td class="mono up">${b.price ?? "--"}</td><td class="mono dn">${a.price ?? "--"}</td><td class="mono muted" style="text-align:right;">${a.qty ?? "--"}</td></tr>`;
      }
      $("depth-container").innerHTML = h + "</tbody></table>";
      if (dp.delivery_pct != null) $("k-deliv").textContent = `${dp.delivery_pct}%`;
    } else {
      $("depth-status").textContent = "Standby"; $("depth-status").className = "badge badge-amber";
      $("depth-container").innerHTML = '<div class="muted">Genuine 5-level NSE order book unavailable (post-close or throttled). Never fabricated.</div>';
    }
    const oc = ex.option_chain;
    if (oc) {
      $("oc-badge").textContent = `PCR ${oc.pcr}`; $("oc-badge").className = "badge badge-green";
      $("oc-box").innerHTML = `<div class="grid-2" style="margin-bottom:0;">
        <div class="stat-box"><div class="stat-lbl">Max Pain (${oc.expiry})</div><div class="stat-val mono">${fmtINR(oc.max_pain)}</div></div>
        <div class="stat-box"><div class="stat-lbl">Call / Put Wall</div><div class="stat-val mono" style="font-size:13px;">${fmtNum(oc.call_wall, 0)} / ${fmtNum(oc.put_wall, 0)}</div></div>
      </div>`;
    } else {
      $("oc-badge").textContent = "Standby"; $("oc-badge").className = "badge badge-amber";
      $("oc-box").innerHTML = '<div class="muted">NSE Option Chain unavailable (non-F&amp;O or WAF throttled).</div>';
    }
  }

  function renderForecastAndKelly(ml) {
    if (!ml || !ml.forecast_cone) return;
    $("fc-badge").textContent = `${ml.signal} (${ml.predicted_return_pct >= 0 ? "+" : ""}${ml.predicted_return_pct}%)`;
    const fc = ml.forecast_cone;
    const labels = [...(fc.hist_dates || []).map((d) => d.slice(5)), ...(fc.dates || []).map((d) => d.slice(5))];
    const hLen = (fc.hist_dates || []).length;
    const histVals = [...(fc.hist_values || []), ...Array((fc.dates || []).length).fill(null)];
    const pad = Array(Math.max(0, hLen - 1)).fill(null);
    const bridge = hLen ? [fc.hist_values[hLen - 1]] : [];
    QSCharts.drawFan("fc-chart", {
      labels, histVals,
      p50: [...pad, ...bridge, ...(fc.mid || [])],
      p95: [...pad, ...bridge, ...(fc.upper_95 || [])],
      p5: [...pad, ...bridge, ...(fc.lower_95 || [])],
    });
    const k = ml.kelly || {};
    $("kelly-box").innerHTML = `<div class="grid-2" style="margin-bottom:8px;">
      <div class="stat-box green-top"><div class="stat-lbl">Half-Kelly Size</div><div class="stat-val mono up">${k.optimal_size_pct ?? "--"}%</div><div class="stat-sub">Risk/Trade: ${k.risk_per_trade_pct ?? "--"}%</div></div>
      <div class="stat-box accent-top"><div class="stat-lbl">Hurst / GARCH Vol</div><div class="stat-val mono">${ml.hurst_60 ?? "0.50"} / ${ml.garch_ann_vol_pct ?? "--"}%</div><div class="stat-sub">${ml.fractal_regime || "NEUTRAL"}</div></div>
    </div>
    <div class="mono muted" style="font-size:11px;">TP: <b class="up">${fmtINR(ml.take_profit)}</b> | SL: <b class="dn">${fmtINR(ml.stop_loss)}</b> | R:R <b class="gold">${ml.risk_reward}x</b></div>`;
  }

  // TAB 4: XAI
  function renderXAI(ml) {
    if (!ml || !ml.xai) return;
    $("xai-sym-lbl").textContent = state.symbol;
    $("xai-sig-badge").textContent = `${ml.signal} (${ml.predicted_return_pct >= 0 ? "+" : ""}${ml.predicted_return_pct}%)`;
    const x = ml.xai, m = x.metrics || {}, w = Object.entries(x.ensemble_weights || {});
    const wTxt = w.map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" • ");
    $("xai-kpis").innerHTML = `
      <div class="stat-box"><div class="stat-lbl">4-Model Ensemble</div><div class="stat-val mono" style="font-size:13px;">${w.slice(0, 2).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" / ")}</div><div class="stat-sub">${wTxt}</div></div>
      <div class="stat-box green-top"><div class="stat-lbl">Purged OOS Dir Acc</div><div class="stat-val mono up">${fmtNum(m.dir_acc, 1)}%</div><div class="stat-sub">3-Fold Expanding Split</div></div>
      <div class="stat-box accent-top"><div class="stat-lbl">Spearman IC / MAE</div><div class="stat-val mono gold">${m.spearman_ic >= 0 ? "+" : ""}${fmtNum(m.spearman_ic, 3)} / ${fmtNum(m.mae_pct, 2)}%</div><div class="stat-sub">GARCH Vol: ${ml.garch_ann_vol_pct ?? "--"}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Hurst(60) &amp; Conf</div><div class="stat-val mono">${ml.hurst_60 ?? "0.50"} (${ml.confidence_pct ?? 55}%)</div><div class="stat-sub">${ml.fractal_regime || "NEUTRAL"}</div></div>
    `;
    $("xai-narrative").textContent = x.explanation || "";
    QSCharts.drawBars("xai-pareto-chart", (x.pareto || []).slice(0, 10).map((p) => ({ label: p.feature, value: p.weight_pct, text: `${p.weight_pct}%`, color: "#d4af68" })), { horizontal: true });
    QSCharts.drawDonut("xai-donut-chart", (x.family_donut || []).map((f) => ({ label: f.family, value: f.pct })));
    QSCharts.drawBars("xai-z-chart", (x.zscores_60d || []).slice(0, 10).map((z) => ({ label: z.feature, value: z.zscore_60d, text: `${z.zscore_60d >= 0 ? "+" : ""}${z.zscore_60d}σ`, color: z.zscore_60d >= 0 ? "#38b876" : "#d44c47" })), { horizontal: true });
  }

  // TAB 2: AI ALPHA DESK
  async function runAI() {
    const mode = state.aiMode, univ = $("ai-universe").value, topN = $("ai-topn").value, deep = $("ai-deep-ml").checked;
    $("ai-meta").textContent = "Scanning live NSE universe...";
    $("ai-tbody").innerHTML = '<tr><td colspan="10" class="muted">Running C++17 OpenMP 6-Pillar Alpha Scan...</td></tr>';
    const d = await safeFetch(`/api/aidesk?index_name=${encodeURIComponent(univ)}&mode=${mode}&top_n=${topN}&deep_ml=${deep}`, "ai", 55000, 15000);
    if (d.__aborted) return;
    if (d.__err || d.error) {
      $("ai-tbody").innerHTML = `<tr><td colspan="10">${errBox(d.error, "document.getElementById('btn-run-ai').click()")}</td></tr>`;
      $("ai-podium").innerHTML = "";
      return;
    }
    state.aiData = d;
    $("ai-meta").textContent = `${d.source} • ${d.cpp_engine} • Total ${d.elapsed_ms} ms`;
    const ds = d.desk_summary || {};
    const regCls = (ds.market_regime || "").includes("RISK-ON") ? "up" : (ds.market_regime || "").includes("DEFENSIVE") ? "dn" : "";
    $("ai-kpis").innerHTML = `
      <div class="stat-box accent-top"><div class="stat-lbl">Market Regime &amp; Breadth</div><div class="stat-val ${regCls}" style="font-size:13.5px;">${ds.market_regime}</div><div class="stat-sub mono"><span class="up">▲ ${ds.advances}</span> / <span class="dn">▼ ${ds.declines}</span> (${ds.breadth_pct}% Adv)</div></div>
      <div class="stat-box green-top"><div class="stat-lbl">#1 Highest Conviction</div><div class="stat-val mono"><span class="clickable-sym" onclick="loadSymbol('${ds.top_pick}')">${ds.top_pick}</span> <span class="up">${ds.top_score}</span></div><div class="stat-sub">Click symbol for Live Chart</div></div>
      <div class="stat-box"><div class="stat-lbl">Desk Avg Score / R:R</div><div class="stat-val mono">${ds.avg_score} / <span class="gold">${ds.avg_rr}x</span></div><div class="stat-sub">Avg Conf: ${ds.avg_confidence}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Universe Scanned</div><div class="stat-val mono">${d.scanned_count} <span class="dim" style="font-size:11px;">stocks</span></div><div class="stat-sub">${d.universe} • C++17 ${d.cpp_compute_ms} ms</div></div>
    `;
    const picks = d.picks || [];
    $("ai-podium").innerHTML = picks.slice(0, 3).map((p, i) => {
      const isS = p.side === "SELL";
      const f = p.factors || { momentum: 70, structure: 70, liquidity: 70, trend: 70 };
      return `<div class="alpha-card ${isS ? "is-sell" : "is-buy"}">
        <div class="alpha-card-top">
          <div><div class="dim" style="font-size:10px;font-weight:700;">RANK #${i + 1} • ${p.risk} RISK</div><div class="alpha-sym mono" onclick="loadSymbol('${p.symbol}')">${p.symbol}</div><div class="mono" style="font-size:11.5px;">${fmtINR(p.ltp)} <span class="${p.pchange >= 0 ? "up" : "dn"}">${p.pchange >= 0 ? "+" : ""}${fmtNum(p.pchange)}%</span></div></div>
          <div style="text-align:right;"><span class="badge ${isS ? "badge-red" : "badge-green"}">${p.signal}</span><div class="mono gold" style="font-size:15px;font-weight:700;margin-top:3px;">${p.score}/100</div></div>
        </div>
        <div class="alpha-ticket mono">
          <div><div class="alpha-ticket-lbl">Entry</div><div class="alpha-ticket-val">${fmtNum(p.entry, 1)}</div></div>
          <div><div class="alpha-ticket-lbl">Target 1</div><div class="alpha-ticket-val up">${fmtNum(p.target_1, 1)}</div></div>
          <div><div class="alpha-ticket-lbl">Stop</div><div class="alpha-ticket-val dn">${fmtNum(p.stop_loss, 1)}</div></div>
          <div><div class="alpha-ticket-lbl">R:R</div><div class="alpha-ticket-val gold">${p.rr_ratio}x</div></div>
        </div>
        <div class="factor-row">${[["MOM", f.momentum], ["STR", f.structure], ["LIQ", f.liquidity], ["TRD", f.trend]].map(([l, v]) => `<div class="factor-pill"><div class="factor-pill-hdr"><span>${l}</span><b class="mono">${Math.round(v)}</b></div><div class="factor-bar"><div class="factor-bar-fill" style="width:${Math.min(100, v)}%"></div></div></div>`).join("")}</div>
        <div class="muted" style="font-size:11px;">${p.rationale}</div>
        <div class="alpha-actions"><button class="btn-primary" onclick="loadSymbol('${p.symbol}')">Chart</button><button class="btn-ghost" onclick="paperTicket('${p.symbol}','${mode.toUpperCase()}','${p.side}',${p.recommended_qty},${p.entry},${p.stop_loss},${p.target_1})">Paper Order</button></div>
      </div>`;
    }).join("");
    renderAITable();
    QSCharts.drawScatter("ai-scatter-chart", picks.slice(0, 25).map((p) => ({
      label: p.symbol, x: mode === "intraday" ? p.pchange : mode === "swing" ? p.ret_30d_pct : p.ret_1y_pct,
      y: p.score, size: (p.confidence || 70) / 10, color: p.side === "SELL" ? "#d44c47" : "#d4af68",
    })), mode === "intraday" ? "Intraday % Chg" : "Horizon Return %", "Alpha Score");
    QSCharts.drawBars("ai-factor-chart", picks.slice(0, 10).map((p) => ({
      label: p.symbol, value: p.score, text: `${p.score} (${p.rr_ratio}x)`, color: p.side === "SELL" ? "#d44c47" : "#d4af68",
    })), { horizontal: true });
  }

  function renderAITable() {
    if (!state.aiData) return;
    const q = ($("ai-filter-txt").value || "").trim().toUpperCase(), f = state.aiFilter;
    const rows = (state.aiData.picks || []).filter((p) => {
      if (f === "BUY" && p.side === "SELL") return false;
      if (f === "SELL" && p.side !== "SELL") return false;
      if (f === "HIGH" && p.score < 75) return false;
      return !q || p.symbol.includes(q);
    });
    $("ai-tbody").innerHTML = rows.length ? rows.map((p, i) => `<tr>
      <td class="mono muted">${i + 1}</td>
      <td><span class="clickable-sym" onclick="loadSymbol('${p.symbol}')">${p.symbol}</span></td>
      <td><span class="badge ${p.side === "SELL" ? "badge-red" : "badge-green"}">${p.signal}</span></td>
      <td class="mono">${fmtINR(p.ltp)}</td>
      <td class="mono ${p.pchange >= 0 ? "up" : "dn"}">${p.pchange >= 0 ? "+" : ""}${fmtNum(p.pchange)}%</td>
      <td class="mono gold"><b>${p.score}</b></td>
      <td class="mono" style="font-size:11px;">${p.entry} / <span class="up">${p.target_1}</span> / <span class="dn">${p.stop_loss}</span></td>
      <td class="mono">${p.rr_ratio}x</td>
      <td class="mono">${p.confidence}%</td>
      <td class="muted" style="font-size:11px;">${p.rationale}</td>
    </tr>`).join("") : '<tr><td colspan="10" class="muted">No picks match filter.</td></tr>';
  }

  // TAB 3: ADVISORY
  async function runAdvisory() {
    $("adv-content").innerHTML = '<div class="muted">Synthesizing Investment Committee tear sheet...</div>';
    const d = await safeFetch(`/api/advisory/${encodeURIComponent(state.symbol)}`, "adv", 30000, 20000);
    if (d.__aborted) return;
    if (d.__err || d.error || !d.scenarios) {
      $("adv-content").innerHTML = errBox(d.error || "Advisory unavailable.", "document.getElementById('btn-run-adv').click()");
      return;
    }
    state.advData = d;
    $("adv-meta").textContent = `${d.generated_at} • ${d.elapsed_ms} ms`;
    const sc = d.scenarios;
    $("adv-content").innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div><h2 style="font-size:16px;color:var(--gold-bright);">${d.company_name} (${d.symbol}:NSE)</h2><div class="muted">${d.industry} • Spot: <b class="mono">${fmtINR(d.spot)}</b></div></div>
        <span class="badge badge-blue" style="padding:6px 11px;">${d.stance} (${d.composite_score}/100)</span>
      </div>
      <p class="muted" style="margin-bottom:12px;">${d.about}</p>
      <div class="grid-3">
        <div class="stat-box green-top"><div class="stat-lbl">Bull Case (12M)</div><div class="stat-val mono up">${fmtINR(sc.bull.target)} (+${sc.bull.upside_pct}%)</div><div class="stat-sub">${sc.bull.driver}</div></div>
        <div class="stat-box accent-top"><div class="stat-lbl">Base Case (12M)</div><div class="stat-val mono gold">${fmtINR(sc.base.target)} (+${sc.base.upside_pct}%)</div><div class="stat-sub">${sc.base.driver}</div></div>
        <div class="stat-box"><div class="stat-lbl">Bear Case (12M)</div><div class="stat-val mono dn">${fmtINR(sc.bear.target)} (${sc.bear.upside_pct}%)</div><div class="stat-sub">${sc.bear.driver}</div></div>
      </div>
      <div class="grid-3">
        <div class="card"><div class="card-title" style="margin-bottom:6px;">Thesis</div><ul class="bullet-list">${(d.thesis || []).map((t) => `<li>${t}</li>`).join("")}</ul></div>
        <div class="card"><div class="card-title" style="margin-bottom:6px;">Catalysts</div><ul class="bullet-list">${(d.catalysts || []).map((t) => `<li>${t}</li>`).join("")}</ul></div>
        <div class="card"><div class="card-title" style="margin-bottom:6px;">Risks</div><ul class="bullet-list">${(d.risks || []).map((t) => `<li>${t}</li>`).join("")}</ul></div>
      </div>`;
  }

  // TAB 5: MONTE CARLO
  async function runMC() {
    $("mc-engine-badge").textContent = "Running...";
    const d = await safeFetch(`/api/montecarlo/${encodeURIComponent(state.symbol)}?n_sims=${$("mc-sims").value}&horizon=${$("mc-horizon").value}&tp_pct=${$("mc-tp").value}&sl_pct=${$("mc-sl").value}`, "mc", 30000, 10000);
    if (d.__aborted) return;
    if (d.__err || d.error || !d.summary) {
      $("mc-engine-badge").textContent = "Error";
      $("mc-kpis").innerHTML = `<div style="grid-column:1/-1;">${errBox(d.error, "document.getElementById('btn-run-mc').click()")}</div>`;
      return;
    }
    $("mc-engine-badge").textContent = `${d.engine} • ${d.sim_ms} ms`;
    const s = d.summary;
    $("mc-kpis").innerHTML = `
      <div class="stat-box green-top"><div class="stat-lbl">TP-First (${fmtINR(d.tp)})</div><div class="stat-val mono up">${s.tp_first_prob}%</div></div>
      <div class="stat-box"><div class="stat-lbl">SL-First (${fmtINR(d.sl)})</div><div class="stat-val mono dn">${s.sl_first_prob}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Median Intra-DD</div><div class="stat-val mono dn">${s.median_intra_dd_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">95% VaR / CVaR</div><div class="stat-val mono dn">${s.var_95_pct}% / ${s.cvar_95_pct}%</div></div>`;
    QSCharts.drawFan("mc-fan-chart", { labels: d.fan.days.map((x) => `D${x}`), p5: d.fan.p5, p25: d.fan.p25, p50: d.fan.p50, p75: d.fan.p75, p95: d.fan.p95, tp: d.tp, sl: d.sl });
    QSCharts.drawBars("mc-hist-chart", d.terminal_hist.bins.map((b, i) => ({ label: String(Math.round(b)), value: d.terminal_hist.counts[i], text: `₹${b}: ${d.terminal_hist.counts[i]} paths`, color: b >= d.spot ? "#d4af68" : "#d44c47" })));
  }

  // TAB 6: SCREENER
  async function runScreener() {
    $("blk-tbody").innerHTML = '<tr><td colspan="7" class="muted">Running fast NSE scan...</td></tr>';
    const d = await safeFetch(`/api/screener?sector=${encodeURIComponent($("blk-sector").value)}`, "blk", 55000, 15000);
    if (d.__aborted) return;
    if (d.__err || d.error) {
      $("blk-tbody").innerHTML = `<tr><td colspan="7">${errBox(d.error, "document.getElementById('btn-run-blk').click()")}</td></tr>`;
      return;
    }
    state.blkData = d;
    $("blk-meta").textContent = `${d.count} stocks • ${d.workers} • ${d.elapsed_ms} ms`;
    renderScreener();
  }

  function renderScreener() {
    if (!state.blkData) return;
    const minSc = Number($("blk-min-score").value || 0), reg = state.blkRegime;
    const rows = (state.blkData.results || []).filter((r) => r.setup_score >= minSc && (reg === "ALL" || r.regime === reg));
    $("blk-tbody").innerHTML = rows.length ? rows.map((r) => `<tr>
      <td><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
      <td class="mono">${fmtNum(r.ltp)}</td>
      <td class="mono ${r.pchange >= 0 ? "up" : "dn"}">${r.pchange >= 0 ? "+" : ""}${fmtNum(r.pchange)}%</td>
      <td class="mono">${r.rsi_14}</td>
      <td class="mono ${r.vwap_spread_pct >= 0 ? "up" : "dn"}">${r.vwap_spread_pct >= 0 ? "+" : ""}${r.vwap_spread_pct}%</td>
      <td class="mono">${r.risk_reward}x</td>
      <td class="mono gold"><b>${r.setup_score}</b></td>
    </tr>`).join("") : '<tr><td colspan="7" class="muted">No stocks match filter.</td></tr>';
    QSCharts.drawScatter("blk-bubble-chart", rows.slice(0, 30).map((r) => ({ label: r.symbol, x: r.risk_reward, y: r.setup_score, size: 7, color: r.regime === "BULLISH" ? "#d4af68" : "#d44c47" })), "Risk / Reward", "Setup Score");
  }

  // TAB 7: NLP
  async function runNLP() {
    $("nlp-tbody").innerHTML = '<tr><td colspan="5" class="muted">Fetching official NSE filings &amp; RSS...</td></tr>';
    const d = await safeFetch(`/api/nlp/${encodeURIComponent(state.symbol)}`, "nlp", 25000, 30000);
    if (d.__aborted) return;
    if (d.__err || d.error) { $("nlp-tbody").innerHTML = `<tr><td colspan="5">${errBox(d.error, "document.getElementById('btn-run-nlp').click()")}</td></tr>`; return; }
    state.nlpData = d;
    $("nlp-meta").textContent = `${d.count} items (${d.official_count} NSE official) • ${d.fetch_ms} ms`;
    $("nlp-kpis").innerHTML = `
      <div class="stat-box"><div class="stat-lbl">Weighted Sentiment</div><div class="stat-val mono ${d.aggregate_sentiment >= 0 ? "up" : "dn"}">${d.aggregate_sentiment >= 0 ? "+" : ""}${d.aggregate_sentiment}</div></div>
      <div class="stat-box"><div class="stat-lbl">NLP Regime</div><div class="stat-val">${d.regime}</div></div>
      <div class="stat-box"><div class="stat-lbl">1D Vol Shock</div><div class="stat-val mono ${d.vol_scaled_1d_shock_pct >= 0 ? "up" : "dn"}">${d.vol_scaled_1d_shock_pct >= 0 ? "+" : ""}${d.vol_scaled_1d_shock_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Official Filings</div><div class="stat-val mono">${d.official_count} (1.5x wt)</div></div>`;
    renderNLP();
  }

  function renderNLP() {
    if (!state.nlpData) return;
    const f = state.nlpFilter;
    const items = (state.nlpData.items || []).filter((it) => f === "ALL" || (f === "OFFICIAL" ? it.is_official : !it.is_official));
    $("nlp-tbody").innerHTML = items.length ? items.map((it) => `<tr>
      <td><span class="badge ${it.is_official ? "badge-blue" : "badge-amber"}">${it.source}</span></td>
      <td><a href="${it.url}" target="_blank" style="color:var(--text-1);text-decoration:none;font-weight:600;">${it.title}</a><div class="dim" style="font-size:10.5px;">Catalysts: ${(it.catalysts || []).join(", ")}</div></td>
      <td class="mono">${it.weight}x</td>
      <td><span class="badge ${it.sentiment_label === "BULLISH" ? "badge-green" : it.sentiment_label === "BEARISH" ? "badge-red" : "badge-blue"}">${it.sentiment_label} (${it.sentiment_score})</span></td>
      <td class="mono dim" style="font-size:10.5px;">${it.timestamp || "--"}</td>
    </tr>`).join("") : '<tr><td colspan="5" class="muted">No items match filter.</td></tr>';
  }

  // TAB 8: FUNDAMENTALS
  async function runFundamentals() {
    $("scr-statements").innerHTML = '<div class="muted">Loading Screener.in &amp; NSE fundamentals...</div>';
    const d = await safeFetch(`/api/fundamentals/${encodeURIComponent(state.symbol)}`, "scr", 28000, 60000);
    if (d.__aborted) return;
    if (d.__err || d.error) { $("scr-statements").innerHTML = errBox(d.error, "document.getElementById('btn-run-scr').click()"); return; }
    $("scr-company-title").textContent = `${d.company_name} (${d.symbol}:NSE)`;
    $("scr-overall").textContent = `Health: ${d.overall_health_score}/100`;
    $("scr-quality-badge").textContent = `Quality: ${d.data_quality}`;
    $("scr-meta").textContent = `${d.cache_hit ? "Cached" : "Fresh"} • ${d.fetch_ms} ms`;
    $("scr-about").textContent = d.about || "";
    $("scr-pros").innerHTML = (d.pros || []).map((p) => `<li>${p}</li>`).join("") || '<li class="dim">None listed.</li>';
    $("scr-cons").innerHTML = (d.cons || []).map((c) => `<li>${c}</li>`).join("") || '<li class="dim">None listed.</li>';
    QSCharts.drawBars("scr-pillar-chart", Object.entries(d.pillars || {}).map(([k, v]) => ({ label: k, value: v, text: `${v}/100`, color: "#d4af68" })));
    QSCharts.drawDonut("scr-pie-chart", (d.charts?.shareholding_pie || []).map((x) => ({ label: x.label, value: x.value })));
    const qtr = d.charts?.quarterly || { labels: [], series: {} };
    if (qtr.labels?.length && qtr.series?.Sales) {
      QSCharts.drawBars("scr-qtr-chart", qtr.labels.map((l, i) => ({ label: l, value: qtr.series.Sales[i] || 0, text: `Sales: ₹${fmtNum(qtr.series.Sales[i], 0)} Cr | Profit: ₹${fmtNum((qtr.series["Net Profit"] || [])[i], 0)} Cr`, color: "#38b876" })));
    } else QSCharts.drawEmpty("scr-qtr-chart", "Quarterly series unavailable.");
    $("scr-matrix-tbody").innerHTML = (d.matrix_28 || []).map((m) => `<tr><td>${m.metric}</td><td class="mono" style="text-align:right;">${m.value != null ? fmtNum(m.value) : "--"}</td></tr>`).join("");
    const tbls = d.tables || {};
    $("scr-statements").innerHTML = Object.keys(tbls).length ? Object.entries(tbls).map(([nm, t]) => `<h3 style="font-size:12px;color:var(--gold);margin:10px 0 6px;text-transform:uppercase;">${nm}</h3><div class="tbl-wrap" style="max-height:220px;"><table class="data-tbl"><thead><tr>${t.headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${t.rows.map((r) => `<tr>${r.map((c, i) => `<td class="${i > 0 ? "mono" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`).join("") : '<div class="muted">Audited tables unavailable for this symbol.</div>';
  }

  // TAB 9: RISK ENGINE
  async function runRisk() {
    $("rsk-engine-badge").textContent = "Computing...";
    const d = await safeFetch(`/api/risk/${encodeURIComponent(state.symbol)}`, "rsk", 30000, 30000);
    if (d.__aborted) return;
    if (d.__err || d.error || !d.metrics) {
      $("rsk-engine-badge").textContent = "Error";
      $("rsk-kpis").innerHTML = `<div style="grid-column:1/-1;">${errBox(d.error, "document.getElementById('btn-run-rsk').click()")}</div>`;
      return;
    }
    $("rsk-engine-badge").textContent = d.engine;
    $("rsk-meta").textContent = `${d.elapsed_ms} ms`;
    const m = d.metrics;
    $("rsk-kpis").innerHTML = `
      <div class="stat-box"><div class="stat-lbl">95% / 99% VaR</div><div class="stat-val mono dn">${m.var_95_pct}% / ${m.var_99_pct}%</div><div class="stat-sub">CVaR 95%: ${m.cvar_95_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">CF-VaR / Max DD</div><div class="stat-val mono dn">${m.cf_var_95_pct}% / ${m.max_drawdown_pct}%</div><div class="stat-sub">Ulcer Index: ${m.ulcer_index}</div></div>
      <div class="stat-box green-top"><div class="stat-lbl">Sharpe / Sortino / Calmar</div><div class="stat-val mono">${m.sharpe} / ${m.sortino} / ${m.calmar}</div><div class="stat-sub">Up/Dn Cap: ${m.upside_capture_pct}% / ${m.downside_capture_pct}%</div></div>
      <div class="stat-box accent-top"><div class="stat-lbl">Beta / Alpha / R²</div><div class="stat-val mono">${m.beta_nifty50}x / <span class="${m.alpha_ann_pct >= 0 ? "up" : "dn"}">${m.alpha_ann_pct >= 0 ? "+" : ""}${m.alpha_ann_pct}%</span></div><div class="stat-sub">R² vs NIFTY: ${m.r_squared}</div></div>`;
    QSCharts.drawLines("rsk-dd-chart", d.drawdown_curve.dates, [{ name: "Drawdown %", values: d.drawdown_curve.values, color: "#d44c47", fill: "rgba(212,76,71,0.22)" }], { zeroFill: true, decimals: 1 });
    $("rsk-stress-tbody").innerHTML = (d.stress_tests || []).map((s) => `<tr><td>${s.scenario}</td><td class="mono dn" style="text-align:right;font-weight:700;">${s.shock_pct}%</td></tr>`).join("");
  }

  // TAB 10: PORTFOLIO
  async function runPortfolio() {
    $("por-strat-cards").innerHTML = '<div class="muted" style="grid-column:1/-1;">Running C++17 Markowitz + Hierarchical Risk Parity...</div>';
    const d = await safeFetch(`/api/portfolio?tickers=${encodeURIComponent($("por-tickers").value)}&capital=${$("por-cap").value}&max_weight=${$("por-cap-w").value}`, "por", 45000, 30000);
    if (d.__aborted) return;
    if (d.__err || d.error || !d.strategies) {
      $("por-strat-cards").innerHTML = `<div style="grid-column:1/-1;">${errBox(d.error, "document.getElementById('btn-run-por').click()")}</div>`;
      return;
    }
    $("por-meta").textContent = `${d.engine} • ${d.elapsed_ms} ms`;
    $("por-strat-cards").innerHTML = Object.entries(d.strategies).map(([nm, st]) => `<div class="stat-box ${nm === "Max Sharpe" ? "green-top" : ""}">
      <div class="stat-lbl">${nm}</div><div class="stat-val mono up">${st.expected_return_pct}%</div>
      <div class="stat-sub mono">Vol: ${st.annual_vol_pct}% • Sharpe: <b class="gold">${st.sharpe}</b></div>
    </div>`).join("");
    const cols = { "Max Sharpe": "#ebc984", "HRP (Cluster)": "#38b876", "Min Variance": "#6ea8fe", "Equal Weight": "#8c7a5b" };
    QSCharts.drawLines("por-bt-chart", d.backtest.dates, Object.entries(d.backtest.curves).map(([nm, vals]) => ({ name: nm, values: vals, color: cols[nm] || "#d4af68", width: nm === "Max Sharpe" ? 2.2 : 1.5 })), { decimals: 0 });
    QSCharts.drawHeatmap("por-corr-chart", d.correlation.symbols, d.correlation.matrix);
    $("por-cash-summary").textContent = `Deployed: ${fmtINR(d.summary_cash.deployed_inr)} | Tx: ${fmtINR(d.summary_cash.est_tx_cost_inr)} | Cash: ${fmtINR(d.summary_cash.residual_cash_inr)}`;
    $("por-tickets-tbody").innerHTML = (d.order_tickets || []).map((t) => `<tr>
      <td><span class="clickable-sym" onclick="loadSymbol('${t.symbol}')">${t.symbol}</span></td>
      <td class="mono gold"><b>${t.weight_pct}%</b></td><td class="mono up">${t.hrp_pct}%</td>
      <td class="mono">${fmtINR(t.ltp)}</td><td class="mono">${t.shares}</td>
      <td class="mono">${fmtINR(t.allocation_inr)}</td><td class="mono muted">${fmtINR(t.est_tx_cost_inr)}</td>
    </tr>`).join("");
  }

  // TAB 11: ALL 218 F&O DESK
  async function runFnODesk(refreshLots = false) {
    $("fno-tbody").innerHTML = '<tr><td colspan="14" class="muted">Scanning all 218 NSE F&amp;O stocks via C++17 OpenMP...</td></tr>';
    const d = await safeFetch(`/api/fno/scan?mode=${encodeURIComponent(state.fnoMode)}&refresh_lots=${refreshLots}`, "fno", 55000, 15000);
    if (d.__aborted) return;
    if (d.__err || d.error) { $("fno-tbody").innerHTML = `<tr><td colspan="14">${errBox(d.error, "document.getElementById('btn-run-fno').click()")}</td></tr>`; return; }
    state.fnoData = d;
    $("fno-meta").textContent = `${d.source} • ${d.cpp_engine} • Total ${d.elapsed_ms} ms`;
    const s = d.summary || {};
    $("fno-kpis").innerHTML = `
      <div class="stat-box accent-top"><div class="stat-lbl">F&amp;O Breadth &amp; Regime</div><div class="stat-val" style="font-size:13.5px;">${s.market_regime}</div><div class="stat-sub mono"><span class="up">▲ ${s.advances}</span> / <span class="dn">▼ ${s.declines}</span> (${s.breadth_pct}% Adv)</div></div>
      <div class="stat-box green-top"><div class="stat-lbl">#1 F&amp;O Conviction</div><div class="stat-val mono"><span class="clickable-sym" onclick="loadSymbol('${s.top_symbol}')">${s.top_symbol}</span> <span class="up">${s.top_score}</span></div><div class="stat-sub">Click symbol for Live Chart</div></div>
      <div class="stat-box"><div class="stat-lbl">C++17 Compute</div><div class="stat-val mono gold">${d.cpp_compute_ms} ms</div><div class="stat-sub">${d.cpp_enabled ? "Native C++17 OpenMP" : "NumPy Fallback"}</div></div>
      <div class="stat-box"><div class="stat-lbl">Universe Coverage</div><div class="stat-val mono">${d.total_fno} F&amp;O</div><div class="stat-sub"><span class="up">${d.live_count} Live</span> • ${d.standby_count} Standby</div></div>`;
    renderFnOTable();
  }

  function renderFnOTable() {
    if (!state.fnoData?.stocks) return;
    const flt = state.fnoFilter, q = ($("fno-filter-txt").value || "").trim().toUpperCase();
    let rows = state.fnoData.stocks;
    if (flt === "LIVE") rows = rows.filter((r) => r.status === "LIVE");
    else if (flt === "BUY") rows = rows.filter((r) => r.side === "BUY");
    else if (flt === "SELL") rows = rows.filter((r) => r.side === "SELL");
    else if (flt === "HIGH") rows = rows.filter((r) => r.score >= 75);
    if (q) rows = rows.filter((r) => r.symbol.includes(q));
    $("fno-tbody").innerHTML = rows.length ? rows.map((r, i) => {
      const lv = r.status === "LIVE";
      return `<tr>
        <td class="mono muted">${i + 1}</td>
        <td><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
        <td class="mono muted">${r.lot_size}</td>
        <td><span class="badge ${r.side === "BUY" ? "badge-green" : r.side === "SELL" ? "badge-red" : "badge-blue"}">${r.signal}</span></td>
        <td class="mono">${lv ? fmtINR(r.ltp) : "--"}</td>
        <td class="mono ${r.pchange >= 0 ? "up" : "dn"}">${lv ? `${r.pchange >= 0 ? "+" : ""}${fmtNum(r.pchange)}%` : "--"}</td>
        <td class="mono gold"><b>${lv ? r.score : "--"}</b></td>
        <td class="mono" style="font-size:11px;">${lv ? `${r.entry} / <span class="up">${r.target_1}</span> / <span class="dn">${r.stop_loss}</span>` : "--"}</td>
        <td class="mono">${lv ? r.rr_ratio + "x" : "--"}</td>
        <td class="mono">${lv ? (r.stat_arb_z >= 0 ? "+" : "") + r.stat_arb_z : "--"}</td>
        <td class="mono">${lv ? r.est_vol_pct + "%" : "--"}</td>
        <td class="mono muted">${lv ? r.impact_bps + " bps" : "--"}</td>
        <td class="mono">${lv ? "₹" + r.value_cr + " Cr" : "--"}</td>
        <td><span class="badge ${lv ? "badge-green" : "badge-amber"}">${r.status}</span></td>
      </tr>`;
    }).join("") : '<tr><td colspan="14" class="muted">No F&amp;O stocks match filter.</td></tr>';
  }

  async function runFnOPairs() {
    $("fno-pairs-card").style.display = "block";
    $("fno-pairs-tbody").innerHTML = '<tr><td colspan="8" class="muted">Running C++17 1D Kalman Filter &amp; Engle-Granger ADF...</td></tr>';
    const d = await safeFetch("/api/quant/pairs?max_pairs=12", "pairs", 45000, 30000);
    if (d.__aborted) return;
    if (d.__err || !d.pairs?.length) { $("fno-pairs-tbody").innerHTML = `<tr><td colspan="8">${errBox(d.error || "Pairs unavailable.", "document.getElementById('btn-fno-pairs').click()")}</td></tr>`; return; }
    $("fno-pairs-meta").textContent = `${d.count} Pairs • ${d.elapsed_ms} ms`;
    $("fno-pairs-tbody").innerHTML = d.pairs.map((p) => `<tr>
      <td class="mono"><b>${p.pair}</b></td><td class="muted">${p.sector}</td><td class="mono">${p.signal}</td>
      <td class="mono ${Math.abs(p.z_score) >= 1.8 ? "gold" : "muted"}">${p.z_score >= 0 ? "+" : ""}${p.z_score}</td>
      <td class="mono">${p.beta}</td><td class="mono">${p.adf_t}</td>
      <td><span class="badge ${p.cointegrated ? "badge-green" : "badge-amber"}">${p.cointegrated ? "YES (95%)" : "NO"}</span></td>
      <td class="mono muted" style="font-size:10px;">${p.engine}</td>
    </tr>`).join("");
  }

  // OMS MODAL & PAPER ORDER
  window.paperTicket = async function (sym, mode, side, qty, price, sl, tgt) {
    const r = await fetch(`/api/oms/paper-order?symbol=${encodeURIComponent(sym)}&mode=${mode}&side=${side}&qty=${qty}&price=${price}&stop_loss=${sl}&target_price=${tgt}`, { method: "POST" }).then((x) => x.json());
    if (r.accepted) toast(`Paper ${side} ${qty} ${sym} -> ${r.order.state}`, "ok");
    else toast(`Rejected: ${(r.reasons || ["Risk limit"]).join(", ")}`);
  };

  async function openOMSModal() {
    const d = await safeFetch("/api/oms/state", null, 8000, 0);
    const body = `<div class="grid-3" style="margin-bottom:10px;">
      <div class="stat-box"><div class="stat-lbl">Mode</div><div class="stat-val mono">${d.execution_mode || "PAPER"}</div></div>
      <div class="stat-box"><div class="stat-lbl">Open Positions</div><div class="stat-val mono">${d.open_positions_count ?? 0}</div></div>
      <div class="stat-box"><div class="stat-lbl">Deployed Notional</div><div class="stat-val mono">${fmtINR(d.deployed_notional_inr)}</div></div>
    </div>
    <div class="tbl-wrap" style="max-height:260px;"><table class="data-tbl"><thead><tr><th>Order ID</th><th>Symbol</th><th>Mode</th><th>Side</th><th>Qty</th><th>Fill</th><th>State</th></tr></thead>
    <tbody>${(d.orders || []).map((o) => `<tr><td class="mono" style="font-size:10px;">${o.client_order_id}</td><td class="mono"><b>${o.symbol}</b></td><td>${o.mode}</td><td>${o.side}</td><td class="mono">${o.qty}</td><td class="mono">${fmtINR(o.fill_price || o.entry_price)}</td><td><span class="badge ${o.state === "REJECTED" ? "badge-red" : "badge-green"}">${o.state}</span></td></tr>`).join("") || '<tr><td colspan="7" class="muted">No paper orders recorded yet.</td></tr>'}</tbody></table></div>`;
    $("modal-title").textContent = "SQLite Execution State Machine & Paper Blotter";
    $("modal-body").innerHTML = body;
    $("util-modal").classList.add("open");
  }

  // NAVIGATION
  function closeDrawer() { $("workspace-shell").classList.remove("mobile-nav-open"); $("mobile-nav-backdrop").classList.remove("open"); }

  window.switchTab = function (tabId) {
    state.activeTab = tabId;
    closeDrawer();
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const act = b.dataset.tab === tabId;
      b.classList.toggle("active", act);
      if (act && b.scrollIntoView) try { b.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" }); } catch (_) {}
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabId}`));
    document.querySelectorAll(".side-item").forEach((s) => s.classList.toggle("active", s.dataset.side === tabId));

    if (tabId === "term") state.termData ? QSCharts.resizeAllVisible() : loadTerminal(false);
    else if (tabId === "ai") runAI();
    else if (tabId === "adv") runAdvisory();
    else if (tabId === "xai") state.termData ? renderXAI(state.termData.ml_xai) : loadTerminal(false);
    else if (tabId === "mc") runMC();
    else if (tabId === "blk") runScreener();
    else if (tabId === "nlp") runNLP();
    else if (tabId === "scr") runFundamentals();
    else if (tabId === "rsk") runRisk();
    else if (tabId === "por") runPortfolio();
    else if (tabId === "fno") runFnODesk(false);
    setTimeout(() => QSCharts.resizeAllVisible(), 60);
  };

  window.loadSymbol = function (sym) {
    const clean = String(sym || "").trim().toUpperCase();
    if (!clean) return;
    state.symbol = clean;
    state.termData = null;
    $("global-search").value = clean;
    $("search-dropdown").classList.remove("open");
    switchTab("term");
    loadTerminal(false);
    connectWS(clean);
  };

  // EVENT BINDINGS
  document.querySelectorAll(".tab-btn").forEach((b) => { b.onclick = () => switchTab(b.dataset.tab); });
  document.querySelectorAll(".side-item").forEach((b) => {
    b.onclick = () => {
      const k = b.dataset.side;
      closeDrawer();
      if (k === "oms") return openOMSModal();
      if (k === "watchlist") {
        $("modal-title").textContent = "NSE Watchlist";
        $("modal-body").innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:8px;">${state.watchlist.map((s) => `<button class="btn-ghost" onclick="loadSymbol('${s}');document.getElementById('util-modal').classList.remove('open');">${s}</button>`).join("")}</div>`;
        $("util-modal").classList.add("open");
        return;
      }
      switchTab(k);
    };
  });
  $("btn-toggle-sidebar").onclick = () => {
    if (window.innerWidth <= 820) {
      const open = !$("workspace-shell").classList.contains("mobile-nav-open");
      $("workspace-shell").classList.toggle("mobile-nav-open", open);
      $("mobile-nav-backdrop").classList.toggle("open", open);
    } else {
      $("workspace-shell").classList.toggle("sidebar-collapsed");
      setTimeout(() => QSCharts.resizeAllVisible(), 120);
    }
  };
  $("mobile-nav-backdrop").onclick = closeDrawer;
  $("modal-close").onclick = () => $("util-modal").classList.remove("open");
  $("btn-kill-switch").onclick = async () => {
    const nxt = !state.killSwitch;
    const r = await fetch(`/api/oms/kill-switch?active=${nxt}&reason=Terminal_Operator`, { method: "POST" }).then((x) => x.json());
    state.killSwitch = Boolean(r.kill_switch_global);
    updateKillBtn();
    toast(state.killSwitch ? "GLOBAL KILL SWITCH ACTIVATED" : "Kill Switch Reset", state.killSwitch ? "" : "ok");
  };
  $("btn-refresh").onclick = () => { _cache.clear(); loadMacro(); loadTerminal(true); toast("Refreshing live NSE feeds...", "ok"); };
  $("btn-add-wl").onclick = () => {
    if (!state.watchlist.includes(state.symbol)) {
      state.watchlist.push(state.symbol);
      localStorage.setItem("qs_watchlist", JSON.stringify(state.watchlist));
      $("wl-count").textContent = state.watchlist.length;
      toast(`Added ${state.symbol} to Watchlist`, "ok");
    }
  };
  $("btn-paper-buy").onclick = () => {
    const q = state.termData?.quote, ml = state.termData?.ml_xai;
    if (!q?.ltp) return toast("Wait for live price to load.");
    paperTicket(state.symbol, "INTRADAY", "BUY", 10, q.ltp, ml?.stop_loss || q.ltp * 0.985, ml?.take_profit || q.ltp * 1.03);
  };

  // Search autocomplete
  const renderDD = (val) => {
    const q = String(val || "").trim().toUpperCase();
    const m = state.tickers.filter((t) => !q || t.symbol.includes(q) || t.name.toUpperCase().includes(q)).slice(0, 12);
    const dd = $("search-dropdown");
    if (!m.length) { dd.classList.remove("open"); return; }
    dd.innerHTML = m.map((t) => `<div class="search-item" onmousedown="loadSymbol('${t.symbol}')"><span class="mono gold"><b>${t.symbol}</b></span><span class="muted" style="font-size:11px;">${t.name}</span></div>`).join("");
    dd.classList.add("open");
  };
  $("global-search").addEventListener("input", (e) => renderDD(e.target.value));
  $("global-search").addEventListener("focus", (e) => renderDD(e.target.value));
  $("global-search").addEventListener("blur", () => setTimeout(() => $("search-dropdown").classList.remove("open"), 150));
  $("global-search").addEventListener("keydown", (e) => { if (e.key === "Enter") loadSymbol($("global-search").value); });
  $("search-go").onclick = () => loadSymbol($("global-search").value);

  document.querySelectorAll("#tf-group .tf-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#tf-group .tf-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active"); state.period = b.dataset.period; loadTerminal(false);
    };
  });
  $("btn-gainers").onclick = () => { state.moversMode = "gainers"; $("btn-gainers").classList.add("active"); $("btn-losers").classList.remove("active"); renderMovers(); };
  $("btn-losers").onclick = () => { state.moversMode = "losers"; $("btn-losers").classList.add("active"); $("btn-gainers").classList.remove("active"); renderMovers(); };

  document.querySelectorAll("#ai-mode-seg .seg-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#ai-mode-seg .seg-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.aiMode = b.dataset.mode; runAI(); }; });
  document.querySelectorAll("#ai-filter-pills .pill-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#ai-filter-pills .pill-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.aiFilter = b.dataset.filter; renderAITable(); }; });
  $("ai-filter-txt").oninput = renderAITable;
  $("ai-universe").onchange = runAI;
  $("ai-topn").onchange = runAI;
  $("btn-run-ai").onclick = runAI;
  $("btn-ai-csv").onclick = () => {
    if (!state.aiData?.picks) return;
    const hdr = "Rank,Symbol,Signal,LTP,pChange,Score,Entry,T1,SL,RR\n";
    downloadBlob(hdr + state.aiData.picks.map((p, i) => `${i + 1},${p.symbol},${p.signal},${p.ltp},${p.pchange},${p.score},${p.entry},${p.target_1},${p.stop_loss},${p.rr_ratio}`).join("\n"), `QuantShelby_AI_${state.aiMode}.csv`, "text/csv");
  };

  document.querySelectorAll("#fno-mode-seg .seg-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#fno-mode-seg .seg-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.fnoMode = b.dataset.mode; runFnODesk(false); }; });
  document.querySelectorAll("#fno-filter-pills .pill-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#fno-filter-pills .pill-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.fnoFilter = b.dataset.filter; renderFnOTable(); }; });
  $("fno-filter-txt").oninput = renderFnOTable;
  $("btn-run-fno").onclick = () => runFnODesk(false);
  $("btn-fno-lots").onclick = () => runFnODesk(true);
  $("btn-fno-pairs").onclick = runFnOPairs;
  $("btn-fno-csv").onclick = () => {
    if (!state.fnoData?.stocks) return;
    const hdr = "Rank,Symbol,Lot,Status,Signal,LTP,pChange,Score,Entry,T1,SL,RR,StatArbZ,VolPct,ImpactBps,TurnoverCr\n";
    downloadBlob(hdr + state.fnoData.stocks.map((r, i) => `${i + 1},${r.symbol},${r.lot_size},${r.status},${r.signal},${r.ltp ?? ""},${r.pchange},${r.score},${r.entry ?? ""},${r.target_1 ?? ""},${r.stop_loss ?? ""},${r.rr_ratio},${r.stat_arb_z},${r.est_vol_pct},${r.impact_bps},${r.value_cr}`).join("\n"), `QuantShelby_FnO218_${state.fnoMode}.csv`, "text/csv");
  };

  $("btn-run-adv").onclick = runAdvisory;
  $("btn-dl-md").onclick = () => state.advData?.exports?.markdown && downloadBlob(state.advData.exports.markdown, `QuantShelby_IC_${state.symbol}.md`, "text/markdown");
  $("btn-run-mc").onclick = runMC;
  $("btn-run-blk").onclick = runScreener;
  $("blk-sector").onchange = runScreener;
  $("blk-min-score").oninput = renderScreener;
  document.querySelectorAll("#blk-regime-pills .pill-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#blk-regime-pills .pill-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.blkRegime = b.dataset.regime; renderScreener(); }; });
  $("btn-blk-csv").onclick = () => state.blkData?.results && downloadBlob("Symbol,LTP,pChange,RSI,Regime,RR,Score\n" + state.blkData.results.map((r) => `${r.symbol},${r.ltp},${r.pchange},${r.rsi_14},${r.regime},${r.risk_reward},${r.setup_score}`).join("\n"), `QuantShelby_Screener.csv`, "text/csv");
  $("btn-run-nlp").onclick = runNLP;
  document.querySelectorAll("#nlp-source-pills .pill-btn").forEach((b) => { b.onclick = () => { document.querySelectorAll("#nlp-source-pills .pill-btn").forEach((x) => x.classList.remove("active")); b.classList.add("active"); state.nlpFilter = b.dataset.src; renderNLP(); }; });
  $("btn-run-scr").onclick = runFundamentals;
  $("btn-run-rsk").onclick = runRisk;
  $("btn-run-por").onclick = runPortfolio;

  // BOOTSTRAP
  startClock();
  loadHealth();
  loadMacro();
  loadTerminal(false);
  connectWS(state.symbol);
  setInterval(() => { if (!document.hidden) loadMacro(); }, 25000);
})();
