/* QuantShelby v5.0 — Heritage Brass & Smoked Charcoal Frontend Controller (Zero-Streamlit) */
(() => {
  const state = {
    symbol: "RELIANCE",
    period: "1y",
    activeTab: "term",
    ws: null,
    lastLtp: null,
    termData: null,
    macroData: null,
    aiData: null,
    aiMode: "intraday",
    aiFilter: "ALL",
    fnoMode: "intraday",
    fnoFilter: "ALL",
    fnoData: null,
    advData: null,
    blkData: null,
    blkRegime: "ALL",
    nlpData: null,
    nlpFilter: "ALL",
    moversMode: "gainers",
    tickerDirectory: [],
    searchMatches: [],
    searchIndex: -1,
    watchlist: JSON.parse(localStorage.getItem("qs_watchlist") || '["RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY"]'),
    alerts: JSON.parse(localStorage.getItem("qs_alerts") || "[]"),
    settings: JSON.parse(localStorage.getItem("qs_settings") || '{"staleSec":30}'),
  };

  const $ = (id) => document.getElementById(id);
  const fmtINR = (v) => (v == null || isNaN(v)) ? "--" : "₹" + Number(v).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmtNum = (v, d = 2) => (v == null || isNaN(v)) ? "--" : Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });

  /* Warm Smoked Charcoal & Antique Brass Plotly Theme */
  const plotlyDark = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#111216",
    font: { family: "Inter, sans-serif", color: "#b8afa0", size: 11 },
    margin: { l: 48, r: 16, t: 16, b: 30 },
    xaxis: { gridcolor: "#23201b", zerolinecolor: "#383226" },
    yaxis: { gridcolor: "#23201b", zerolinecolor: "#383226" },
  };
  const plotlyCfg = { responsive: true, displayModeBar: false };

  const _tabControllers = {};
  const _clientCache = new Map();
  async function safeFetchJSON(url, tabKey = null, timeoutMs = 24000, cacheTtlMs = 15000) {
    const isForced = url.includes("force=true") || url.includes("refresh_lots=true");
    if (!isForced && cacheTtlMs > 0) {
      const hit = _clientCache.get(url);
      if (hit && (Date.now() - hit.ts) < cacheTtlMs) {
        return hit.data;
      }
    }
    if (tabKey && _tabControllers[tabKey]) {
      try { _tabControllers[tabKey].abort(); } catch (_) {}
    }
    const ctrl = new AbortController();
    if (tabKey) _tabControllers[tabKey] = ctrl;
    const timer = setTimeout(() => { try { ctrl.abort(); } catch (_) {} }, timeoutMs);
    try {
      const res = await fetch(url, { signal: ctrl.signal });
      const text = await res.text();
      let data = {};
      try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { error: `Invalid server response (HTTP ${res.status})` }; }
      if (!res.ok) {
        return { __httpError: true, status: res.status, error: data.error || data.detail || `HTTP ${res.status} error`, data };
      }
      if (cacheTtlMs > 0 && !data.error) {
        _clientCache.set(url, { ts: Date.now(), data });
        if (_clientCache.size > 40) {
          const firstKey = _clientCache.keys().next().value;
          _clientCache.delete(firstKey);
        }
      }
      return data;
    } catch (err) {
      if (err && err.name === "AbortError") {
        return { __aborted: true };
      }
      return { __httpError: true, error: err ? err.message : "Network error" };
    } finally {
      clearTimeout(timer);
    }
  }

  function resizeVisibleCharts() {
    if (typeof Plotly === "undefined") return;
    requestAnimationFrame(() => {
      document.querySelectorAll(".tab-panel.active .js-plotly-plot").forEach((el) => {
        try { Plotly.Plots.resize(el); } catch (_) {}
      });
    });
  }

  function errBoxHtml(msg, retryFnName) {
    return `<div class="muted" style="padding:18px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;border:1px dashed var(--border-strong);border-radius:6px;">
      <span class="dn">${msg || "Live NSE feed temporarily unavailable."}</span>
      <button class="btn-primary" onclick="${retryFnName}">Retry</button>
    </div>`;
  }

  function showToast(msg, type = "") {
    const c = $("toast-container");
    if (!c) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => { el.remove(); }, 3400);
  }

  function scoreBarHtml(score) {
    const s = Math.max(0, Math.min(100, Number(score || 0)));
    const cls = s >= 75 ? "high" : s < 45 ? "low" : "";
    return `<div class="score-cell"><div class="score-track"><div class="score-fill ${cls}" style="width:${s}%"></div></div><span class="mono gold" style="font-weight:700;">${s.toFixed(1)}</span></div>`;
  }

  function miniSparkSvg(up, seed = 1) {
    const stroke = up ? "#d4af68" : "#d44c47";
    const pts = up
      ? `2,15 11,${12 + (seed % 3)} 20,13 30,${8 + (seed % 3)} 40,6 50,2`
      : `2,3 11,${6 - (seed % 2)} 20,7 30,${11 + (seed % 2)} 40,13 50,16`;
    return `<svg class="spark-svg" viewBox="0 0 52 18"><polyline fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" points="${pts}"/></svg>`;
  }

  // ================= CLOCK & HEALTH =================
  function startClock() {
    const tick = () => {
      const now = new Date();
      const dt = now.toLocaleDateString("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short" });
      const tm = now.toLocaleTimeString("en-IN", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
      $("ist-clock").textContent = `${dt} • ${tm} IST`;
    };
    tick();
    setInterval(tick, 1000);
  }

  async function loadHealthAndTickers() {
    try {
      const h = await fetch("/api/health").then((r) => r.json());
      $("foot-engine").textContent = `Engine: ${h.cpp_engine}`;
      if (h.market_status) {
        $("market-status-badge").textContent = h.market_status.is_open ? "NSE OPEN" : "NSE CLOSED";
      }
    } catch (_) {}
    try {
      const t = await fetch("/api/tickers").then((r) => r.json());
      state.tickerDirectory = (t.tickers || []).map((item) =>
        typeof item === "string" ? { symbol: item, name: item } : item
      );
    } catch (_) {}
    updateSidebarBadges();
  }

  function updateSidebarBadges() {
    $("wl-count").textContent = state.watchlist.length;
    $("alert-count").textContent = state.alerts.length;
  }

  // ================= HONEST LATENCY TELEMETRY =================
  function updateLatencyHUD(fetchMs, procMs, uiMs, isStale, sourceTs, cacheHit) {
    const total = Number(fetchMs || 0) + Number(procMs || 0) + Number(uiMs || 0);
    const pill = $("live-pill");
    const dot = $("live-dot");
    pill.classList.toggle("stale", Boolean(isStale));
    dot.className = isStale ? "dot amber" : "dot";
    $("live-pill-txt").textContent = `(SHELBY • ${total.toFixed(0)}ms)`;
    $("foot-latency").textContent = `Latency: Fetch ${Number(fetchMs || 0).toFixed(1)}ms | Proc ${Number(procMs || 0).toFixed(1)}ms | UI ${Number(uiMs || 0).toFixed(1)}ms | Total ${total.toFixed(1)}ms`;
    $("foot-updated").textContent = `Exchange Tick: ${sourceTs || "--"}`;
    $("foot-cache").textContent = cacheHit ? "Cache: Warm" : "Cache: Live Fresh";
  }

  // ================= WEBSOCKET LIVE TICKER =================
  function connectWebSocket(sym) {
    if (state.ws) {
      try { state.ws.close(); } catch (_) {}
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live/${encodeURIComponent(sym)}`);
    state.ws = ws;
    ws.onopen = () => {
      $("conn-badge").textContent = "CONNECTED";
      $("conn-badge").style.color = "var(--green)";
    };
    ws.onmessage = (ev) => {
      const tUi0 = performance.now();
      const msg = JSON.parse(ev.data);
      if (msg.type === "tick" && msg.data) {
        const q = msg.data;
        applyLiveQuote(q, true);
        checkPriceAlerts(q.symbol, q.ltp);
        const uiMs = performance.now() - tUi0;
        updateLatencyHUD(q.fetch_ms, q.proc_ms, uiMs, q.is_stale, q.source_ts || q.fetch_ts, q.cache_hit);
      } else if (msg.type === "status" && !msg.connected) {
        $("conn-badge").textContent = "STANDBY";
        $("conn-badge").style.color = "var(--amber)";
      }
    };
    ws.onerror = () => {
      $("conn-badge").textContent = "RECONNECTING";
      $("conn-badge").style.color = "var(--red)";
    };
  }

  function applyLiveQuote(q, allowFlash = false) {
    if (!q) return;
    const ltpEl = $("sym-ltp");
    const newLtp = Number(q.ltp || 0);
    if (allowFlash && state.lastLtp != null && newLtp > 0 && newLtp !== state.lastLtp) {
      ltpEl.classList.remove("flash-up", "flash-dn");
      void ltpEl.offsetWidth;
      ltpEl.classList.add(newLtp > state.lastLtp ? "flash-up" : "flash-dn");
    }
    if (newLtp > 0) state.lastLtp = newLtp;

    ltpEl.textContent = fmtINR(q.ltp);
    const up = (q.change || 0) >= 0;
    $("sym-chg").className = "mono " + (up ? "up" : "dn");
    $("sym-chg").textContent = `${up ? "+" : ""}${fmtNum(q.change)} (${up ? "+" : ""}${fmtNum(q.pchange)}%)`;
    if (q.company_name && q.company_name !== q.symbol) $("sym-company").textContent = q.company_name;
    $("sym-src").textContent = `${q.source || "NSE"} • EXCH ${q.source_ts || ""}`;
    $("sym-stale-badge").style.display = q.is_stale ? "inline-block" : "none";
    $("k-open").textContent = fmtINR(q.open);
    $("k-high").textContent = fmtINR(q.high);
    $("k-low").textContent = fmtINR(q.low);
    $("k-vwap").textContent = fmtINR(q.vwap);
    $("k-52w").textContent = (q.week52_high && q.week52_low) ? `${fmtNum(q.week52_high, 0)} / ${fmtNum(q.week52_low, 0)}` : "N/A";
    $("k-circ").textContent = (q.upper_circuit && q.lower_circuit) ? `${fmtNum(q.lower_circuit, 0)}–${fmtNum(q.upper_circuit, 0)}` : "N/A";
    if (q.delivery_pct != null) $("k-deliv").textContent = `${fmtNum(q.delivery_pct, 1)}%`;
    const bf = (q.depth && q.depth.buy_flow_pct != null) ? q.depth.buy_flow_pct : q.buy_flow_pct;
    if (bf != null) $("k-flow").textContent = `${bf}% Buy`;
  }

  // ================= MACRO STRIP & MOVERS =================
  async function loadMacro() {
    try {
      const m = await fetch("/api/macro").then((r) => r.json());
      state.macroData = m;
      const cards = document.querySelectorAll("#macro-grid .macro-card");
      (m.indices || []).slice(0, 4).forEach((idx, i) => {
        if (!cards[i]) return;
        const hasVal = Boolean(idx.ltp && Number(idx.ltp) > 0);
        const up = (idx.pchange || 0) >= 0;
        cards[i].classList.remove("is-up", "is-dn");
        if (hasVal) cards[i].classList.add(up ? "is-up" : "is-dn");
        cards[i].innerHTML = `
          <div class="macro-name" title="${idx.source || ""}">${idx.name}</div>
          <div class="macro-val mono">${hasVal ? fmtNum(idx.ltp) : "Standby"}</div>
          <div class="macro-chg mono ${hasVal ? (up ? "up" : "dn") : "muted"}">${hasVal ? `${up ? "+" : ""}${fmtNum(idx.change)} (${up ? "+" : ""}${fmtNum(idx.pchange)}%)` : "Retrying NSE Feed..."}</div>
        `;
      });
      if (m.breadth) {
        $("breadth-adv").textContent = `↑ ${m.breadth.advances}`;
        $("breadth-dec").textContent = `↓ ${m.breadth.declines}`;
        const ap = m.breadth.adv_pct || 50;
        $("breadth-fill").style.width = `${ap}%`;
        $("breadth-adv-pct").textContent = `${ap.toFixed(0)}%`;
        $("breadth-dec-pct").textContent = `${(100 - ap).toFixed(0)}%`;
      }
      renderMovers();
    } catch (_) {}
  }

  function renderMovers() {
    const m = state.macroData;
    if (!m) return;
    const rows = state.moversMode === "gainers" ? (m.top_gainers || []) : (m.top_losers || []);
    if (!rows.length) {
      $("movers-tbody").innerHTML = '<tr><td colspan="3" class="muted">No live movers returned.</td></tr>';
      return;
    }
    $("movers-tbody").innerHTML = rows.map((r, i) => {
      const up = r.pchange >= 0;
      return `<tr>
        <td><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
        <td>${miniSparkSvg(up, i + 1)}</td>
        <td class="mono" style="text-align:right;">
          <div style="font-weight:700;color:var(--text-1);">₹${fmtNum(r.ltp)}</div>
          <div class="${up ? "up" : "dn"}" style="font-size:10.5px;">${up ? "+" : ""}${fmtNum(r.pchange)}%</div>
        </td>
      </tr>`;
    }).join("");
  }

  // ================= TAB 1 (TERM) + TAB 4 (XAI) =================
  async function loadTerminal(force = false) {
    const sym = state.symbol;
    $("sym-title").textContent = sym;
    $("sym-avatar").textContent = sym.charAt(0);
    const tUi0 = performance.now();
    try {
      const d = await safeFetchJSON(`/api/terminal/${encodeURIComponent(sym)}?period=${state.period}&force=${force}`, "term", 26000);
      if (d.__aborted) return;
      if (d.__httpError || d.error) {
        $("term-chart").innerHTML = errBoxHtml(d.error || "Unable to fetch NSE data.", `loadSymbol('${sym}')`);
        return;
      }
      state.termData = d;
      applyLiveQuote(d.quote, false);
      renderTermChart(d.chart, sym);
      renderForecastAndKelly(d.ml_xai, d.quote.ltp);
      renderXAI(d.ml_xai);
      const uiMs = performance.now() - tUi0;
      updateLatencyHUD(d.telemetry.fetch_ms, d.telemetry.proc_ms, uiMs, d.quote.is_stale, d.quote.source_ts || d.quote.fetch_ts, false);
      loadExtrasAsync(sym);
    } catch (err) {
      $("term-chart").innerHTML = `<div class="dn" style="padding:20px;">Network error: ${err.message}</div>`;
    }
  }

  function renderTermChart(ch, sym) {
    if (!ch || !ch.dates || !ch.dates.length) return;
    $("term-chart").innerHTML = "";
    if (window.innerWidth <= 820 && ch.dates.length > 130) {
      const cut = ch.dates.length - 130;
      ch = Object.fromEntries(Object.entries(ch).map(([k, v]) => [k, Array.isArray(v) ? v.slice(cut) : v]));
    }
    const traces = [
      { type: "candlestick", x: ch.dates, open: ch.open, high: ch.high, low: ch.low, close: ch.close, name: sym, increasing: { line: { color: "#d4af68" }, fillcolor: "#c89d54" }, decreasing: { line: { color: "#c9443e" }, fillcolor: "#a8332e" }, xaxis: "x", yaxis: "y" },
      { type: "scattergl", mode: "lines", x: ch.dates, y: ch.ema20, name: "EMA 20", line: { color: "#ebc984", width: 1.5 }, xaxis: "x", yaxis: "y" },
      { type: "scattergl", mode: "lines", x: ch.dates, y: ch.ema50, name: "EMA 50", line: { color: "#d44c47", width: 1.3 }, xaxis: "x", yaxis: "y" },
      { type: "scattergl", mode: "lines", x: ch.dates, y: ch.ema200, name: "EMA 200", line: { color: "#8c7a5b", width: 1.3 }, xaxis: "x", yaxis: "y" },
      { type: "bar", x: ch.dates, y: ch.volume, name: "Volume", marker: { color: ch.close.map((c, i) => (c >= (ch.open[i] || c) ? "rgba(212,175,104,0.45)" : "rgba(201,68,62,0.45)")) }, xaxis: "x", yaxis: "y2" },
      { type: "scattergl", mode: "lines", x: ch.dates, y: ch.rsi14, name: "RSI 14", line: { color: "#d4af68", width: 1.5 }, xaxis: "x", yaxis: "y3" },
      { type: "bar", x: ch.dates, y: ch.macd_hist, name: "MACD Hist", marker: { color: (ch.macd_hist || []).map((v) => (v >= 0 ? "rgba(56,184,118,0.55)" : "rgba(201,68,62,0.55)")) }, xaxis: "x", yaxis: "y4" },
      { type: "scattergl", mode: "lines", x: ch.dates, y: ch.macd, name: "MACD", line: { color: "#ebc984", width: 1.2 }, xaxis: "x", yaxis: "y4" },
    ];
    const layout = {
      ...plotlyDark,
      showlegend: true,
      legend: { orientation: "h", y: 1.04, x: 0, font: { size: 10 } },
      xaxis: { ...plotlyDark.xaxis, rangeslider: { visible: false } },
      yaxis: { ...plotlyDark.yaxis, domain: [0.42, 1.0], title: "Price (₹)", side: "right" },
      yaxis2: { ...plotlyDark.yaxis, domain: [0.28, 0.39], title: "Vol", side: "right" },
      yaxis3: { ...plotlyDark.yaxis, domain: [0.14, 0.25], range: [0, 100], title: "RSI", side: "right" },
      yaxis4: { ...plotlyDark.yaxis, domain: [0.0, 0.11], title: "MACD", side: "right" },
      margin: { l: 14, r: 58, t: 16, b: 28 },
    };
    Plotly.react("term-chart", traces, layout, plotlyCfg);
  }

  function renderDepth(depth) {
    const el = $("depth-container");
    if (!depth || (!depth.bids?.length && !depth.asks?.length)) {
      $("depth-status").textContent = "Standby";
      $("depth-status").className = "badge badge-amber";
      el.innerHTML = '<div class="muted">Genuine 5-level NSE order book unavailable (post-close or throttled). Never fabricated.</div>';
      return;
    }
    $("depth-status").textContent = "Live L2";
    $("depth-status").className = "badge badge-green";
    const rows = Math.max(depth.bids.length, depth.asks.length);
    const maxQ = Math.max(1, ...depth.bids.map((b) => b.qty || 0), ...depth.asks.map((a) => a.qty || 0));
    let html = '<table class="data-tbl"><thead><tr><th>Bid Qty</th><th>Bid ₹</th><th>Ask ₹</th><th style="text-align:right;">Ask Qty</th></tr></thead><tbody>';
    for (let i = 0; i < rows; i++) {
      const b = depth.bids[i] || {};
      const a = depth.asks[i] || {};
      const bPct = Math.round(((b.qty || 0) / maxQ) * 100);
      const aPct = Math.round(((a.qty || 0) / maxQ) * 100);
      html += `<tr>
        <td class="up" style="background:linear-gradient(90deg, rgba(56,184,118,0.16) ${bPct}%, transparent ${bPct}%);">${b.qty || "-"}</td>
        <td class="up">${b.price ? fmtNum(b.price) : "-"}</td>
        <td class="dn">${a.price ? fmtNum(a.price) : "-"}</td>
        <td class="dn" style="text-align:right;background:linear-gradient(270deg, rgba(212,76,71,0.16) ${aPct}%, transparent ${aPct}%);">${a.qty || "-"}</td>
      </tr>`;
    }
    html += `</tbody></table><div class="dim" style="margin-top:6px;display:flex;justify-content:space-between;"><span>Total Buy: ${fmtNum(depth.total_buy_qty, 0)}</span><span>Total Sell: ${fmtNum(depth.total_sell_qty, 0)}</span></div>`;
    el.innerHTML = html;
  }

  function renderForecastAndKelly(ml, spot) {
    if (!ml || !ml.forecast_cone) return;
    const fc = ml.forecast_cone;
    $("fc-signal-badge").textContent = ml.signal || "NEUTRAL";
    $("fc-signal-badge").className = "badge " + (ml.predicted_return_pct >= 0.45 ? "badge-green" : ml.predicted_return_pct <= -0.45 ? "badge-red" : "badge-blue");
    $("fc-range").textContent = `${fmtINR(fc.target_low)} – ${fmtINR(fc.target_high)}`;

    Plotly.react("fc-chart", [
      { x: fc.hist_dates, y: fc.hist_values, mode: "lines+markers", name: "Historical", line: { color: "#ebc984", width: 2 }, marker: { size: 4 } },
      { x: fc.dates, y: fc.upper_95, mode: "lines", line: { width: 0 }, showlegend: false },
      { x: fc.dates, y: fc.lower_95, mode: "lines", fill: "tonexty", fillcolor: "rgba(212,175,104,0.18)", line: { width: 0 }, name: "95% CI" },
      { x: fc.dates, y: fc.mid, mode: "lines", name: "Forecast", line: { color: "#d4af68", width: 2, dash: "dot" } },
    ], { ...plotlyDark, margin: { l: 42, r: 8, t: 6, b: 22 }, showlegend: false }, plotlyCfg);

    const k = ml.kelly || {};
    $("kelly-opt").textContent = `${fmtNum(k.optimal_size_pct, 1)}%`;
    $("kelly-risk").textContent = `${fmtNum(k.risk_per_trade_pct, 2)}%`;
    $("kelly-tp").textContent = fmtINR(ml.take_profit);
    $("kelly-sl").textContent = fmtINR(ml.stop_loss);
    $("kelly-badge").textContent = k.within_limits ? "Within Limits" : "Capped at 10%";
    const updateShares = () => {
      const cap = Number($("kelly-cap").value || 500000);
      const alloc = cap * (Number(k.optimal_size_pct || 5) / 100);
      const sh = spot > 0 ? Math.floor(alloc / spot) : 0;
      $("kelly-shares").textContent = `${sh} sh (${fmtINR(sh * spot)})`;
    };
    $("kelly-cap").oninput = updateShares;
    updateShares();

    Plotly.react("kelly-gauge", [{
      type: "indicator", mode: "gauge+number", value: ml.confidence_pct || 60,
      number: { suffix: "%", font: { size: 17, color: "#ebc984" } },
      gauge: { axis: { range: [0, 100], visible: false }, bar: { color: "#d4af68" }, bgcolor: "#23201b", borderwidth: 0 },
    }], { paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 6, r: 6, t: 8, b: 8 } }, plotlyCfg);
  }

  function renderOptionChain(oc) {
    if (!oc || !oc.strikes?.length) {
      $("oc-expiry").textContent = "Standby";
      $("oc-pcr").textContent = "N/A";
      $("oc-mp").textContent = "N/A";
      $("oc-walls").textContent = "N/A";
      $("oc-chart").innerHTML = '<div class="muted" style="padding:18px 4px;font-size:11px;">Live NSE Option Chain unavailable (non-F&amp;O stock or feed throttled). Never fabricated.</div>';
      return;
    }
    $("oc-expiry").textContent = oc.expiry || "";
    $("oc-pcr").textContent = oc.pcr;
    $("oc-mp").textContent = fmtNum(oc.max_pain, 0);
    $("oc-walls").textContent = `${fmtNum(oc.call_wall, 0)} / ${fmtNum(oc.put_wall, 0)}`;
    Plotly.react("oc-chart", [
      { type: "bar", x: oc.strikes.map((s) => s.strike), y: oc.strikes.map((s) => s.pe_oi), name: "PE OI", marker: { color: "#38b876" } },
      { type: "bar", x: oc.strikes.map((s) => s.strike), y: oc.strikes.map((s) => s.ce_oi), name: "CE OI", marker: { color: "#c9443e" } },
    ], { ...plotlyDark, barmode: "group", margin: { l: 34, r: 6, t: 4, b: 22 }, showlegend: false }, plotlyCfg);
  }

  // ================= TAB 2: FLAGSHIP INSTITUTIONAL ALPHA DESK =================
  async function runAI() {
    const mode = state.aiMode;
    const univ = $("ai-universe").value;
    const topN = $("ai-topn").value;
    const deep = $("ai-deep-ml").checked;
    $("ai-tbody").innerHTML = '<tr><td colspan="10" class="muted">Running multi-factor institutional NSE scan...</td></tr>';
    $("ai-podium").innerHTML = '<div class="card muted" style="grid-column:1/-1;">Ranking high-conviction setups &amp; computing volatility-scaled entry/target/SL tickets...</div>';
    try {
      const d = await safeFetchJSON(`/api/aidesk?index_name=${encodeURIComponent(univ)}&mode=${mode}&top_n=${topN}&deep_ml=${deep}`, "ai", 32000);
      if (d.__aborted) return;
      if (d.__httpError || d.error) {
        $("ai-tbody").innerHTML = `<tr><td colspan="10">${errBoxHtml(d.error, "document.getElementById('btn-run-ai').click()")}</td></tr>`;
        $("ai-podium").innerHTML = "";
        return;
      }
      state.aiData = d;
      $("ai-meta").textContent = `${d.source} • ${d.cpp_engine || "C++17"} • Total ${d.elapsed_ms} ms`;

      const ds = d.desk_summary || {};
      const regCls = (ds.market_regime || "").includes("RISK-ON") ? "up" : (ds.market_regime || "").includes("DEFENSIVE") ? "dn" : "";
      $("ai-kpis").innerHTML = `
        <div class="stat-box accent-top">
          <div class="stat-lbl">Market Regime &amp; Breadth</div>
          <div class="stat-val ${regCls}" style="font-size:13.5px;">${ds.market_regime || "--"}</div>
          <div class="stat-sub mono"><span class="up">▲ ${ds.advances ?? 0}</span> / <span class="dn">▼ ${ds.declines ?? 0}</span> (${ds.breadth_pct ?? 50}% Adv)</div>
        </div>
        <div class="stat-box green-top">
          <div class="stat-lbl">#1 Highest Conviction</div>
          <div class="stat-val mono"><span class="clickable-sym" onclick="loadSymbol('${ds.top_pick || ""}')">${ds.top_pick || "--"}</span> <span class="up" style="font-size:13px;">${ds.top_score || 0}</span></div>
          <div class="stat-sub">Click symbol to open Live Chart</div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">Desk Avg Score / R:R</div>
          <div class="stat-val mono">${ds.avg_score || 0} <span class="dim" style="font-size:12px;">/</span> <span class="gold">${ds.avg_rr || 0}x</span></div>
          <div class="stat-sub">Avg Confidence: <b>${ds.avg_confidence || 0}%</b></div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">Universe Scanned</div>
          <div class="stat-val mono">${d.scanned_count || 0} <span class="dim" style="font-size:11px;">stocks</span></div>
          <div class="stat-sub">${d.universe} • ${d.deep_ml_applied ? "Walk-Forward ML On" : "Causal Factor Engine"}</div>
        </div>
      `;

      const top3 = (d.picks || []).slice(0, 3);
      $("ai-podium").innerHTML = top3.map((p, idx) => {
        const isSell = p.side === "SELL" || (p.signal || "").includes("SELL");
        const f = p.factors || { momentum: 70, structure: 70, liquidity: 70, trend: 70 };
        return `
          <div class="alpha-card ${isSell ? "is-sell" : "is-buy"}">
            <div class="alpha-card-top">
              <div>
                <div class="alpha-rank">RANK #${idx + 1} • ${p.risk} RISK</div>
                <div class="alpha-sym mono" onclick="loadSymbol('${p.symbol}')">${p.symbol}</div>
                <div class="mono" style="font-size:11.5px;margin-top:2px;">
                  <b>${fmtINR(p.ltp)}</b>
                  <span class="${p.pchange >= 0 ? "up" : "dn"}" style="margin-left:6px;">${p.pchange >= 0 ? "+" : ""}${fmtNum(p.pchange)}%</span>
                </div>
              </div>
              <div style="text-align:right;">
                <span class="badge ${isSell ? "badge-red" : "badge-green"}">${p.signal}</span>
                <div class="mono gold" style="font-size:15px;font-weight:700;margin-top:4px;">${p.score} <span class="dim" style="font-size:10px;">/100</span></div>
              </div>
            </div>

            <div class="alpha-ticket mono">
              <div><div class="alpha-ticket-lbl">Entry</div><div class="alpha-ticket-val">${fmtNum(p.entry, 1)}</div></div>
              <div><div class="alpha-ticket-lbl">Target 1</div><div class="alpha-ticket-val up">${fmtNum(p.target_1, 1)}</div></div>
              <div><div class="alpha-ticket-lbl">Stop Loss</div><div class="alpha-ticket-val dn">${fmtNum(p.stop_loss, 1)}</div></div>
              <div><div class="alpha-ticket-lbl">R:R Ratio</div><div class="alpha-ticket-val gold">${p.rr_ratio}x</div></div>
            </div>

            <div class="factor-row">
              ${[["MOM", f.momentum], ["STR", f.structure], ["LIQ", f.liquidity], ["TRD", f.trend]].map(([lbl, val]) => `
                <div class="factor-pill">
                  <div class="factor-pill-hdr"><span>${lbl}</span><b class="mono">${Math.round(val)}</b></div>
                  <div class="factor-bar"><div class="factor-bar-fill" style="width:${Math.min(100, val)}%;"></div></div>
                </div>
              `).join("")}
            </div>

            <div class="muted" style="font-size:11px;line-height:1.4;">${p.rationale}</div>

            <div class="alpha-actions">
              <button class="btn-primary" onclick="loadSymbol('${p.symbol}')">Open Chart</button>
              <button class="btn-ghost" onclick="openSymbolInTab('${p.symbol}', 'mc')">Monte Carlo</button>
              <button class="btn-ghost" onclick="openSymbolInTab('${p.symbol}', 'scr')">Fundamentals</button>
            </div>
          </div>
        `;
      }).join("");

      const picks = d.picks || [];
      Plotly.react("ai-scatter-chart", [{
        type: "scatter", mode: "markers+text",
        x: picks.map((p) => (mode === "intraday" ? p.pchange : mode === "swing" ? p.ret_30d_pct : p.ret_1y_pct)),
        y: picks.map((p) => p.score),
        text: picks.map((p) => p.symbol), textposition: "top center",
        marker: {
          size: picks.map((p) => Math.max(10, Math.min(26, (p.confidence || 70) * 0.24))),
          color: picks.map((p) => (p.side === "SELL" ? "#c9443e" : "#d4af68")),
          opacity: 0.9,
          line: { color: "#141519", width: 1 },
        },
        hovertemplate: "<b>%{text}</b><br>Score: %{y}<br>Momentum: %{x}%<extra></extra>",
      }], {
        ...plotlyDark,
        xaxis: { ...plotlyDark.xaxis, title: mode === "intraday" ? "Intraday % Change" : mode === "swing" ? "30D Return %" : "1Y Return %" },
        yaxis: { ...plotlyDark.yaxis, title: "Alpha Score (0–100)" },
      }, plotlyCfg);

      const top10 = picks.slice(0, 10).reverse();
      Plotly.react("ai-factor-chart", [{
        type: "bar", orientation: "h",
        y: top10.map((p) => p.symbol),
        x: top10.map((p) => p.score),
        text: top10.map((p) => `${p.score} (${p.rr_ratio}x)`),
        textposition: "outside",
        marker: { color: top10.map((p) => (p.side === "SELL" ? "#c9443e" : "#d4af68")) },
      }], {
        ...plotlyDark,
        margin: { l: 86, r: 58, t: 10, b: 28 },
        xaxis: { ...plotlyDark.xaxis, range: [0, 112], title: "Conviction Score" },
      }, plotlyCfg);

      renderAITable();
    } catch (err) {
      $("ai-tbody").innerHTML = `<tr><td colspan="10" class="dn">Alpha Engine error: ${err.message}</td></tr>`;
    }
  }

  function renderAITable() {
    if (!state.aiData) return;
    const q = ($("ai-filter-txt")?.value || "").trim().toUpperCase();
    const f = state.aiFilter;
    const rows = (state.aiData.picks || []).filter((p) => {
      if (f === "BUY" && p.side === "SELL") return false;
      if (f === "SELL" && p.side !== "SELL") return false;
      if (f === "HIGH" && p.score < 75) return false;
      if (q && !p.symbol.includes(q)) return false;
      return true;
    });
    if (!rows.length) {
      $("ai-tbody").innerHTML = '<tr><td colspan="10" class="muted">No setups match current filter.</td></tr>';
      return;
    }
    $("ai-tbody").innerHTML = rows.map((p, i) => `
      <tr>
        <td class="mono dim">${i + 1}</td>
        <td><span class="clickable-sym" onclick="loadSymbol('${p.symbol}')">${p.symbol}</span></td>
        <td><span class="badge ${p.side === "SELL" ? "badge-red" : "badge-green"}">${p.signal}</span></td>
        <td class="mono">${fmtINR(p.ltp)}</td>
        <td class="mono ${p.pchange >= 0 ? "up" : "dn"}">${p.pchange >= 0 ? "+" : ""}${fmtNum(p.pchange)}%</td>
        <td>${scoreBarHtml(p.score)}</td>
        <td class="mono" style="font-size:11px;white-space:nowrap;">${fmtNum(p.entry, 1)} / <span class="up">${fmtNum(p.target_1, 1)}</span> / <span class="dn">${fmtNum(p.stop_loss, 1)}</span></td>
        <td class="mono gold" style="font-weight:700;">${p.rr_ratio}x</td>
        <td class="mono">${p.confidence}%</td>
        <td class="muted" style="max-width:280px;">${p.rationale}</td>
      </tr>
    `).join("");
  }

  // ================= TAB 3: ADV ADVISORY MEMO =================
  async function runAdvisory() {
    $("adv-content").innerHTML = '<div class="muted">Synthesizing Investment Committee research tear sheet...</div>';
    try {
      const d = await safeFetchJSON(`/api/advisory/${encodeURIComponent(state.symbol)}`, "adv", 28000);
      if (d.__aborted) return;
      if (d.__httpError || d.error || !d.scenarios) {
        $("adv-content").innerHTML = errBoxHtml(d.error || `Advisory data unavailable for ${state.symbol}.`, "document.getElementById('btn-run-adv').click()");
        return;
      }
      state.advData = d;
      $("adv-meta").textContent = `Generated ${d.generated_at || "--"} • ${d.elapsed_ms || 0} ms`;
      const sc = d.scenarios || {};
      const bull = sc.bull || { target: null, upside_pct: 0, driver: "--" };
      const base = sc.base || { target: null, upside_pct: 0, driver: "--" };
      const bear = sc.bear || { target: null, upside_pct: 0, driver: "--" };
      $("adv-content").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
          <div>
            <h2 style="font-size:17px;color:var(--gold-bright);">${d.company_name || state.symbol} (${d.symbol || state.symbol}:NSE)</h2>
            <div class="muted">${d.industry || "NSE Equity"} • Live Spot: <b class="mono">${fmtINR(d.spot)}</b></div>
          </div>
          <span class="badge badge-blue" style="font-size:11.5px;padding:6px 12px;">${d.stance || "HOLD"} (${d.composite_score ?? 50}/100)</span>
        </div>
        <p style="margin-bottom:14px;color:var(--text-2);">${d.about || ""}</p>
        <div class="grid-3">
          <div class="stat-box green-top"><div class="stat-lbl">Bull Case (12M)</div><div class="stat-val mono up">${fmtINR(bull.target)} (+${bull.upside_pct}%)</div><div class="dim" style="font-size:11px;margin-top:4px;">${bull.driver}</div></div>
          <div class="stat-box accent-top"><div class="stat-lbl">Base Case (12M)</div><div class="stat-val mono gold">${fmtINR(base.target)} (${base.upside_pct >= 0 ? "+" : ""}${base.upside_pct}%)</div><div class="dim" style="font-size:11px;margin-top:4px;">${base.driver}</div></div>
          <div class="stat-box" style="border-color:var(--red-ring);"><div class="stat-lbl">Bear Case (12M)</div><div class="stat-val mono dn">${fmtINR(bear.target)} (${bear.upside_pct}%)</div><div class="dim" style="font-size:11px;margin-top:4px;">${bear.driver}</div></div>
        </div>
        <div class="grid-3">
          <div class="card"><div class="card-title" style="margin-bottom:8px;">Investment Thesis</div><ul class="bullet-list">${(d.thesis || []).map((t) => `<li>${t}</li>`).join("")}</ul></div>
          <div class="card"><div class="card-title" style="margin-bottom:8px;">Key Catalysts</div><ul class="bullet-list">${(d.catalysts || []).map((c) => `<li>${c}</li>`).join("")}</ul></div>
          <div class="card"><div class="card-title" style="margin-bottom:8px;">Key Risks</div><ul class="bullet-list">${(d.risks || []).map((r) => `<li>${r}</li>`).join("")}</ul></div>
        </div>
      `;
    } catch (err) {
      $("adv-content").innerHTML = errBoxHtml(`Advisory error: ${err.message}`, "document.getElementById('btn-run-adv').click()");
    }
  }

  function downloadBlob(content, filename, mime) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([content], { type: mime }));
    a.download = filename;
    a.click();
    showToast(`Exported ${filename}`, "ok");
  }

  // ================= TAB 4: XAI =================
  function renderXAI(ml) {
    if (!ml || !ml.xai) return;
    $("xai-sym-lbl").textContent = state.symbol;
    $("xai-sig-badge").textContent = `${ml.signal || "NEUTRAL"} (${ml.predicted_return_pct >= 0 ? "+" : ""}${ml.predicted_return_pct || 0}%)`;
    const x = ml.xai;
    const w = x.ensemble_weights || {};
    const wEntries = Object.entries(w);
    const wStr = wEntries.map(([k, v]) => `${k} ${(Number(v) * 100).toFixed(0)}%`).join(" • ") || "4-Model Ensemble";
    const m1 = wEntries[0] || ["Boosted", 0.38];
    const m2 = wEntries[1] || ["Bagged", 0.30];
    $("xai-kpis").innerHTML = `
      <div class="stat-box"><div class="stat-lbl">${m1[0]} / ${m2[0]}</div><div class="stat-val mono">${(Number(m1[1]) * 100).toFixed(0)}% / ${(Number(m2[1]) * 100).toFixed(0)}%</div><div class="stat-sub">${wStr}</div></div>
      <div class="stat-box green-top"><div class="stat-lbl">Purged OOS Dir. Acc</div><div class="stat-val mono up">${fmtNum(x.metrics?.dir_acc, 1)}%</div><div class="stat-sub">3-Fold Walk-Forward</div></div>
      <div class="stat-box accent-top"><div class="stat-lbl">OOS Spearman IC / MAE</div><div class="stat-val mono gold">${x.metrics?.spearman_ic != null ? (x.metrics.spearman_ic >= 0 ? "+" : "") + fmtNum(x.metrics.spearman_ic, 3) : "--"} <span class="dim" style="font-size:11px;">/ ${fmtNum(x.metrics?.mae_pct, 2)}%</span></div><div class="stat-sub">GARCH Vol: ${ml.garch_ann_vol_pct ?? "--"}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Hurst(60) Regime</div><div class="stat-val mono">${ml.hurst_60 ?? "0.50"} <span class="dim" style="font-size:11px;">${ml.fractal_regime || "NEUTRAL"}</span></div><div class="stat-sub">Confidence: ${fmtNum(ml.confidence_pct, 1)}%</div></div>
    `;
    $("xai-narrative").textContent = x.explanation || "";

    const p = x.pareto || [];
    Plotly.react("xai-pareto-chart", [
      { type: "bar", x: p.map((i) => i.feature), y: p.map((i) => i.weight_pct), name: "Weight %", marker: { color: "#d4af68" } },
      { type: "scatter", mode: "lines+markers", x: p.map((i) => i.feature), y: p.map((i) => i.cumulative_pct), name: "Cumulative %", yaxis: "y2", line: { color: "#38b876", width: 2 } },
    ], { ...plotlyDark, xaxis: { ...plotlyDark.xaxis, type: "category" }, yaxis: { ...plotlyDark.yaxis, title: "Weight %" }, yaxis2: { overlaying: "y", side: "right", range: [0, 105], showgrid: false, title: "Cum %" } }, plotlyCfg);

    const fam = x.family_donut || [];
    Plotly.react("xai-donut-chart", [{
      type: "pie", hole: 0.58, labels: fam.map((f) => f.family), values: fam.map((f) => f.pct),
      marker: { colors: ["#d4af68", "#38b876", "#a8443a", "#8c7a5b", "#e2b154", "#5c5346"] },
    }], { ...plotlyDark, margin: { l: 10, r: 10, t: 10, b: 10 } }, plotlyCfg);

    const zs = x.zscores_60d || [];
    Plotly.react("xai-z-chart", [{
      type: "bar", orientation: "h",
      y: zs.map((z) => z.feature), x: zs.map((z) => z.zscore_60d),
      marker: { color: zs.map((z) => (z.zscore_60d >= 0 ? "#38b876" : "#c9443e")) },
    }], { ...plotlyDark, margin: { l: 110, r: 20, t: 10, b: 28 }, xaxis: { ...plotlyDark.xaxis, title: "60-Day Z-Score (σ)" } }, plotlyCfg);
  }

  // ================= TAB 5: MC MONTE CARLO =================
  async function runMC() {
    const sims = $("mc-sims").value;
    const hor = $("mc-horizon").value;
    const tp = $("mc-tp").value;
    const sl = $("mc-sl").value;
    $("mc-engine-badge").textContent = "Running...";
    const d = await safeFetchJSON(`/api/montecarlo/${encodeURIComponent(state.symbol)}?n_sims=${sims}&horizon=${hor}&tp_pct=${tp}&sl_pct=${sl}`, "mc", 28000);
    if (d.__aborted) return;
    if (d.__httpError || d.error || !d.summary || !d.fan) {
      $("mc-engine-badge").textContent = "Feed Error";
      $("mc-kpis").innerHTML = `<div style="grid-column:1/-1;">${errBoxHtml(d.error || `Monte Carlo data unavailable for ${state.symbol}.`, "document.getElementById('btn-run-mc').click()")}</div>`;
      return;
    }
    $("mc-engine-badge").textContent = `${d.engine} • ${d.sim_ms} ms`;
    const s = d.summary;
    $("mc-kpis").innerHTML = `
      <div class="stat-box green-top"><div class="stat-lbl">TP-First Prob (${fmtINR(d.tp)})</div><div class="stat-val mono up">${s.tp_first_prob}%</div></div>
      <div class="stat-box" style="border-color:var(--red-ring);"><div class="stat-lbl">SL-First Prob (${fmtINR(d.sl)})</div><div class="stat-val mono dn">${s.sl_first_prob}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Median Intra-Drawdown</div><div class="stat-val mono dn">${s.median_intra_dd_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">95% VaR / CVaR</div><div class="stat-val mono dn">${s.var_95_pct}% / ${s.cvar_95_pct}%</div></div>
    `;
    const f = d.fan;
    const traces = [
      { x: f.days, y: f.p95, mode: "lines", line: { width: 0 }, showlegend: false },
      { x: f.days, y: f.p5, mode: "lines", fill: "tonexty", fillcolor: "rgba(212,175,104,0.14)", line: { width: 0 }, name: "5–95% Band" },
    ];
    if (f.p75 && f.p25) {
      traces.push({ x: f.days, y: f.p75, mode: "lines", line: { width: 0 }, showlegend: false });
      traces.push({ x: f.days, y: f.p25, mode: "lines", fill: "tonexty", fillcolor: "rgba(212,175,104,0.24)", line: { width: 0 }, name: "25–75% IQR" });
    }
    traces.push(
      { x: f.days, y: f.p50, mode: "lines", name: "Median Path", line: { color: "#ebc984", width: 2.5 } },
      { x: [0, d.horizon], y: [d.tp, d.tp], mode: "lines", name: "Take Profit", line: { color: "#38b876", dash: "dash" } },
      { x: [0, d.horizon], y: [d.sl, d.sl], mode: "lines", name: "Stop Loss", line: { color: "#c9443e", dash: "dash" } },
    );
    Plotly.react("mc-fan-chart", traces, { ...plotlyDark, xaxis: { ...plotlyDark.xaxis, title: "Trading Days" }, yaxis: { ...plotlyDark.yaxis, title: "Price (₹)" } }, plotlyCfg);

    Plotly.react("mc-hist-chart", [{
      type: "bar", x: d.terminal_hist.bins, y: d.terminal_hist.counts, marker: { color: "#d4af68" },
    }], { ...plotlyDark, xaxis: { ...plotlyDark.xaxis, title: "Terminal Price (₹)" }, yaxis: { ...plotlyDark.yaxis, title: "Paths" } }, plotlyCfg);
  }

  // ================= TAB 6: BLK BATCH SCREENER =================
  async function runScreener() {
    const sec = $("blk-sector").value;
    $("blk-tbody").innerHTML = '<tr><td colspan="8" class="muted">Scanning NSE universe...</td></tr>';
    const d = await safeFetchJSON(`/api/screener?sector=${encodeURIComponent(sec)}`, "blk", 32000);
    if (d.__aborted) return;
    if (d.__httpError || d.error) {
      $("blk-tbody").innerHTML = `<tr><td colspan="8">${errBoxHtml(d.error || "Screener feed unavailable.", "document.getElementById('btn-run-blk').click()")}</td></tr>`;
      return;
    }
    state.blkData = d;
    $("blk-meta").textContent = `${d.count || 0} stocks • ${d.workers || 8} • ${d.elapsed_ms || 0} ms`;
    renderScreenerTable();
    resizeVisibleCharts();
  }

  function renderScreenerTable() {
    if (!state.blkData) return;
    const minSc = Number($("blk-min-score").value || 0);
    const reg = state.blkRegime;
    const rows = (state.blkData.results || []).filter((r) => r.setup_score >= minSc && (reg === "ALL" || r.regime === reg));
    $("blk-tbody").innerHTML = rows.map((r) => `
      <tr>
        <td><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
        <td class="mono">${fmtNum(r.ltp)}</td>
        <td class="mono ${r.pchange >= 0 ? "up" : "dn"}">${r.pchange >= 0 ? "+" : ""}${fmtNum(r.pchange)}%</td>
        <td class="mono">${r.rsi_14}</td>
        <td class="mono ${r.vwap_spread_pct >= 0 ? "up" : "dn"}">${r.vwap_spread_pct >= 0 ? "+" : ""}${r.vwap_spread_pct}%</td>
        <td class="mono">${r.delivery_pct != null ? r.delivery_pct + "%" : "N/A"}</td>
        <td class="mono">${r.risk_reward}x</td>
        <td>${scoreBarHtml(r.setup_score)}</td>
      </tr>
    `).join("") || '<tr><td colspan="8" class="muted">No stocks match filter criteria.</td></tr>';

    Plotly.react("blk-bubble-chart", [{
      type: "scatter", mode: "markers+text",
      x: rows.map((r) => r.risk_reward), y: rows.map((r) => r.setup_score),
      text: rows.map((r) => r.symbol), textposition: "top center",
      marker: { size: rows.map((r) => Math.max(10, Math.min(28, (r.delivery_pct || 35) * 0.45))), color: rows.map((r) => (r.regime === "BULLISH" ? "#d4af68" : "#c9443e")), opacity: 0.88 },
    }], { ...plotlyDark, xaxis: { ...plotlyDark.xaxis, title: "Risk / Reward Ratio" }, yaxis: { ...plotlyDark.yaxis, title: "Setup Score (0-100)" } }, plotlyCfg);
  }

  // ================= TAB 7: NLP FILINGS & NEWS =================
  async function runNLP() {
    $("nlp-tbody").innerHTML = '<tr><td colspan="5" class="muted">Fetching official NSE filings &amp; RSS feeds...</td></tr>';
    const d = await safeFetchJSON(`/api/nlp/${encodeURIComponent(state.symbol)}`, "nlp", 24000);
    if (d.__aborted) return;
    if (d.__httpError || d.error) {
      $("nlp-tbody").innerHTML = `<tr><td colspan="5">${errBoxHtml(d.error || "Filings feed unavailable.", "document.getElementById('btn-run-nlp').click()")}</td></tr>`;
      return;
    }
    state.nlpData = d;
    $("nlp-meta").textContent = `${d.count} deduplicated items (${d.official_count} official NSE) • ${d.fetch_ms} ms`;
    const pctPos = Math.max(4, Math.min(96, 50 + (Number(d.aggregate_sentiment || 0) * 50)));
    $("nlp-kpis").innerHTML = `
      <div class="stat-box">
        <div class="stat-lbl">Weighted Sentiment</div>
        <div class="stat-val mono ${d.aggregate_sentiment >= 0 ? "up" : "dn"}">${d.aggregate_sentiment >= 0 ? "+" : ""}${d.aggregate_sentiment}</div>
        <div class="sent-meter"><div class="sent-needle" style="left:${pctPos}%"></div></div>
      </div>
      <div class="stat-box"><div class="stat-lbl">NLP Regime</div><div class="stat-val">${d.regime}</div></div>
      <div class="stat-box"><div class="stat-lbl">Vol-Scaled 1D Shock</div><div class="stat-val mono ${d.vol_scaled_1d_shock_pct >= 0 ? "up" : "dn"}">${d.vol_scaled_1d_shock_pct >= 0 ? "+" : ""}${d.vol_scaled_1d_shock_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Official NSE Filings</div><div class="stat-val mono">${d.official_count} (1.5x wt)</div></div>
    `;
    renderNLPTable();
  }

  function renderNLPTable() {
    if (!state.nlpData) return;
    const f = state.nlpFilter;
    const items = (state.nlpData.items || []).filter((it) => {
      if (f === "OFFICIAL") return Boolean(it.is_official);
      if (f === "NEWS") return !it.is_official;
      return true;
    });
    $("nlp-tbody").innerHTML = items.map((it) => `
      <tr>
        <td><span class="badge ${it.is_official ? "badge-blue" : "badge-amber"}">${it.source}</span></td>
        <td><a href="${it.url}" target="_blank" style="color:var(--text-1);text-decoration:none;font-weight:600;">${it.title}</a><div class="dim" style="font-size:11px;margin-top:2px;">Catalysts: ${(it.catalysts || []).join(", ")}</div></td>
        <td class="mono">${it.weight}x</td>
        <td><span class="badge ${it.sentiment_label === "BULLISH" ? "badge-green" : it.sentiment_label === "BEARISH" ? "badge-red" : "badge-blue"}">${it.sentiment_label} (${it.sentiment_score})</span></td>
        <td class="mono dim" style="font-size:11px;">${it.timestamp || "--"}</td>
      </tr>
    `).join("") || '<tr><td colspan="5" class="muted">No filings or news items match this filter.</td></tr>';
  }

  // ================= TAB 8: SCR A-TO-Z FUNDAMENTALS =================
  async function runFundamentals() {
    $("scr-statements").innerHTML = '<div class="muted">Loading A-to-Z NSE + Screener.in fundamentals &amp; financial charts...</div>';
    const d = await safeFetchJSON(`/api/fundamentals/${encodeURIComponent(state.symbol)}`, "scr", 28000);
    if (d.__aborted) return;
    if (d.__httpError || d.error) {
      $("scr-statements").innerHTML = errBoxHtml(d.error || `Fundamentals unavailable for ${state.symbol}.`, "document.getElementById('btn-run-scr').click()");
      return;
    }
    $("scr-company-title").textContent = `${d.company_name || state.symbol} (${state.symbol}:NSE)`;
    $("scr-overall").textContent = `Health: ${d.overall_health_score}/100`;
    $("scr-quality-badge").textContent = `Data Quality: ${d.data_quality} (${d.missing_metrics_count} missing)`;
    $("scr-meta").textContent = `${d.cache_hit ? "Cached" : "Fresh"} • ${d.elapsed_ms || d.fetch_ms} ms`;
    $("scr-about").textContent = d.about || "Official NSE & Screener.in fundamental profile.";
    $("scr-pros").innerHTML = (d.pros && d.pros.length) ? d.pros.map((p) => `<li>${p}</li>`).join("") : '<li class="dim">No standout strengths listed.</li>';
    $("scr-cons").innerHTML = (d.cons && d.cons.length) ? d.cons.map((c) => `<li>${c}</li>`).join("") : '<li class="dim">No major red flags listed.</li>';

    const catX = { ...plotlyDark.xaxis, type: "category", tickangle: -25 };

    const pKeys = Object.keys(d.pillars || {});
    Plotly.react("scr-pillar-chart", [{
      type: "bar", x: pKeys, y: pKeys.map((k) => d.pillars[k]),
      text: pKeys.map((k) => `${d.pillars[k]}`), textposition: "outside",
      marker: { color: ["#d4af68", "#38b876", "#b88940", "#c9443e", "#8c7a5b"] },
    }], { ...plotlyDark, xaxis: catX, yaxis: { ...plotlyDark.yaxis, range: [0, 110], title: "Score" } }, plotlyCfg);

    const shPie = d.charts?.shareholding_pie || [];
    if (shPie.length) {
      $("scr-pie-chart").innerHTML = "";
      Plotly.react("scr-pie-chart", [{
        type: "pie", hole: 0.55,
        labels: shPie.map((x) => x.label), values: shPie.map((x) => x.value),
        textinfo: "label+percent",
        marker: { colors: ["#d4af68", "#38b876", "#a8443a", "#8c7a5b", "#5e6b52"] },
      }], { ...plotlyDark, margin: { l: 10, r: 10, t: 10, b: 10 }, showlegend: true, legend: { orientation: "h", y: -0.05 } }, plotlyCfg);
    } else {
      $("scr-pie-chart").innerHTML = '<div class="muted" style="padding:20px;">Shareholding pattern unavailable for this symbol.</div>';
    }

    const qtr = d.charts?.quarterly || { labels: [], series: {} };
    if (qtr.labels && qtr.labels.length) {
      $("scr-qtr-chart").innerHTML = "";
      const traces = [];
      if (qtr.series["Sales"]) traces.push({ type: "bar", name: "Revenue (₹ Cr)", x: qtr.labels, y: qtr.series["Sales"], marker: { color: "#d4af68" } });
      if (qtr.series["Net Profit"]) traces.push({ type: "bar", name: "Net Profit (₹ Cr)", x: qtr.labels, y: qtr.series["Net Profit"], marker: { color: "#38b876" } });
      if (qtr.series["OPM"]) traces.push({ type: "scatter", mode: "lines+markers", name: "OPM %", x: qtr.labels, y: qtr.series["OPM"], yaxis: "y2", line: { color: "#c9443e", width: 2 } });
      Plotly.react("scr-qtr-chart", traces, {
        ...plotlyDark, barmode: "group",
        legend: { orientation: "h", y: 1.12, x: 0, font: { size: 10 } },
        xaxis: catX, yaxis: { ...plotlyDark.yaxis, title: "₹ Cr" },
        yaxis2: { overlaying: "y", side: "right", showgrid: false, title: "OPM %", ticksuffix: "%" },
        margin: { l: 52, r: 44, t: 28, b: 42 },
      }, plotlyCfg);
    } else {
      $("scr-qtr-chart").innerHTML = '<div class="muted" style="padding:20px;">Quarterly financial series unavailable.</div>';
    }

    const pnl = d.charts?.annual_pnl || { labels: [], series: {} };
    if (pnl.labels && pnl.labels.length) {
      $("scr-pnl-chart").innerHTML = "";
      const traces = [];
      if (pnl.series["Sales"]) traces.push({ type: "bar", name: "Sales (₹ Cr)", x: pnl.labels, y: pnl.series["Sales"], marker: { color: "#d4af68" } });
      if (pnl.series["Operating Profit"]) traces.push({ type: "bar", name: "Operating Profit", x: pnl.labels, y: pnl.series["Operating Profit"], marker: { color: "#8c7a5b" } });
      if (pnl.series["Net Profit"]) traces.push({ type: "scatter", mode: "lines+markers", name: "Net Profit", x: pnl.labels, y: pnl.series["Net Profit"], line: { color: "#38b876", width: 2.2 } });
      Plotly.react("scr-pnl-chart", traces, {
        ...plotlyDark, barmode: "group",
        legend: { orientation: "h", y: 1.12, x: 0, font: { size: 10 } },
        xaxis: catX, yaxis: { ...plotlyDark.yaxis, title: "₹ Cr" },
        margin: { l: 52, r: 16, t: 28, b: 42 },
      }, plotlyCfg);
    } else {
      $("scr-pnl-chart").innerHTML = '<div class="muted" style="padding:20px;">Annual P&amp;L series unavailable.</div>';
    }

    const cf = d.charts?.cash_flow || { labels: [], series: {} };
    if (cf.labels && cf.labels.length) {
      $("scr-cf-chart").innerHTML = "";
      const traces = [];
      if (cf.series["Cash from Operating"]) traces.push({ type: "bar", name: "Operating", x: cf.labels, y: cf.series["Cash from Operating"], marker: { color: "#38b876" } });
      if (cf.series["Cash from Investing"]) traces.push({ type: "bar", name: "Investing", x: cf.labels, y: cf.series["Cash from Investing"], marker: { color: "#c9443e" } });
      if (cf.series["Cash from Financing"]) traces.push({ type: "bar", name: "Financing", x: cf.labels, y: cf.series["Cash from Financing"], marker: { color: "#d4af68" } });
      if (cf.series["Net Cash Flow"]) traces.push({ type: "scatter", mode: "lines+markers", name: "Net Cash Flow", x: cf.labels, y: cf.series["Net Cash Flow"], line: { color: "#ebc984", width: 2 } });
      Plotly.react("scr-cf-chart", traces, {
        ...plotlyDark, barmode: "group",
        legend: { orientation: "h", y: 1.12, x: 0, font: { size: 10 } },
        xaxis: catX, yaxis: { ...plotlyDark.yaxis, title: "₹ Cr" },
        margin: { l: 52, r: 16, t: 28, b: 42 },
      }, plotlyCfg);
    } else {
      $("scr-cf-chart").innerHTML = '<div class="muted" style="padding:20px;">Cash flow series unavailable.</div>';
    }

    const bs = d.charts?.balance_sheet || { labels: [], series: {} };
    if (bs.labels && bs.labels.length) {
      $("scr-bs-chart").innerHTML = "";
      const traces = [];
      if (bs.series["Reserves"]) traces.push({ type: "bar", name: "Reserves (₹ Cr)", x: bs.labels, y: bs.series["Reserves"], marker: { color: "#38b876" } });
      if (bs.series["Borrowings"]) traces.push({ type: "bar", name: "Borrowings (₹ Cr)", x: bs.labels, y: bs.series["Borrowings"], marker: { color: "#c9443e" } });
      if (bs.series["Total Assets"]) traces.push({ type: "scatter", mode: "lines+markers", name: "Total Assets", x: bs.labels, y: bs.series["Total Assets"], line: { color: "#ebc984", width: 2 } });
      Plotly.react("scr-bs-chart", traces, {
        ...plotlyDark, barmode: "group",
        legend: { orientation: "h", y: 1.12, x: 0, font: { size: 10 } },
        xaxis: catX, yaxis: { ...plotlyDark.yaxis, title: "₹ Cr" },
        margin: { l: 52, r: 16, t: 28, b: 42 },
      }, plotlyCfg);
    } else {
      $("scr-bs-chart").innerHTML = '<div class="muted" style="padding:20px;">Balance sheet series unavailable.</div>';
    }

    $("scr-matrix-tbody").innerHTML = (d.matrix_28 || []).map((m) => `
      <tr>
        <td class="dim">${m.group}</td>
        <td>${m.metric}</td>
        <td class="mono" style="text-align:right;font-weight:600;">${m.value != null ? fmtNum(m.value) : '<span class="badge badge-amber">MISSING</span>'}</td>
      </tr>
    `).join("");

    const tbls = d.tables || {};
    const names = Object.keys(tbls);
    if (!names.length) {
      $("scr-statements").innerHTML = '<div class="muted">Screener.in audited statement tables unavailable for this symbol.</div>';
      return;
    }
    $("scr-statements").innerHTML = names.map((name) => {
      const t = tbls[name];
      return `<h3 style="font-size:12.5px;color:var(--gold);margin:12px 0 6px;text-transform:uppercase;letter-spacing:0.45px;">${name}</h3>
        <div class="tbl-wrap" style="max-height:230px;"><table class="data-tbl">
          <thead><tr>${t.headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
          <tbody>${t.rows.map((r) => `<tr>${r.map((c, idx) => `<td class="${idx > 0 ? "mono" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody>
        </table></div>`;
    }).join("");
  }

  // ================= TAB 9: RSK QUANT RISK & DUPONT =================
  async function runRisk() {
    $("rsk-engine-badge").textContent = "Computing...";
    const d = await safeFetchJSON(`/api/risk/${encodeURIComponent(state.symbol)}`, "rsk", 28000);
    if (d.__aborted) return;
    if (d.__httpError || d.error || !d.metrics) {
      $("rsk-engine-badge").textContent = "Feed Error";
      $("rsk-kpis").innerHTML = `<div style="grid-column:1/-1;">${errBoxHtml(d.error || `Risk engine data unavailable for ${state.symbol}.`, "document.getElementById('btn-run-rsk').click()")}</div>`;
      return;
    }
    $("rsk-engine-badge").textContent = d.engine;
    const tel = d.telemetry || {};
    $("rsk-meta").textContent = `${tel.cache_hit ? "Cached" : "Live"} • ${d.elapsed_ms} ms`;
    const m = d.metrics;
    $("rsk-kpis").innerHTML = `
      <div class="stat-box"><div class="stat-lbl">95% / 99% Hist VaR</div><div class="stat-val mono dn">${m.var_95_pct}% / ${m.var_99_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">CF-VaR 95% / CVaR 95%</div><div class="stat-val mono dn">${m.cf_var_95_pct}% / ${m.cvar_95_pct}%</div></div>
      <div class="stat-box"><div class="stat-lbl">Ulcer / Max DD / Calmar</div><div class="stat-val mono">${m.ulcer_index} / <span class="dn">${m.max_drawdown_pct}%</span>${m.calmar != null ? ` / ${m.calmar}` : ""}</div></div>
      <div class="stat-box"><div class="stat-lbl">Beta / Alpha / R² (NIFTY)</div><div class="stat-val mono">${m.beta_nifty50}x / <span class="${m.alpha_ann_pct >= 0 ? "up" : "dn"}">${m.alpha_ann_pct >= 0 ? "+" : ""}${m.alpha_ann_pct}%</span>${m.r_squared != null ? ` / ${m.r_squared}` : ""}</div></div>
    `;
    Plotly.react("rsk-dd-chart", [{
      type: "scatter", mode: "lines", fill: "tozeroy",
      x: d.drawdown_curve.dates, y: d.drawdown_curve.values,
      line: { color: "#c9443e", width: 1.8 }, fillcolor: "rgba(201,68,62,0.22)",
    }], { ...plotlyDark, yaxis: { ...plotlyDark.yaxis, title: "Drawdown %" } }, plotlyCfg);

    const dp = d.dupont || {};
    $("rsk-dupont-box").innerHTML = `
      <div class="grid-2" style="margin-top:8px;">
        <div class="stat-box"><div class="stat-lbl">1. Tax Burden (NI/PBT)</div><div class="stat-val mono">${dp.tax_burden ?? "N/A"}</div></div>
        <div class="stat-box"><div class="stat-lbl">2. Interest Burden (PBT/EBIT)</div><div class="stat-val mono">${dp.interest_burden ?? "N/A"}</div></div>
        <div class="stat-box"><div class="stat-lbl">3. Operating Margin (EBIT/Sales)</div><div class="stat-val mono">${dp.ebit_margin ?? "N/A"}</div></div>
        <div class="stat-box"><div class="stat-lbl">4. Asset Turnover (Sales/Assets)</div><div class="stat-val mono">${dp.asset_turnover ?? "N/A"}x</div></div>
        <div class="stat-box"><div class="stat-lbl">5. Equity Multiplier (Assets/Eq)</div><div class="stat-val mono">${dp.equity_multiplier ?? "N/A"}x</div></div>
        <div class="stat-box green-top"><div class="stat-lbl">5-Stage DuPont ROE / Reported</div><div class="stat-val mono up">${dp.computed_roe_pct != null ? dp.computed_roe_pct + "%" : "N/A"} / ${dp.reported_roe_pct != null ? dp.reported_roe_pct + "%" : "N/A"}</div></div>
      </div>
      <div class="mono dim" style="font-size:11px;margin-top:6px;">Upside Capture: <b>${m.upside_capture_pct}%</b> | Downside: <b>${m.downside_capture_pct}%</b> | Sharpe: <b>${m.sharpe}</b> | Sortino: <b>${m.sortino}</b></div>
    `;

    $("rsk-stress-tbody").innerHTML = (d.stress_tests || []).map((s) => `<tr><td>${s.scenario}</td><td class="mono dn" style="text-align:right;font-weight:700;">${s.shock_pct}%</td></tr>`).join("");
    $("rsk-dd-tbody").innerHTML = (d.top5_drawdowns || []).map((x) => `<tr><td class="mono">${x.peak_date}</td><td class="mono">${x.trough_date}</td><td class="mono">${x.recovery_date}</td><td class="mono dn">${x.depth_pct}%</td><td class="mono">${x.duration_days}d</td></tr>`).join("");
  }

  // ================= TAB 10: POR PORTFOLIO OPTIMIZER =================
  async function runPortfolio() {
    const tickers = $("por-tickers").value;
    const cap = $("por-cap").value;
    const capW = $("por-cap-w").value;
    const trials = $("por-trials").value;
    const tx = $("por-tx").value;
    $("por-strat-cards").innerHTML = '<div class="muted">Running Markowitz &amp; ERC Risk Parity optimization...</div>';
    const d = await safeFetchJSON(`/api/portfolio?tickers=${encodeURIComponent(tickers)}&capital=${cap}&max_weight=${capW}&n_trials=${trials}&tx_bps=${tx}`, "por", 32000);
    if (d.__aborted) return;
    if (d.__httpError || d.error || !d.strategies) {
      $("por-strat-cards").innerHTML = `<div style="grid-column:1/-1;">${errBoxHtml(d.error || "Portfolio optimization unavailable.", "document.getElementById('btn-run-por').click()")}</div>`;
      return;
    }
    if ($("por-meta")) $("por-meta").textContent = `${d.engine || "Markowitz"} • ${d.elapsed_ms || 0} ms`;
    $("por-strat-cards").innerHTML = Object.entries(d.strategies).map(([name, st]) => `
      <div class="stat-box ${name === "Max Sharpe" ? "green-top" : ""}">
        <div class="stat-lbl">${name}</div>
        <div class="stat-val mono up">${st.expected_return_pct}% <span class="dim" style="font-size:11px;">ret</span></div>
        <div class="mono muted" style="font-size:11px;">Vol: ${st.annual_vol_pct}% • Sharpe: <b class="gold">${st.sharpe}</b></div>
      </div>
    `).join("");

    const colors = { "Max Sharpe": "#ebc984", "Min Variance": "#38b876", "Risk Parity": "#c9443e", "Equal Weight": "#8c7a5b" };
    Plotly.react("por-bt-chart", Object.entries(d.backtest.curves).map(([name, vals]) => ({
      type: "scatter", mode: "lines", name, x: d.backtest.dates, y: vals,
      fill: name === "Max Sharpe" ? "tozeroy" : "none",
      fillcolor: "rgba(212,175,104,0.12)",
      line: { color: colors[name], width: name === "Max Sharpe" ? 2.4 : 1.7 },
    })), { ...plotlyDark, yaxis: { ...plotlyDark.yaxis, title: "Equity (₹)" } }, plotlyCfg);

    Plotly.react("por-corr-chart", [{
      type: "heatmap", x: d.correlation.symbols, y: d.correlation.symbols, z: d.correlation.matrix,
      colorscale: "RdBu", zmin: -1, zmax: 1,
    }], { ...plotlyDark, margin: { l: 75, r: 16, t: 10, b: 55 } }, plotlyCfg);

    $("por-cash-summary").textContent = `Deployed: ${fmtINR(d.summary_cash.deployed_inr)} | Est. Tx: ${fmtINR(d.summary_cash.est_tx_cost_inr)} | Cash Left: ${fmtINR(d.summary_cash.residual_cash_inr)}`;
    $("por-tickets-tbody").innerHTML = (d.order_tickets || []).map((t) => `
      <tr>
        <td><span class="clickable-sym" onclick="loadSymbol('${t.symbol}')">${t.symbol}</span></td>
        <td><div class="score-cell"><div class="score-track"><div class="score-fill high" style="width:${Math.min(100, t.weight_pct * 2.5)}%"></div></div><span class="mono">${t.weight_pct}%</span></div></td>
        <td class="mono">${fmtINR(t.ltp)}</td>
        <td class="mono gold" style="font-weight:700;">${t.shares}</td>
        <td class="mono">${fmtINR(t.allocation_inr)}</td>
        <td class="mono muted">${fmtINR(t.est_tx_cost_inr)}</td>
      </tr>
    `).join("");
  }

  
  // ================= TAB 11: DEDICATED 218 NSE F&O DESK =================
  async function runFnODesk(refreshLots = false) {
    const mode = state.fnoMode || "intraday";
    $("fno-tbody").innerHTML = '<tr><td colspan="14" class="muted">Scanning all 218 NSE F&amp;O stocks via C++17 OpenMP engine...</td></tr>';
    try {
      const d = await safeFetchJSON(`/api/fno/scan?mode=${encodeURIComponent(mode)}&refresh_lots=${refreshLots}`, "fno", 32000);
      if (d.__aborted) return;
      if (d.__httpError || d.error) {
        $("fno-tbody").innerHTML = `<tr><td colspan="14">${errBoxHtml(d.error || "F&O scan failed.", "document.getElementById('btn-run-fno').click()")}</td></tr>`;
        return;
      }
      state.fnoData = d;
      $("fno-meta").textContent = `${d.source} • ${d.cpp_engine} • Total ${d.elapsed_ms} ms`;

      const s = d.summary || {};
      const regCls = (s.market_regime || "").includes("RISK-ON") ? "up" : (s.market_regime || "").includes("DEFENSIVE") ? "dn" : "";
      $("fno-kpis").innerHTML = `
        <div class="stat-box accent-top">
          <div class="stat-lbl">F&amp;O Breadth &amp; Regime</div>
          <div class="stat-val ${regCls}" style="font-size:13.5px;">${s.market_regime || "--"}</div>
          <div class="stat-sub mono"><span class="up">▲ ${s.advances ?? 0}</span> / <span class="dn">▼ ${s.declines ?? 0}</span> (${s.breadth_pct ?? 50}% Adv)</div>
        </div>
        <div class="stat-box green-top">
          <div class="stat-lbl">#1 F&amp;O Conviction</div>
          <div class="stat-val mono"><span class="clickable-sym" onclick="loadSymbol('${s.top_symbol || ""}')">${s.top_symbol || "--"}</span> <span class="up" style="font-size:13px;">${s.top_score || 0}</span></div>
          <div class="stat-sub">Click any symbol to open Live Chart</div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">C++17 OpenMP Compute</div>
          <div class="stat-val mono gold">${d.cpp_compute_ms ?? 0} ms</div>
          <div class="stat-sub">${d.cpp_enabled ? "Native C++17 SIMD Active" : "Vectorized NumPy Fallback"}</div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">Universe Coverage</div>
          <div class="stat-val mono">${d.total_fno || 218} <span class="dim" style="font-size:11px;">F&amp;O</span></div>
          <div class="stat-sub"><span class="up">${d.live_count ?? 0} Live</span> • ${d.standby_count ?? 0} Standby</div>
        </div>
      `;
      renderFnOTable();
    } catch (err) {
      $("fno-tbody").innerHTML = `<tr><td colspan="14" class="dn">F&amp;O scan failed: ${err.message}</td></tr>`;
    }
  }

  function renderFnOTable() {
    if (!state.fnoData || !state.fnoData.stocks) return;
    const flt = state.fnoFilter || "ALL";
    const q = ($("fno-filter-txt").value || "").trim().toUpperCase();
    let rows = state.fnoData.stocks;
    if (flt === "LIVE") rows = rows.filter((r) => r.status === "LIVE");
    else if (flt === "BUY") rows = rows.filter((r) => r.side === "BUY");
    else if (flt === "SELL") rows = rows.filter((r) => r.side === "SELL");
    else if (flt === "HIGH") rows = rows.filter((r) => r.score >= 75);
    if (q) rows = rows.filter((r) => r.symbol.includes(q));

    if (!rows.length) {
      $("fno-tbody").innerHTML = '<tr><td colspan="14" class="muted">No F&amp;O stocks match the active filter.</td></tr>';
      return;
    }

    $("fno-tbody").innerHTML = rows.map((r, idx) => {
      const isLive = r.status === "LIVE";
      const chgCls = r.pchange >= 0 ? "up" : "dn";
      const sigBadge = r.side === "BUY" ? "badge-green" : (r.side === "SELL" ? "badge-red" : "badge-blue");
      const feedBadge = isLive ? '<span class="badge badge-green">LIVE</span>' : '<span class="badge badge-amber">STANDBY</span>';
      const levels = isLive && r.entry != null ? `${r.entry} / <span class="up">${r.target_1}</span> / <span class="dn">${r.stop_loss}</span>` : "--";
      return `
        <tr>
          <td class="mono muted">${idx + 1}</td>
          <td class="mono"><span class="clickable-sym" onclick="loadSymbol('${r.symbol}')">${r.symbol}</span></td>
          <td class="mono muted">${r.lot_size || 1}</td>
          <td><span class="badge ${sigBadge}">${r.signal}</span></td>
          <td class="mono">${isLive && r.ltp != null ? "₹" + Number(r.ltp).toFixed(2) : "--"}</td>
          <td class="mono ${chgCls}">${isLive ? (r.pchange >= 0 ? "+" : "") + Number(r.pchange).toFixed(2) + "%" : "--"}</td>
          <td class="mono gold"><b>${isLive ? r.score : "--"}</b></td>
          <td class="mono" style="font-size:11px;">${levels}</td>
          <td class="mono">${isLive ? r.rr_ratio + "x" : "--"}</td>
          <td class="mono">${isLive ? (r.stat_arb_z >= 0 ? "+" : "") + r.stat_arb_z : "--"}</td>
          <td class="mono">${isLive ? r.est_vol_pct + "%" : "--"}</td>
          <td class="mono muted">${isLive ? r.impact_bps + " bps" : "--"}</td>
          <td class="mono">${isLive ? "₹" + r.value_cr + " Cr" : "--"}</td>
          <td>${feedBadge}</td>
        </tr>
      `;
    }).join("");
  }

  async function runFnOPairs() {
    const card = $("fno-pairs-card");
    card.style.display = "block";
    $("fno-pairs-tbody").innerHTML = '<tr><td colspan="8" class="muted">Running C++17 1D Kalman Filter &amp; Engle-Granger ADF across NSE F&amp;O sector pairs...</td></tr>';
    try {
      const d = await safeFetchJSON("/api/quant/pairs?max_pairs=12", "fno_pairs", 32000);
      if (d.__aborted) return;
      if (d.__httpError || d.error) { $("fno-pairs-tbody").innerHTML = `<tr><td colspan="8">${errBoxHtml(d.error, "document.getElementById('btn-fno-pairs').click()")}</td></tr>`; return; }
      $("fno-pairs-meta").textContent = `${d.count || 0} Pairs • ${d.elapsed_ms || 0} ms`;
      if (!d.pairs || !d.pairs.length) {
        $("fno-pairs-tbody").innerHTML = '<tr><td colspan="8" class="muted">Historical pair feeds unavailable right now.</td></tr>';
        return;
      }
      $("fno-pairs-tbody").innerHTML = d.pairs.map((p) => {
        const zCls = Math.abs(p.z_score) >= 1.8 ? "gold" : "muted";
        const cointBadge = p.cointegrated ? '<span class="badge badge-green">YES (95%)</span>' : '<span class="badge badge-amber">NO</span>';
        return `
          <tr>
            <td class="mono"><b>${p.pair}</b></td>
            <td class="muted">${p.sector}</td>
            <td class="mono">${p.signal}</td>
            <td class="mono ${zCls}">${p.z_score >= 0 ? "+" : ""}${p.z_score}</td>
            <td class="mono">${p.beta}</td>
            <td class="mono">${p.adf_t}</td>
            <td>${cointBadge}</td>
            <td class="mono muted" style="font-size:10px;">${p.engine}</td>
          </tr>
        `;
      }).join("");
    } catch (err) {
      $("fno-pairs-tbody").innerHTML = `<tr><td colspan="8" class="dn">Pair scan error: ${err.message}</td></tr>`;
    }
  }

  // ================= NAVIGATION & UTILITIES =================
  function closeMobileDrawer() {
    const sh = $("workspace-shell");
    const bd = $("mobile-nav-backdrop");
    if (sh) sh.classList.remove("mobile-nav-open");
    if (bd) bd.classList.remove("open");
  }

  window.switchTab = function (tabId) {
    state.activeTab = tabId;
    closeMobileDrawer();
    let activeBtn = null;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const isAct = b.dataset.tab === tabId;
      b.classList.toggle("active", isAct);
      if (isAct) activeBtn = b;
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabId}`));
    if (activeBtn && typeof activeBtn.scrollIntoView === "function") {
      try { activeBtn.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" }); } catch (_) {}
    }

    if (tabId === "term") {
      if (!state.termData) loadTerminal(false);
      else resizeVisibleCharts();
    }
    if (tabId === "ai") runAI();
    if (tabId === "adv") runAdvisory();
    if (tabId === "xai") {
      if (state.termData && state.termData.ml_xai) {
        renderXAI(state.termData.ml_xai);
        resizeVisibleCharts();
      } else {
        loadTerminal(false).then(() => resizeVisibleCharts());
      }
    }
    if (tabId === "mc") runMC();
    if (tabId === "blk") runScreener();
    if (tabId === "nlp") runNLP();
    if (tabId === "scr") runFundamentals();
    if (tabId === "rsk") runRisk();
    if (tabId === "por") runPortfolio();
    if (tabId === "fno") runFnODesk(false);
    resizeVisibleCharts();
  };

  window.loadSymbol = function (sym) {
    const clean = String(sym || "").trim().toUpperCase();
    if (!clean) return;
    state.symbol = clean;
    state.lastLtp = null;
    $("global-search").value = clean;
    $("sym-company").textContent = "";
    $("search-dropdown").classList.remove("open");
    switchTab("term");
    loadTerminal(false);
    connectWebSocket(clean);
  };

  window.openSymbolInTab = function (sym, tabId) {
    const clean = String(sym || "").trim().toUpperCase();
    if (!clean) return;
    state.symbol = clean;
    state.lastLtp = null;
    $("global-search").value = clean;
    connectWebSocket(clean);
    switchTab(tabId);
  };

  window.exportTermTelemetry = function () {
    if (!state.termData) return;
    downloadBlob(JSON.stringify(state.termData, null, 2), `QuantShelby_${state.symbol}_telemetry.json`, "application/json");
  };

  function checkPriceAlerts(sym, ltp) {
    state.alerts.forEach((a) => {
      if (a.symbol === sym && !a.triggered) {
        if ((a.cond === "above" && ltp >= a.price) || (a.cond === "below" && ltp <= a.price)) {
          a.triggered = true;
          localStorage.setItem("qs_alerts", JSON.stringify(state.alerts));
          showToast(`ALERT: ${sym} reached ₹${ltp} (${a.cond} ₹${a.price})`, "warn");
        }
      }
    });
  }

  function openModal(title, bodyHtml) {
    $("modal-title").textContent = title;
    $("modal-body").innerHTML = bodyHtml;
    $("util-modal").classList.add("open");
  }

  function handleSideNav(key) {
    document.querySelectorAll(".side-item").forEach((b) => b.classList.toggle("active", b.dataset.side === key));
    if (key === "dashboard") return switchTab("term");
    if (key === "alpha") return switchTab("ai");
    if (key === "risk") return switchTab("rsk");
    if (key === "portfolio") return switchTab("por");
    if (key === "tools") return switchTab("blk");
    if (key === "watchlist") {
      openModal("NSE Market Watchlist", `
        <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
          ${state.watchlist.map((s) => `<button class="btn-ghost" onclick="loadSymbol('${s}');document.getElementById('util-modal').classList.remove('open');">${s}</button>`).join("")}
        </div>
        <p class="dim">Use "+ Watchlist" on any stock in Tab 1 to pin symbols locally.</p>
      `);
    } else if (key === "alerts") {
      openModal("Local Price Alerts", `
        <div class="ctrl-bar">
          <input id="al-sym" type="text" value="${state.symbol}" style="width:110px;" />
          <select id="al-cond"><option value="above">Above ₹</option><option value="below">Below ₹</option></select>
          <input id="al-px" type="number" placeholder="Price" style="width:100px;" />
          <button class="btn-primary" id="al-add">Add Alert</button>
        </div>
        <div id="al-list">${state.alerts.map((a) => `<div class="mono" style="padding:6px 0;border-bottom:1px solid var(--border);">${a.symbol} ${a.cond} ₹${a.price} ${a.triggered ? "(TRIGGERED)" : ""}</div>`).join("") || '<div class="muted">No active alerts.</div>'}</div>
      `);
      $("al-add").onclick = () => {
        const px = Number($("al-px").value);
        if (px > 0) {
          state.alerts.push({ symbol: $("al-sym").value.toUpperCase(), cond: $("al-cond").value, price: px, triggered: false });
          localStorage.setItem("qs_alerts", JSON.stringify(state.alerts));
          updateSidebarBadges();
          showToast(`Alert saved for ${$("al-sym").value.toUpperCase()}`, "ok");
          handleSideNav("alerts");
        }
      };
    } else if (key === "settings") {
      openModal("Terminal Settings", `
        <p class="muted" style="margin-bottom:10px;">Configure stale-price warning threshold and inspect runtime safety locks.</p>
        <div class="ctrl-bar">
          <label>Stale Threshold (sec): <input id="set-stale" type="number" value="${state.settings.staleSec}" min="5" max="300" /></label>
          <button class="btn-primary" id="set-save">Save</button>
        </div>
        <div class="stat-box"><div class="stat-lbl">Security &amp; Execution Policy</div><div class="muted" style="margin-top:4px;">Live broker order execution is permanently disabled. No API keys are hardcoded. All latency values are measured live.</div></div>
      `);
      $("set-save").onclick = () => {
        state.settings.staleSec = Number($("set-stale").value || 30);
        localStorage.setItem("qs_settings", JSON.stringify(state.settings));
        $("util-modal").classList.remove("open");
        showToast("Settings updated", "ok");
      };
    }
  }

  async function loadExtrasAsync(sym) {
    try {
      const ex = await fetch(`/api/extras/${encodeURIComponent(sym)}`).then((r) => r.json());
      if (sym !== state.symbol) return;
      renderDepth(ex.depth);
      if (ex.depth && ex.depth.delivery_pct != null) $("k-deliv").textContent = `${fmtNum(ex.depth.delivery_pct, 1)}%`;
      if (ex.depth && ex.depth.buy_flow_pct != null) $("k-flow").textContent = `${ex.depth.buy_flow_pct}% Buy`;
      renderOptionChain(ex.option_chain);
    } catch (_) {
      renderDepth(null);
      renderOptionChain(null);
    }
  }

  // ================= CUSTOM INSTANT NSE SEARCH DROPDOWN =================
  function filterDirectory(raw) {
    const q = String(raw || "").trim().toUpperCase();
    const dir = state.tickerDirectory;
    if (!q) return dir.slice(0, 10);
    const exact = [], starts = [], contains = [];
    for (const item of dir) {
      const s = item.symbol;
      const n = (item.name || "").toUpperCase();
      if (s === q) exact.push(item);
      else if (s.startsWith(q)) starts.push(item);
      else if (s.includes(q) || n.includes(q)) contains.push(item);
      if (exact.length + starts.length + contains.length >= 24) break;
    }
    return [...exact, ...starts, ...contains].slice(0, 10);
  }

  function renderSearchDropdown(matches) {
    const dd = $("search-dropdown");
    state.searchMatches = matches;
    state.searchIndex = matches.length ? 0 : -1;
    if (!matches.length) {
      dd.classList.remove("open");
      dd.innerHTML = "";
      return;
    }
    dd.innerHTML = matches.map((m, idx) => `
      <div class="search-item ${idx === 0 ? "active" : ""}" data-sym="${m.symbol}">
        <div style="min-width:0;">
          <div class="search-item-sym">${m.symbol}</div>
          <div class="search-item-name">${m.name}</div>
        </div>
        <span class="search-item-ex">NSE</span>
      </div>
    `).join("");
    dd.classList.add("open");
    dd.querySelectorAll(".search-item").forEach((el) => {
      el.onmousedown = (e) => {
        e.preventDefault();
        dd.classList.remove("open");
        loadSymbol(el.dataset.sym);
      };
    });
  }

  function resolveAndLoadSearch() {
    const raw = $("global-search").value.trim().toUpperCase();
    if (!raw) return;
    const dd = $("search-dropdown");
    dd.classList.remove("open");
    if (state.searchMatches.length && state.searchIndex >= 0 && state.searchMatches[state.searchIndex]) {
      return loadSymbol(state.searchMatches[state.searchIndex].symbol);
    }
    const matches = filterDirectory(raw);
    if (matches.length) return loadSymbol(matches[0].symbol);
    loadSymbol(raw);
  }

  // ================= EVENT BINDINGS =================
  $("btn-toggle-sidebar").onclick = () => {
    const sh = $("workspace-shell");
    const bd = $("mobile-nav-backdrop");
    if (window.innerWidth <= 820) {
      const opening = !sh.classList.contains("mobile-nav-open");
      sh.classList.toggle("mobile-nav-open", opening);
      if (bd) bd.classList.toggle("open", opening);
    } else {
      sh.classList.toggle("sidebar-collapsed");
      setTimeout(() => resizeVisibleCharts(), 140);
    }
  };
  if ($("mobile-nav-backdrop")) {
    $("mobile-nav-backdrop").onclick = closeMobileDrawer;
  }
  let _resizeTimer = null;
  window.addEventListener("resize", () => {
    if (window.innerWidth > 820) closeMobileDrawer();
    clearTimeout(_resizeTimer);
    _resizeTimer = setTimeout(() => resizeVisibleCharts(), 150);
  });
  window.addEventListener("orientationchange", () => setTimeout(() => resizeVisibleCharts(), 220));
  document.querySelectorAll(".tab-btn").forEach((b) => (b.onclick = () => switchTab(b.dataset.tab)));
  document.querySelectorAll(".side-item").forEach((b) => (b.onclick = () => handleSideNav(b.dataset.side)));
  $("modal-close").onclick = () => $("util-modal").classList.remove("open");
  $("btn-settings").onclick = () => handleSideNav("settings");
  $("search-go").onclick = resolveAndLoadSearch;
  $("global-search").addEventListener("input", (e) => renderSearchDropdown(filterDirectory(e.target.value)));
  $("global-search").addEventListener("focus", (e) => renderSearchDropdown(filterDirectory(e.target.value)));
  $("global-search").addEventListener("blur", () => setTimeout(() => $("search-dropdown").classList.remove("open"), 150));
  $("global-search").addEventListener("keydown", (e) => {
    const dd = $("search-dropdown");
    const items = dd.querySelectorAll(".search-item");
    if (e.key === "ArrowDown" && items.length) {
      e.preventDefault();
      state.searchIndex = (state.searchIndex + 1) % items.length;
      items.forEach((el, i) => el.classList.toggle("active", i === state.searchIndex));
    } else if (e.key === "ArrowUp" && items.length) {
      e.preventDefault();
      state.searchIndex = (state.searchIndex - 1 + items.length) % items.length;
      items.forEach((el, i) => el.classList.toggle("active", i === state.searchIndex));
    } else if (e.key === "Escape") {
      dd.classList.remove("open");
    } else if (e.key === "Enter") {
      e.preventDefault();
      resolveAndLoadSearch();
    }
  });

  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (e.key === "Escape") {
      $("util-modal").classList.remove("open");
      $("search-dropdown").classList.remove("open");
      closeMobileDrawer();
      return;
    }
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.key === "/") {
      e.preventDefault();
      $("global-search").focus();
      $("global-search").select();
    }
  });

  $("btn-refresh").onclick = () => { _clientCache.clear(); loadMacro(); loadTerminal(true); showToast("Refreshing live NSE feeds..."); };
  $("btn-add-wl").onclick = () => {
    if (!state.watchlist.includes(state.symbol)) {
      state.watchlist.push(state.symbol);
      localStorage.setItem("qs_watchlist", JSON.stringify(state.watchlist));
      updateSidebarBadges();
      showToast(`Added ${state.symbol} to Watchlist`, "ok");
    }
  };
  document.querySelectorAll("#tf-group .tf-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#tf-group .tf-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.period = b.dataset.period;
      loadTerminal(false);
    };
  });
  $("btn-gainers").onclick = () => { state.moversMode = "gainers"; $("btn-gainers").classList.add("active"); $("btn-losers").classList.remove("active"); renderMovers(); };
  $("btn-losers").onclick = () => { state.moversMode = "losers"; $("btn-losers").classList.add("active"); $("btn-gainers").classList.remove("active"); renderMovers(); };

  document.querySelectorAll("#ai-mode-seg .seg-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#ai-mode-seg .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.aiMode = b.dataset.mode;
      runAI();
    };
  });
  document.querySelectorAll("#ai-filter-pills .pill-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#ai-filter-pills .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.aiFilter = b.dataset.filter;
      renderAITable();
    };
  });
  $("ai-filter-txt").addEventListener("input", renderAITable);
  $("btn-run-ai").onclick = runAI;
  $("btn-ai-csv").onclick = () => {
    if (!state.aiData || !state.aiData.picks) return;
    const hdr = "Rank,Symbol,Signal,LTP,pChange,Score,Confidence,Entry,Target1,Target2,StopLoss,RR,Rationale\n";
    const body = state.aiData.picks.map((p, i) => `${i + 1},${p.symbol},${p.signal},${p.ltp},${p.pchange},${p.score},${p.confidence},${p.entry},${p.target_1},${p.target_2},${p.stop_loss},${p.rr_ratio},"${(p.rationale || "").replace(/"/g, "'")}"`).join("\n");
    downloadBlob(hdr + body, `QuantShelby_AlphaDesk_${state.aiMode}.csv`, "text/csv");
  };

  document.querySelectorAll("#blk-regime-pills .pill-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#blk-regime-pills .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.blkRegime = b.dataset.regime;
      renderScreenerTable();
    };
  });
  document.querySelectorAll("#nlp-source-pills .pill-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#nlp-source-pills .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.nlpFilter = b.dataset.src;
      renderNLPTable();
    };
  });

  $("btn-run-adv").onclick = runAdvisory;
  $("btn-dl-md").onclick = () => state.advData && downloadBlob(state.advData.exports.markdown, `QuantShelby_IC_${state.symbol}.md`, "text/markdown");
  $("btn-dl-html").onclick = () => state.advData && downloadBlob(state.advData.exports.html, `QuantShelby_IC_${state.symbol}.html`, "text/html");
  $("btn-dl-json").onclick = () => state.advData && downloadBlob(JSON.stringify(state.advData, null, 2), `QuantShelby_IC_${state.symbol}.json`, "application/json");
  $("btn-run-mc").onclick = runMC;
  $("btn-run-blk").onclick = runScreener;
  $("blk-min-score").oninput = renderScreenerTable;
  $("btn-blk-csv").onclick = () => {
    if (!state.blkData) return;
    const hdr = "Symbol,LTP,pChange,RSI,Regime,VWAP_Spread,Delivery_Pct,RiskReward,SetupScore\n";
    const body = state.blkData.results.map((r) => `${r.symbol},${r.ltp},${r.pchange},${r.rsi_14},${r.regime},${r.vwap_spread_pct},${r.delivery_pct ?? ""},${r.risk_reward},${r.setup_score}`).join("\n");
    downloadBlob(hdr + body, `QuantShelby_Screener_${state.blkData.sector}.csv`, "text/csv");
  };
  $("btn-run-nlp").onclick = runNLP;
  $("btn-run-scr").onclick = runFundamentals;
  $("btn-run-rsk").onclick = runRisk;
  $("btn-run-por").onclick = runPortfolio;

  
  $("ai-universe").onchange = runAI;
  $("ai-topn").onchange = runAI;

  document.querySelectorAll("#fno-mode-seg .seg-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#fno-mode-seg .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.fnoMode = b.dataset.mode;
      runFnODesk(false);
    };
  });
  document.querySelectorAll("#fno-filter-pills .pill-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#fno-filter-pills .pill-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.fnoFilter = b.dataset.filter;
      renderFnOTable();
    };
  });
  $("fno-filter-txt").addEventListener("input", renderFnOTable);
  $("btn-run-fno").onclick = () => runFnODesk(false);
  $("btn-fno-lots").onclick = () => runFnODesk(true);
  $("btn-fno-pairs").onclick = runFnOPairs;
  $("btn-fno-csv").onclick = () => {
    if (!state.fnoData || !state.fnoData.stocks) return;
    const hdr = "Rank,Symbol,LotSize,Status,Signal,LTP,pChange,Score,Entry,Target1,StopLoss,RR,StatArbZ,VolPct,ImpactBps,TurnoverCr\n";
    const body = state.fnoData.stocks.map((r, i) =>
      `${i + 1},${r.symbol},${r.lot_size},${r.status},${r.signal},${r.ltp ?? ""},${r.pchange},${r.score},${r.entry ?? ""},${r.target_1 ?? ""},${r.stop_loss ?? ""},${r.rr_ratio},${r.stat_arb_z},${r.est_vol_pct},${r.impact_bps},${r.value_cr}`
    ).join("\n");
    downloadBlob(hdr + body, `QuantShelby_FnO_218_${state.fnoMode}.csv`, "text/csv");
  };

  // ================= BOOTSTRAP =================
  startClock();
  loadHealthAndTickers();
  loadMacro();
  loadTerminal(false);
  connectWebSocket(state.symbol);
  if ($("blk-sector")) $("blk-sector").onchange = runScreener;
  setInterval(() => { if (!document.hidden) loadMacro(); }, 20000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) loadMacro(); });
})();
