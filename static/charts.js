/* QuantShelby v4.0 — Zero-Dependency Retina HTML5 Canvas Quant Charting Engine
 * Renders candlesticks + EMAs + Volume + RSI + MACD, Fan Cones, Bar/Pareto,
 * Donuts, Scatter/Bubbles, Equity/Drawdown Curves, and Correlation Heatmaps
 * in < 4 ms with interactive hover tooltips and automatic ResizeObserver.
 */
window.QSCharts = (() => {
  const C = {
    bg: "#111216", grid: "#22201b", axis: "#3b3428", txt: "#9b9283",
    gold: "#d4af68", goldHi: "#ebc984", green: "#38b876", red: "#d44c47",
    muted: "#7c7365", blue: "#6ea8fe",
  };
  const _registry = new Map();
  const _ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver((entries) => {
    for (const e of entries) {
      const fn = _registry.get(e.target);
      if (fn && e.contentRect.width > 30 && e.contentRect.height > 30) fn();
    }
  }) : null;

  function setupCanvas(container) {
    const el = typeof container === "string" ? document.getElementById(container) : container;
    if (!el) return null;
    const w = Math.max(240, Math.floor(el.clientWidth || el.parentElement?.clientWidth || 600));
    const h = Math.max(160, Math.floor(el.clientHeight || 260));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    el.style.position = "relative";
    let canvas = el.querySelector("canvas.qs-cv");
    if (!canvas) {
      el.innerHTML = "";
      canvas = document.createElement("canvas");
      canvas.className = "qs-cv";
      canvas.style.width = "100%";
      canvas.style.height = "100%";
      canvas.style.display = "block";
      el.appendChild(canvas);
    }
    let tip = el.querySelector(".qs-tip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "qs-tip";
      el.appendChild(tip);
    }
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);
    return { el, canvas, ctx, tip, w, h };
  }

  function register(container, drawFn) {
    const el = typeof container === "string" ? document.getElementById(container) : container;
    if (!el) return;
    _registry.set(el, drawFn);
    if (_ro) _ro.observe(el);
    drawFn();
  }

  function fmt(v, d = 2) {
    if (v == null || isNaN(v)) return "--";
    return Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function drawEmpty(container, msg) {
    const el = typeof container === "string" ? document.getElementById(container) : container;
    if (!el) return;
    _registry.delete(el);
    el.innerHTML = `<div class="muted" style="padding:20px;font-size:11.5px;">${msg}</div>`;
  }

  // 1. MULTI-PANE CANDLESTICK + EMA 20/50/200 + VOLUME + RSI(14) + MACD
  function drawTerminal(container, ch, sym) {
    if (!ch || !ch.dates || !ch.dates.length) return drawEmpty(container, `No candles for ${sym}`);
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, canvas, tip, w, h } = s;
      const maxBars = w < 620 ? 95 : 185;
      const cut = Math.max(0, ch.dates.length - maxBars);
      const dates = ch.dates.slice(cut);
      const O = ch.open.slice(cut), H = ch.high.slice(cut), L = ch.low.slice(cut), Cl = ch.close.slice(cut);
      const V = (ch.volume || []).slice(cut), E20 = (ch.ema20 || []).slice(cut), E50 = (ch.ema50 || []).slice(cut), E200 = (ch.ema200 || []).slice(cut);
      const RSI = (ch.rsi14 || []).slice(cut), MH = (ch.macd_hist || []).slice(cut);
      const n = dates.length;
      if (!n) return;

      const padL = 10, padR = 60, padT = 22, padB = 22;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const pTop = padT, pH = plotH * 0.58;
      const vTop = pTop + pH + 8, vH = plotH * 0.14;
      const rTop = vTop + vH + 8, rH = plotH * 0.12;
      const mTop = rTop + rH + 8, mH = Math.max(24, plotH - (mTop - padT));

      let pMin = Infinity, pMax = -Infinity;
      for (let i = 0; i < n; i++) {
        if (L[i] != null && L[i] < pMin) pMin = L[i];
        if (H[i] != null && H[i] > pMax) pMax = H[i];
      }
      if (!isFinite(pMin) || pMax <= pMin) { pMin = 0; pMax = 100; }
      const pPad = (pMax - pMin) * 0.06;
      pMin -= pPad; pMax += pPad;

      const xOf = (i) => padL + ((i + 0.5) / n) * plotW;
      const yPrice = (v) => pTop + pH - ((v - pMin) / (pMax - pMin)) * pH;
      const barW = Math.max(1.8, Math.min(9, (plotW / n) * 0.68));

      // Grid + Price Y-axis
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      for (let g = 0; g <= 4; g++) {
        const y = pTop + (pH / 4) * g;
        const val = pMax - ((pMax - pMin) / 4) * g;
        ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = C.txt;
        ctx.fillText(fmt(val, 1), w - padR + 5, y + 3);
      }

      // Legend header
      ctx.font = "10px Inter, sans-serif";
      const leg = [[`${sym}`, C.goldHi], ["EMA20", C.goldHi], ["EMA50", C.red], ["EMA200", C.muted], ["RSI14", C.gold], ["MACD", C.green]];
      let lx = padL + 4;
      for (const [lbl, col] of leg) {
        ctx.fillStyle = col; ctx.fillRect(lx, 7, 8, 3);
        ctx.fillStyle = C.txt; ctx.fillText(lbl, lx + 11, 12);
        lx += ctx.measureText(lbl).width + 22;
      }

      // Candlesticks
      for (let i = 0; i < n; i++) {
        const o = O[i], hi = H[i], lo = L[i], c = Cl[i];
        if (o == null || c == null) continue;
        const up = c >= o;
        const col = up ? C.gold : C.red;
        const x = xOf(i);
        ctx.strokeStyle = col; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, yPrice(hi)); ctx.lineTo(x, yPrice(lo)); ctx.stroke();
        const y1 = yPrice(Math.max(o, c)), y2 = yPrice(Math.min(o, c));
        ctx.fillStyle = up ? "#c89d54" : "#a8332e";
        ctx.fillRect(x - barW / 2, y1, barW, Math.max(1.2, y2 - y1));
      }

      // EMA Lines
      const drawOverlay = (arr, col, lw = 1.3) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
        let started = false;
        for (let i = 0; i < n; i++) {
          if (arr[i] == null) continue;
          const x = xOf(i), y = yPrice(arr[i]);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      };
      drawOverlay(E20, C.goldHi, 1.4);
      drawOverlay(E50, C.red, 1.2);
      drawOverlay(E200, C.muted, 1.1);

      // Volume Pane
      const vMax = Math.max(1, ...V.map((v) => v || 0));
      ctx.fillStyle = C.txt; ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.fillText("VOL", w - padR + 5, vTop + 10);
      for (let i = 0; i < n; i++) {
        if (!V[i]) continue;
        const vh = (V[i] / vMax) * vH;
        ctx.fillStyle = Cl[i] >= (O[i] || Cl[i]) ? "rgba(212,175,104,0.42)" : "rgba(212,76,71,0.42)";
        ctx.fillRect(xOf(i) - barW / 2, vTop + vH - vh, barW, vh);
      }

      // RSI Pane
      ctx.strokeStyle = C.grid;
      ctx.strokeRect(padL, rTop, plotW, rH);
      const yRsi = (v) => rTop + rH - (Math.max(0, Math.min(100, v)) / 100) * rH;
      ctx.setLineDash([3, 3]); ctx.strokeStyle = "rgba(212,175,104,0.28)";
      [30, 70].forEach((lv) => { ctx.beginPath(); ctx.moveTo(padL, yRsi(lv)); ctx.lineTo(w - padR, yRsi(lv)); ctx.stroke(); });
      ctx.setLineDash([]);
      ctx.fillStyle = C.txt; ctx.fillText("RSI", w - padR + 5, rTop + 10);
      ctx.strokeStyle = C.gold; ctx.lineWidth = 1.3; ctx.beginPath();
      let rSt = false;
      for (let i = 0; i < n; i++) {
        if (RSI[i] == null) continue;
        if (!rSt) { ctx.moveTo(xOf(i), yRsi(RSI[i])); rSt = true; } else ctx.lineTo(xOf(i), yRsi(RSI[i]));
      }
      ctx.stroke();

      // MACD Hist Pane
      const mAbs = Math.max(1e-5, ...MH.map((x) => Math.abs(x || 0)));
      const mMid = mTop + mH / 2;
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, mMid); ctx.lineTo(w - padR, mMid); ctx.stroke();
      ctx.fillStyle = C.txt; ctx.fillText("MACD", w - padR + 5, mTop + 10);
      for (let i = 0; i < n; i++) {
        if (MH[i] == null) continue;
        const hh = (MH[i] / mAbs) * (mH * 0.46);
        ctx.fillStyle = MH[i] >= 0 ? "rgba(56,184,118,0.62)" : "rgba(212,76,71,0.62)";
        ctx.fillRect(xOf(i) - barW / 2, hh >= 0 ? mMid - hh : mMid, barW, Math.abs(hh));
      }

      // X-axis Dates
      ctx.fillStyle = C.txt; ctx.font = "9.5px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
      const step = Math.max(1, Math.floor(n / (w < 600 ? 4 : 6)));
      for (let i = 0; i < n; i += step) ctx.fillText(dates[i].slice(5), xOf(i), h - 6);

      // Interactive Hover Tooltip
      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const idx = Math.max(0, Math.min(n - 1, Math.floor(((mx - padL) / plotW) * n)));
        tip.style.display = "block";
        tip.style.left = Math.min(w - 190, Math.max(8, mx + 12)) + "px";
        tip.style.top = "24px";
        tip.innerHTML = `<b class="gold">${dates[idx]}</b><br>O: ${fmt(O[idx])} H: ${fmt(H[idx])}<br>L: ${fmt(L[idx])} <b>C: ${fmt(Cl[idx])}</b><br>RSI: ${fmt(RSI[idx], 1)} | Vol: ${fmt(V[idx], 0)}`;
      };
      canvas.onmouseleave = () => { tip.style.display = "none"; };
    };
    register(container, draw);
  }

  // 2. FAN CONE CHART (ML Forecast Cone & Monte Carlo Fan + TP/SL Barriers)
  function drawFan(container, opts) {
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, canvas, tip, w, h } = s;
      const { labels, histVals = [], p5, p25 = null, p50, p75 = null, p95, tp = null, sl = null } = opts;
      const n = labels.length;
      if (!n) return;
      const all = [...histVals, ...(p5 || []), ...(p95 || []), ...(p50 || []), tp, sl].filter((v) => v != null && isFinite(v));
      let mn = Math.min(...all), mx = Math.max(...all);
      const pad = (mx - mn) * 0.08 || 1;
      mn -= pad; mx += pad;
      const padL = 52, padR = 16, padT = 16, padB = 24;
      const pw = w - padL - padR, ph = h - padT - padB;
      const xOf = (i) => padL + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
      const yOf = (v) => padT + ph - ((v - mn) / (mx - mn)) * ph;

      ctx.font = "10px 'JetBrains Mono', monospace"; ctx.textAlign = "right";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (ph / 4) * g;
        ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = C.txt; ctx.fillText(fmt(mx - ((mx - mn) / 4) * g, 0), padL - 6, y + 3);
      }

      const fillBand = (hiArr, loArr, fillCol) => {
        if (!hiArr || !loArr) return;
        ctx.fillStyle = fillCol; ctx.beginPath();
        let st = false;
        const pts = [];
        for (let i = 0; i < n; i++) {
          if (hiArr[i] != null && loArr[i] != null) pts.push([i, hiArr[i], loArr[i]]);
        }
        if (pts.length < 2) return;
        for (const [i, hi] of pts) {
          if (!st) { ctx.moveTo(xOf(i), yOf(hi)); st = true; } else ctx.lineTo(xOf(i), yOf(hi));
        }
        for (let k = pts.length - 1; k >= 0; k--) ctx.lineTo(xOf(pts[k][0]), yOf(pts[k][2]));
        ctx.closePath(); ctx.fill();
      };
      fillBand(p95, p5, "rgba(212,175,104,0.16)");
      if (p75 && p25) fillBand(p75, p25, "rgba(212,175,104,0.28)");

      const line = (arr, col, lw = 2, dash = []) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath();
        let st = false;
        for (let i = 0; i < n; i++) {
          if (arr[i] == null) continue;
          if (!st) { ctx.moveTo(xOf(i), yOf(arr[i])); st = true; } else ctx.lineTo(xOf(i), yOf(arr[i]));
        }
        ctx.stroke(); ctx.setLineDash([]);
      };
      if (histVals.length) line(histVals, C.txt, 1.8);
      if (p50) line(p50, C.goldHi, 2.3);
      if (tp != null) { line(Array(n).fill(tp), C.green, 1.3, [5, 4]); ctx.fillStyle = C.green; ctx.textAlign = "right"; ctx.fillText(`TP ₹${fmt(tp, 1)}`, w - padR - 4, yOf(tp) - 4); }
      if (sl != null) { line(Array(n).fill(sl), C.red, 1.3, [5, 4]); ctx.fillStyle = C.red; ctx.textAlign = "right"; ctx.fillText(`SL ₹${fmt(sl, 1)}`, w - padR - 4, yOf(sl) - 4); }

      ctx.fillStyle = C.txt; ctx.textAlign = "center";
      const step = Math.max(1, Math.floor(n / 5));
      for (let i = 0; i < n; i += step) ctx.fillText(String(labels[i]), xOf(i), h - 6);

      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const idx = Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - rect.left - padL) / pw) * (n - 1))));
        tip.style.display = "block";
        tip.style.left = Math.min(w - 170, Math.max(8, ev.clientX - rect.left + 10)) + "px";
        tip.style.top = "12px";
        const val = p50[idx] != null ? p50[idx] : histVals[idx];
        tip.innerHTML = `<b class="gold">${labels[idx]}</b><br>Mid: ₹${fmt(val)}${p95[idx] != null ? `<br>95% Band: ₹${fmt(p5[idx], 0)} – ₹${fmt(p95[idx], 0)}` : ""}`;
      };
      canvas.onmouseleave = () => { tip.style.display = "none"; };
    };
    register(container, draw);
  }

  // 3. VERTICAL OR HORIZONTAL BAR CHART (Histograms, Pareto, Z-Scores, Factors)
  function drawBars(container, items, opts = {}) {
    if (!items || !items.length) return drawEmpty(container, "No chart data available.");
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, canvas, tip, w, h } = s;
      const horiz = Boolean(opts.horizontal);
      const vals = items.map((d) => Number(d.value || 0));
      const mn = Math.min(0, ...vals), mx = Math.max(0.01, ...vals);

      if (horiz) {
        const padL = Math.min(115, Math.max(76, w * 0.28)), padR = 46, padT = 10, padB = 22;
        const pw = w - padL - padR, ph = h - padT - padB;
        const rowH = ph / items.length;
        const xOf = (v) => padL + ((v - mn) / (mx - mn)) * pw;
        const x0 = xOf(0);
        ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(x0, padT); ctx.lineTo(x0, h - padB); ctx.stroke();
        ctx.font = "10px 'JetBrains Mono', monospace";
        items.forEach((it, i) => {
          const y = padT + i * rowH + rowH * 0.16;
          const bh = Math.max(6, rowH * 0.68);
          const x1 = xOf(it.value);
          ctx.fillStyle = it.color || (it.value >= 0 ? C.gold : C.red);
          ctx.fillRect(Math.min(x0, x1), y, Math.max(2, Math.abs(x1 - x0)), bh);
          ctx.fillStyle = C.txt; ctx.textAlign = "right";
          ctx.fillText(String(it.label).slice(0, 14), padL - 6, y + bh / 2 + 3);
          ctx.fillStyle = C.goldHi; ctx.textAlign = "left";
          ctx.fillText(it.text || fmt(it.value, 1), Math.max(x0, x1) + 4, y + bh / 2 + 3);
        });
      } else {
        const padL = 44, padR = 12, padT = 14, padB = 34;
        const pw = w - padL - padR, ph = h - padT - padB;
        const bw = Math.max(4, (pw / items.length) * 0.72);
        const yOf = (v) => padT + ph - ((v - mn) / (mx - mn)) * ph;
        const y0 = yOf(0);
        ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(w - padR, y0); ctx.stroke();
        ctx.font = "9.5px 'JetBrains Mono', monospace"; ctx.textAlign = "right";
        for (let g = 0; g <= 3; g++) {
          const y = padT + (ph / 3) * g;
          ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
          ctx.fillStyle = C.txt; ctx.fillText(fmt(mx - ((mx - mn) / 3) * g, 0), padL - 5, y + 3);
        }
        items.forEach((it, i) => {
          const cx = padL + ((i + 0.5) / items.length) * pw;
          const yv = yOf(it.value);
          ctx.fillStyle = it.color || C.gold;
          ctx.fillRect(cx - bw / 2, Math.min(y0, yv), bw, Math.max(2, Math.abs(y0 - yv)));
          if (items.length <= 12 || i % Math.ceil(items.length / 6) === 0) {
            ctx.fillStyle = C.txt; ctx.textAlign = "center";
            ctx.fillText(String(it.label).slice(0, 8), cx, h - 10);
          }
        });
      }
      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const idx = horiz
          ? Math.max(0, Math.min(items.length - 1, Math.floor(((ev.clientY - rect.top - 10) / (h - 32)) * items.length)))
          : Math.max(0, Math.min(items.length - 1, Math.floor(((ev.clientX - rect.left - 44) / (w - 56)) * items.length)));
        const it = items[idx];
        tip.style.display = "block";
        tip.style.left = Math.min(w - 150, Math.max(8, ev.clientX - rect.left + 10)) + "px";
        tip.style.top = "10px";
        tip.innerHTML = `<b class="gold">${it.label}</b><br>${it.text || fmt(it.value, 2)}`;
      };
      canvas.onmouseleave = () => { tip.style.display = "none"; };
    };
    register(container, draw);
  }

  // 4. DONUT CHART (XAI Factor Families & Shareholding)
  function drawDonut(container, slices) {
    if (!slices || !slices.length) return drawEmpty(container, "Distribution unavailable.");
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, w, h } = s;
      const palette = [C.gold, C.green, C.red, "#8c7a5b", "#e2b154", "#6b7280"];
      const tot = slices.reduce((a, b) => a + Math.max(0, b.value), 0) || 1;
      const r = Math.min(w * 0.28, h * 0.38);
      const cx = Math.min(w * 0.34, r + 24), cy = h / 2;
      let ang = -Math.PI / 2;
      slices.forEach((sl, i) => {
        const sweep = (Math.max(0, sl.value) / tot) * Math.PI * 2;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, r, ang, ang + sweep); ctx.closePath();
        ctx.fillStyle = palette[i % palette.length]; ctx.fill();
        ang += sweep;
      });
      ctx.beginPath(); ctx.arc(cx, cy, r * 0.56, 0, Math.PI * 2); ctx.fillStyle = C.bg; ctx.fill();
      ctx.font = "10.5px Inter, sans-serif"; ctx.textAlign = "left";
      const lx = cx + r + 18;
      slices.forEach((sl, i) => {
        const ly = Math.max(20, (h - slices.length * 20) / 2 + i * 20);
        ctx.fillStyle = palette[i % palette.length]; ctx.fillRect(lx, ly - 8, 9, 9);
        ctx.fillStyle = C.txt; ctx.fillText(`${sl.label}: ${fmt((sl.value / tot) * 100, 1)}%`, lx + 14, ly);
      });
    };
    register(container, draw);
  }

  // 5. SCATTER / BUBBLE CHART (Alpha Dispersion & Screener R:R vs Score)
  function drawScatter(container, pts, xTitle = "X", yTitle = "Y") {
    if (!pts || !pts.length) return drawEmpty(container, "No scatter points.");
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, canvas, tip, w, h } = s;
      const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
      let xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
      const xp = (xMax - xMin) * 0.12 || 1, yp = (yMax - yMin) * 0.12 || 5;
      xMin -= xp; xMax += xp; yMin -= yp; yMax += yp;
      const padL = 44, padR = 16, padT = 16, padB = 30;
      const pw = w - padL - padR, ph = h - padT - padB;
      const xOf = (v) => padL + ((v - xMin) / (xMax - xMin)) * pw;
      const yOf = (v) => padT + ph - ((v - yMin) / (yMax - yMin)) * ph;

      ctx.font = "9.5px 'JetBrains Mono', monospace"; ctx.textAlign = "right";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (ph / 4) * g;
        ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = C.txt; ctx.fillText(fmt(yMax - ((yMax - yMin) / 4) * g, 0), padL - 5, y + 3);
      }
      ctx.textAlign = "center"; ctx.fillStyle = C.txt;
      ctx.fillText(xTitle, padL + pw / 2, h - 6);

      const coords = pts.map((p) => ({ ...p, px: xOf(p.x), py: yOf(p.y), r: Math.max(5, Math.min(12, p.size || 7)) }));
      for (const p of coords) {
        ctx.beginPath(); ctx.arc(p.px, p.py, p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.color || C.gold; ctx.globalAlpha = 0.85; ctx.fill(); ctx.globalAlpha = 1;
        ctx.fillStyle = "#ede6d6"; ctx.font = "9px 'JetBrains Mono', monospace";
        ctx.fillText(p.label, p.px, p.py - p.r - 3);
      }
      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
        let best = null, bd = 24;
        for (const p of coords) {
          const d = Math.hypot(mx - p.px, my - p.py);
          if (d < bd) { bd = d; best = p; }
        }
        if (best) {
          tip.style.display = "block";
          tip.style.left = Math.min(w - 160, Math.max(8, best.px + 10)) + "px";
          tip.style.top = Math.max(8, best.py - 28) + "px";
          tip.innerHTML = `<b class="gold">${best.label}</b><br>${xTitle}: ${fmt(best.x)}<br>${yTitle}: ${fmt(best.y)}`;
        } else tip.style.display = "none";
      };
      canvas.onmouseleave = () => { tip.style.display = "none"; };
    };
    register(container, draw);
  }

  // 6. MULTI-LINE CURVE (Drawdown Area & Portfolio Equity Curves)
  function drawLines(container, labels, seriesList, opts = {}) {
    if (!labels || !labels.length || !seriesList || !seriesList.length) return drawEmpty(container, "No series data.");
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, canvas, tip, w, h } = s;
      const n = labels.length;
      const all = seriesList.flatMap((sr) => sr.values).filter((v) => v != null && isFinite(v));
      let mn = Math.min(...all), mx = Math.max(...all);
      const pad = (mx - mn) * 0.08 || 1;
      mn -= pad; mx += pad;
      const padL = 58, padR = 14, padT = 22, padB = 24;
      const pw = w - padL - padR, ph = h - padT - padB;
      const xOf = (i) => padL + (n > 1 ? (i / (n - 1)) * pw : pw / 2);
      const yOf = (v) => padT + ph - ((v - mn) / (mx - mn)) * ph;

      ctx.font = "9.5px 'JetBrains Mono', monospace"; ctx.textAlign = "right";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (ph / 4) * g;
        ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = C.txt; ctx.fillText(fmt(mx - ((mx - mn) / 4) * g, opts.decimals ?? 1), padL - 6, y + 3);
      }

      // Legend
      let lx = padL;
      ctx.font = "10px Inter, sans-serif"; ctx.textAlign = "left";
      for (const sr of seriesList) {
        ctx.fillStyle = sr.color; ctx.fillRect(lx, 7, 10, 3);
        ctx.fillStyle = C.txt; ctx.fillText(sr.name, lx + 14, 12);
        lx += ctx.measureText(sr.name).width + 26;
      }

      for (const sr of seriesList) {
        ctx.strokeStyle = sr.color; ctx.lineWidth = sr.width || 1.8; ctx.beginPath();
        sr.values.forEach((v, i) => { if (i === 0) ctx.moveTo(xOf(i), yOf(v)); else ctx.lineTo(xOf(i), yOf(v)); });
        ctx.stroke();
        if (sr.fill) {
          ctx.lineTo(xOf(n - 1), yOf(opts.zeroFill ? 0 : mn));
          ctx.lineTo(xOf(0), yOf(opts.zeroFill ? 0 : mn));
          ctx.closePath(); ctx.fillStyle = sr.fill; ctx.fill();
        }
      }
      ctx.fillStyle = C.txt; ctx.textAlign = "center"; ctx.font = "9.5px 'JetBrains Mono', monospace";
      const step = Math.max(1, Math.floor(n / 5));
      for (let i = 0; i < n; i += step) ctx.fillText(String(labels[i]).slice(2, 10), xOf(i), h - 6);

      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const idx = Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - rect.left - padL) / pw) * (n - 1))));
        tip.style.display = "block";
        tip.style.left = Math.min(w - 180, Math.max(8, ev.clientX - rect.left + 10)) + "px";
        tip.style.top = "22px";
        tip.innerHTML = `<b class="gold">${labels[idx]}</b><br>` + seriesList.map((sr) => `${sr.name}: ${fmt(sr.values[idx], opts.decimals ?? 1)}`).join("<br>");
      };
      canvas.onmouseleave = () => { tip.style.display = "none"; };
    };
    register(container, draw);
  }

  // 7. CORRELATION HEATMAP (Portfolio)
  function drawHeatmap(container, symbols, matrix) {
    if (!symbols || !symbols.length || !matrix || !matrix.length) return drawEmpty(container, "No correlation matrix.");
    const draw = () => {
      const s = setupCanvas(container);
      if (!s) return;
      const { ctx, w, h } = s;
      const n = symbols.length;
      const padL = 68, padR = 10, padT = 10, padB = 46;
      const cw = (w - padL - padR) / n, ch = (h - padT - padB) / n;
      ctx.font = "9.5px 'JetBrains Mono', monospace";
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          const v = Number(matrix[r][c] || 0);
          const alpha = Math.min(0.88, Math.abs(v) * 0.78 + 0.1);
          ctx.fillStyle = v >= 0 ? `rgba(212,175,104,${alpha})` : `rgba(212,76,71,${alpha})`;
          ctx.fillRect(padL + c * cw + 1, padT + r * ch + 1, cw - 2, ch - 2);
          ctx.fillStyle = "#101114"; ctx.textAlign = "center";
          ctx.fillText(v.toFixed(2), padL + c * cw + cw / 2, padT + r * ch + ch / 2 + 3);
        }
        ctx.fillStyle = C.txt; ctx.textAlign = "right";
        ctx.fillText(symbols[r].slice(0, 9), padL - 6, padT + r * ch + ch / 2 + 3);
      }
      ctx.textAlign = "center";
      for (let c = 0; c < n; c++) ctx.fillText(symbols[c].slice(0, 7), padL + c * cw + cw / 2, h - 14);
    };
    register(container, draw);
  }

  function resizeAllVisible() {
    document.querySelectorAll(".tab-panel.active canvas.qs-cv").forEach((cv) => {
      const fn = _registry.get(cv.parentElement);
      if (fn) fn();
    });
  }

  return { drawTerminal, drawFan, drawBars, drawDonut, drawScatter, drawLines, drawHeatmap, drawEmpty, resizeAllVisible };
})();
