"""Self-contained zero-npm Interactive Visual GUI renderer and static snapshot exporter for ``mlx-gtkv v1.3``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MLX-GTKV v1.3 · SO(4) 4-Bit Rotor KV-Cache Observatory (Apple M4 Pro)</title>
<style>
  :root {
    --bg: #070b14;
    --bg-elev: #0e1525;
    --bg-card: #111a2e;
    --bg-input: #0a101d;
    --border: #1e293b;
    --border-hi: #334155;
    --text: #f1f5f9;
    --text-dim: #94a3b8;
    --text-mute: #64748b;
    --parity: #10b981;
    --ultra: #a78bfa;
    --v12: #38bdf8;
    --full: #ef4444;
    --snap: #f59e0b;
    --snap4: #fb923c;
    --rot: #94a3b8;
    --mono: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", Inter, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: radial-gradient(1200px 600px at 12% -10%, rgba(16,185,129,0.10), transparent 60%),
                radial-gradient(900px 520px at 88% -8%, rgba(167,139,250,0.09), transparent 55%),
                var(--bg);
    color: var(--text);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
  }
  .shell { max-width: 1460px; margin: 0 auto; padding: 20px 24px 48px; }

  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-badge {
    width: 42px; height: 42px; border-radius: 11px;
    background: linear-gradient(135deg, #10b981, #a78bfa);
    display: grid; place-items: center; font-weight: 800; font-size: 15px; color: #041019;
    box-shadow: 0 0 24px rgba(16,185,129,0.35);
  }
  .brand h1 { margin: 0; font-size: 20px; font-weight: 750; letter-spacing: -0.02em; }
  .brand .sub { font-size: 11.5px; color: var(--text-dim); margin-top: 2px; font-family: var(--mono); }
  .hw-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 13px; border-radius: 999px;
    background: rgba(15,23,42,0.85); border: 1px solid var(--border-hi);
    font-size: 11.5px; font-family: var(--mono); color: #cbd5e1;
  }
  .hw-dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--parity);
    box-shadow: 0 0 10px var(--parity);
  }

  /* KPI Strip */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px; margin-top: 16px;
  }
  @media (max-width: 980px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: linear-gradient(180deg, rgba(17,26,46,0.95), rgba(11,17,32,0.95));
    border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi.accent { border-color: rgba(16,185,129,0.45); box-shadow: inset 0 1px 0 rgba(16,185,129,0.22); }
  .kpi.purple { border-color: rgba(167,139,250,0.45); box-shadow: inset 0 1px 0 rgba(167,139,250,0.22); }
  .kpi-label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-dim); font-weight: 600; }
  .kpi-val {
    font-size: 25px; font-weight: 800; letter-spacing: -0.03em; margin-top: 5px;
    font-variant-numeric: tabular-nums;
  }
  .kpi-val .unit { font-size: 13px; font-weight: 600; color: var(--text-dim); margin-left: 3px; }
  .kpi-delta { font-size: 11.5px; color: var(--text-dim); margin-top: 5px; font-family: var(--mono); line-height: 1.4; }
  .kpi-delta .good { color: #34d399; font-weight: 600; }
  .kpi-delta .purp { color: #c4b5fd; font-weight: 600; }

  /* Precision / Capacity Operating-Point Cards */
  .cap-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px; margin-top: 14px;
  }
  @media (max-width: 960px) { .cap-grid { grid-template-columns: 1fr; } }
  .cap-card {
    background: linear-gradient(180deg, rgba(14,21,37,0.95), rgba(9,14,26,0.95));
    border: 1px solid var(--border); border-radius: 12px; padding: 13px 16px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .cap-card.parity { border-color: rgba(16,185,129,0.48); }
  .cap-card.ultra  { border-color: rgba(167,139,250,0.48); }
  .cap-card.base16 { border-color: rgba(56,189,248,0.38); }
  .cap-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .cap-name { font-size: 13.5px; font-weight: 750; }
  .cap-pill {
    font-family: var(--mono); font-size: 10.5px; font-weight: 700; padding: 2px 8px;
    border-radius: 999px; background: #1e293b; color: #e2e8f0;
  }
  .cap-stats {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 4px;
    font-family: var(--mono); font-size: 11px;
  }
  .cap-stats .ck { color: var(--text-mute); font-size: 9.5px; text-transform: uppercase; }
  .cap-stats .cv { font-size: 13.5px; font-weight: 750; color: #f8fafc; margin-top: 2px; }
  .cap-note { font-size: 11px; color: var(--text-dim); line-height: 1.4; }

  /* Tabs & Regime Switcher */
  .tab-bar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    gap: 10px; margin-top: 18px; margin-bottom: 14px;
  }
  .nav-left { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .tabs {
    display: inline-flex; background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: 10px; padding: 4px; gap: 4px;
  }
  .tab-btn {
    border: none; background: transparent; color: var(--text-dim);
    padding: 7px 14px; border-radius: 7px; font-size: 12.5px; font-weight: 650;
    cursor: pointer; transition: all 0.15s ease; display: flex; align-items: center; gap: 7px;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active {
    background: #17243f; color: #f8fafc;
    box-shadow: 0 1px 4px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.06);
  }
  .regime-tabs .tab-btn.active {
    background: linear-gradient(135deg, rgba(16,185,129,0.22), rgba(167,139,250,0.22));
    border: 1px solid rgba(16,185,129,0.4);
  }
  .live-badge {
    font-size: 10px; font-family: var(--mono); padding: 2px 6px; border-radius: 4px;
    background: rgba(16,185,129,0.18); color: #34d399; font-weight: 700;
  }
  .policy-toggles { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pol-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--bg-elev); border: 1px solid var(--border-hi); color: var(--text);
    cursor: pointer; user-select: none;
  }
  .pol-pill.off { opacity: 0.35; }
  .pol-swatch { width: 8px; height: 8px; border-radius: 3px; }

  /* Grid panels */
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  @media (max-width: 1050px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 17px 19px; position: relative;
  }
  .card-head {
    display: flex; align-items: flex-start; justify-content: space-between;
    gap: 12px; margin-bottom: 12px; flex-wrap: wrap;
  }
  .card-title { margin: 0; font-size: 14.5px; font-weight: 700; letter-spacing: -0.01em; }
  .card-sub { font-size: 11.5px; color: var(--text-dim); margin-top: 3px; }
  .seg-ctrl {
    display: inline-flex; background: var(--bg-input); border: 1px solid var(--border);
    border-radius: 8px; padding: 2px; gap: 2px; flex-wrap: wrap;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--text-dim);
    padding: 4px 9px; border-radius: 6px; font-size: 11px; font-weight: 600;
    cursor: pointer; font-family: var(--mono);
  }
  .seg-btn.active { background: #1e293b; color: #f8fafc; }

  .chart-wrap { width: 100%; position: relative; }
  .chart-wrap svg { width: 100%; height: auto; display: block; }

  #tooltip {
    position: fixed; pointer-events: none; z-index: 9999; display: none;
    background: rgba(7, 11, 20, 0.96); border: 1px solid #334155;
    border-radius: 10px; padding: 10px 13px; font-size: 11.5px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.55); max-width: 350px;
    backdrop-filter: blur(8px);
  }
  #tooltip .tt-title { font-weight: 700; margin-bottom: 6px; color: #f8fafc; font-family: var(--mono); }
  #tooltip .tt-row { display: flex; justify-content: space-between; gap: 14px; margin: 3px 0; font-family: var(--mono); font-size: 11px; }

  /* Heatmap */
  .heat-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px; margin-top: 8px;
  }
  @media (max-width: 1180px) { .heat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 680px) { .heat-grid { grid-template-columns: 1fr; } }
  .heat-card {
    background: var(--bg-elev); border: 1px solid var(--border);
    border-radius: 11px; padding: 10px 10px; overflow: hidden;
  }
  .heat-card.gtkv-hi { border-color: rgba(16,185,129,0.60); box-shadow: 0 0 20px rgba(16,185,129,0.12); }
  .heat-card.ultra-hi { border-color: rgba(167,139,250,0.55); box-shadow: 0 0 20px rgba(167,139,250,0.10); }
  .heat-card-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; gap: 6px; }
  .heat-card-name { font-size: 12px; font-weight: 750; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .heat-card-meta { font-family: var(--mono); font-size: 10px; color: var(--text-mute); margin-bottom: 6px; }
  .heat-card-score { font-family: var(--mono); font-size: 11.5px; font-weight: 800; padding: 2px 6px; border-radius: 6px; white-space: nowrap; }
  .heat-table { width: 100%; border-collapse: separate; border-spacing: 2.5px; table-layout: fixed; }
  .heat-table th { font-size: 9.5px; color: var(--text-dim); font-family: var(--mono); font-weight: 600; text-align: center; padding-bottom: 2px; }
  .heat-table th:first-child { width: 34px; }
  .heat-table td.row-lbl { font-size: 9.5px; color: var(--text-dim); font-family: var(--mono); font-weight: 700; text-align: right; padding-right: 4px; white-space: nowrap; }
  .heat-cell {
    text-align: center; font-family: var(--mono); font-size: 9.5px; font-weight: 700;
    border-radius: 5px; padding: 5px 1px; cursor: pointer;
    color: #f8fafc; overflow: hidden; white-space: nowrap;
  }
  .heat-cell:hover { outline: 1px solid #f8fafc; }

  /* X-Ray Panel */
  .xray-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .xray-layout { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; margin-top: 12px; }
  @media (max-width: 1050px) { .xray-layout { grid-template-columns: 1fr; } }
  .file-strip-legend { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; font-size: 11px; color: var(--text-dim); }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-dot { width: 9px; height: 9px; border-radius: 2px; }
  .xray-targets { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
  @media (max-width: 900px) { .xray-targets { grid-template-columns: repeat(2, 1fr); } }
  .target-box {
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 9px; padding: 8px 9px;
    font-size: 10.5px;
  }
  .target-box .td-top { display: flex; justify-content: space-between; font-family: var(--mono); font-weight: 700; margin-bottom: 5px; }
  .mini-bar-row { display: flex; align-items: center; gap: 5px; margin: 3px 0; font-family: var(--mono); font-size: 10px; }
  .mini-bar-lbl { width: 38px; color: var(--text-dim); }
  .mini-bar-track { flex: 1; height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .mini-bar-fill { height: 100%; border-radius: 4px; }
  .mini-bar-num { width: 30px; text-align: right; color: #e2e8f0; }

  /* Live Race Arena */
  .arena-controls {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px; margin-bottom: 16px;
  }
  .form-row { display: grid; grid-template-columns: 1fr 1.1fr 1.1fr 1.6fr auto; gap: 10px; align-items: end; }
  @media (max-width: 1120px) { .form-row { grid-template-columns: 1fr; } }
  .field label { display: block; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-dim); margin-bottom: 5px; font-weight: 600; }
  .field select, .field input {
    width: 100%; background: var(--bg-input); border: 1px solid var(--border-hi);
    color: var(--text); border-radius: 8px; padding: 8px 10px; font-size: 12.5px;
    font-family: var(--sans); outline: none;
  }
  .field select:focus, .field input:focus { border-color: var(--parity); }
  .run-btn {
    background: linear-gradient(135deg, #10b981, #059669);
    color: #03150e; border: none; border-radius: 9px; padding: 9px 20px;
    font-size: 13px; font-weight: 800; cursor: pointer;
    box-shadow: 0 4px 18px rgba(16,185,129,0.35); white-space: nowrap;
  }
  .run-btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .race-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
  @media (max-width: 1050px) { .race-grid { grid-template-columns: 1fr; } }
  .race-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px 18px; display: flex; flex-direction: column; gap: 11px;
  }
  .race-card.winner { border-color: rgba(16,185,129,0.65); box-shadow: 0 0 28px rgba(16,185,129,0.14); }
  .race-hdr { display: flex; justify-content: space-between; align-items: center; }
  .race-title { font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .verdict-badge {
    font-family: var(--mono); font-size: 10.5px; font-weight: 700; padding: 3px 8px;
    border-radius: 6px; background: #1e293b; color: var(--text-dim);
  }
  .verdict-badge.ok { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
  .verdict-badge.miss { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }
  .verdict-badge.running { background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
  .prog-track { width: 100%; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .prog-fill { height: 100%; width: 0%; transition: width 0.2s ease; border-radius: 999px; }
  .race-metrics {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 9px; padding: 8px;
  }
  .rm-cell .rm-k { font-size: 9.5px; color: var(--text-mute); text-transform: uppercase; font-weight: 600; }
  .rm-cell .rm-v { font-family: var(--mono); font-size: 13.5px; font-weight: 700; margin-top: 2px; }
  .answer-box {
    background: var(--bg-input); border: 1px solid var(--border); border-radius: 9px;
    padding: 11px; min-height: 76px; font-family: var(--mono); font-size: 12.5px;
    line-height: 1.5; color: #e2e8f0; white-space: pre-wrap; word-break: break-word;
  }
  .evidence-box {
    background: rgba(15,23,42,0.7); border: 1px dashed var(--border-hi); border-radius: 8px;
    padding: 8px 10px; font-family: var(--mono); font-size: 10.5px; color: var(--text-dim);
  }
  .hidden { display: none !important; }
  .footnote { margin-top: 26px; font-size: 11px; color: var(--text-mute); font-family: var(--mono); text-align: center; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="logo-badge">SO4</div>
      <div>
        <h1>MLX-GTKV v1.3 · SO(4) 4-Bit Rotor &amp; Grassmann-Torque Observatory</h1>
        <div class="sub">Locked 8-Weight GT-KV Law (0 New Weights) · R_64 = L_4 ⊗ L_4 ⊗ L_4 ∈ SO(64) · 83% Obs Skip · 4K → 128K</div>
      </div>
    </div>
    <div class="hw-pill">
      <span class="hw-dot"></span>
      <span id="hwBadgeText">Apple M4 Pro · 24.0 GiB Unified Memory · Qwen3-4B-Instruct-2507-6bit · 576 MiB Parity / 162 MiB Ultra</span>
    </div>
  </header>

  <section class="kpi-grid" id="kpiStrip"></section>
  <section class="cap-grid" id="capacityCards"></section>

  <nav class="tab-bar">
    <div class="nav-left">
      <div class="tabs">
        <button class="tab-btn active" data-tab="bench" onclick="switchTab('bench')">M4 Pro SOTA Benchmarks</button>
        <button class="tab-btn" data-tab="arena" onclick="switchTab('arena')">Race on My M4 Pro <span class="live-badge" id="arenaModeBadge">LIVE SSE</span></button>
      </div>
      <div class="tabs regime-tabs" id="regimeSwitcher">
        <button class="tab-btn active" data-regime="stream" onclick="setRegime('stream')">Regime 1 · Agentic Stream (4K&rarr;128K)</button>
        <button class="tab-btn" data-regime="dense" onclick="setRegime('dense')">Regime 2 · 100%-Unique Dense (16K–32K + KL)</button>
      </div>
    </div>
    <div class="policy-toggles" id="policyToggles"></div>
  </nav>

  <!-- TAB 1: BENCHMARKS -->
  <main id="tab-bench">
    <div class="grid-2">
      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">1. The 24 GB M4 Pro Memory Cliff (4K &rarr; 128K Tokens)</h2>
            <div class="card-sub">Peak Metal Working Set (GB) vs. Context Length · 4D-Ultra holds &lt; 5.0 GB &amp; 162 MiB KV (113.8&times; @ 128K)</div>
          </div>
          <div class="seg-ctrl">
            <button class="seg-btn active" id="memModePeak" onclick="setMemMode('peak')">Peak Metal</button>
            <button class="seg-btn" id="memModeKv" onclick="setMemMode('kv')">KV Only</button>
          </div>
        </div>
        <div class="chart-wrap" id="chartMemory"></div>
      </section>

      <section class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">2. Fused 4-Bit &amp; 16-Bit Throughput Scaling (tok/s)</h2>
            <div class="card-sub">Steady-state Metal decode (mx.quantized_matmul) &amp; rolling chunked prefill speed up to 128K tokens</div>
          </div>
          <div class="seg-ctrl">
            <button class="seg-btn active" id="spdModeDec" onclick="setSpeedMode('decode')">Decode tok/s</button>
            <button class="seg-btn" id="spdModePre" onclick="setSpeedMode('prefill')">Prefill tok/s</button>
          </div>
        </div>
        <div class="chart-wrap" id="chartSpeed"></div>
      </section>
    </div>

    <!-- Panel 3: SO(4) Outlier Smoothing & Teacher-Forced KL Fidelity -->
    <section class="card" style="margin-top: 16px;" id="so4KlPanel">
      <div class="card-head">
        <div>
          <h2 class="card-title">3. SO(4) Isoclinic Clifford Outlier Smoothing &amp; Teacher-Forced Logit KL(Full || Policy)</h2>
          <div class="card-sub">Canonical R_64 = L_4 &otimes; L_4 &otimes; L_4 (zero learned weights) flattens K/V channel spikes before 4-bit packing &amp; lowers next-token KL vs. unrotated 4-bit</div>
        </div>
        <div class="xray-controls">
          <div class="seg-ctrl">
            <button class="seg-btn active" id="so4MetricCrest" onclick="setSo4Metric('crest')">P95 Crest</button>
            <button class="seg-btn" id="so4MetricMse" onclick="setSo4Metric('mse')">MSE Reduction %</button>
            <button class="seg-btn" id="so4MetricKurt" onclick="setSo4Metric('kurt')">Excess Kurtosis</button>
          </div>
          <div class="seg-ctrl">
            <button class="seg-btn active" id="klLen16" onclick="setKlLen('16384')">16K Dense KL</button>
            <button class="seg-btn" id="klLen32" onclick="setKlLen('32768')">32K Dense KL</button>
          </div>
        </div>
      </div>
      <div class="grid-2">
        <div class="chart-wrap" id="chartSo4Smooth"></div>
        <div class="chart-wrap" id="chartKlFidelity"></div>
      </div>
    </section>

    <!-- Panel 4: Dual-Regime Depth x Length Recall Heatmap -->
    <section class="card" style="margin-top: 16px;">
      <div class="card-head">
        <div>
          <h2 class="card-title" id="heatTitle">4. Multi-Depth Recall Heatmap — Regime 1: Agentic Coding Stream (16K &rarr; 128K)</h2>
          <div class="card-sub" id="heatSub">3 contexts &times; 5 depths (10%–90%) = 15 Qs/length · Strict &le; 576.0 MiB KV RAM parity (and 162.0 MiB 4D-Ultra)</div>
        </div>
      </div>
      <div class="heat-grid" id="heatmapContainer"></div>
    </section>

    <!-- Panel 5: Interactive KV Cache X-Ray Map -->
    <section class="card" style="margin-top: 16px;">
      <div class="card-head">
        <div>
          <h2 class="card-title" id="xrayTitle">5. Interactive KV Cache X-Ray Map &amp; 36-Layer Coordinate Allocation</h2>
          <div class="card-sub">Inspect exact retained token density across every source file, target span survival, and non-uniform 36-layer budgets</div>
        </div>
        <div class="xray-controls">
          <div class="seg-ctrl" id="xrayLenCtrl"></div>
          <div class="seg-ctrl" id="xrayPolCtrl">
            <button class="seg-btn active" data-pol="MLX_GTKV_4D_Parity" onclick="setXrayPol('MLX_GTKV_4D_Parity')">4D-Parity</button>
            <button class="seg-btn" data-pol="MLX_GTKV_4D_Ultra" onclick="setXrayPol('MLX_GTKV_4D_Ultra')">4D-Ultra</button>
            <button class="seg-btn" data-pol="MLX_GTKV_v1_2_16bit" onclick="setXrayPol('MLX_GTKV_v1_2_16bit')">v1.2 16b</button>
            <button class="seg-btn" data-pol="Chunked_SnapKV" onclick="setXrayPol('Chunked_SnapKV')">SnapKV</button>
            <button class="seg-btn" data-pol="MLX_RotatingKVCache" onclick="setXrayPol('MLX_RotatingKVCache')">Rotating</button>
          </div>
        </div>
      </div>

      <div class="xray-layout">
        <div>
          <div class="file-strip-legend">
            <span class="leg-item"><span class="leg-dot" style="background:#10b981"></span>Audit / 5-Hop VT Target</span>
            <span class="leg-item"><span class="leg-dot" style="background:#38bdf8"></span>Repo Python (.py)</span>
            <span class="leg-item"><span class="leg-dot" style="background:#a78bfa"></span>Postmortem / Markdown</span>
            <span class="leg-item"><span class="leg-dot" style="background:#334155"></span>Repetitive CI Logs</span>
          </div>
          <div class="chart-wrap" id="xrayFileSvg"></div>
          <div class="xray-targets" id="xrayTargets"></div>
        </div>
        <div>
          <div style="font-size:11.5px; color:var(--text-dim); margin-bottom:8px; font-weight:600;" id="xrayLayerCaption">
            36-Layer Per-Layer KV Budget Allocation
          </div>
          <div class="chart-wrap" id="xrayLayerSvg"></div>
          <div id="xraySummaryNote" style="margin-top:10px; font-size:11px; color:var(--text-dim); font-family:var(--mono); line-height:1.55;"></div>
        </div>
      </div>
    </section>
  </main>

  <!-- TAB 2: LIVE RACE ARENA -->
  <main id="tab-arena" class="hidden">
    <section class="arena-controls">
      <div class="card-head" style="margin-bottom:14px;">
        <div>
          <h2 class="card-title">Live Side-by-Side Generation Race on Apple M4 Pro</h2>
          <div class="card-sub">Race official RotatingKVCache vs. Chunked SnapKV vs. MLX-GTKV v1.3 (4D-Parity or 4D-Ultra) via real-time Metal SSE</div>
        </div>
        <div class="seg-ctrl">
          <button class="seg-btn active" id="srcModePreset" onclick="setRaceSourceMode('preset')">Agentic Stream</button>
          <button class="seg-btn" id="srcModeDense" onclick="setRaceSourceMode('dense')">100%-Unique Dense</button>
          <button class="seg-btn" id="srcModeFolder" onclick="setRaceSourceMode('folder')">Local Subfolder</button>
        </div>
      </div>

      <div class="form-row" id="presetFormRow">
        <div class="field">
          <label>Context Length</label>
          <select id="raceLenSelect" onchange="populatePresetQuestions()">
            <option value="16384" selected>16K Tokens</option>
            <option value="32768">32K Tokens</option>
            <option value="65536">64K Tokens (Stream only)</option>
          </select>
        </div>
        <div class="field">
          <label>MLX-GTKV v1.3 Variant</label>
          <select id="raceGtkvVariant" onchange="renderInitialRaceCards()">
            <option value="MLX_GTKV_4D_Parity" selected>4D-Parity (SO4 4-bit · 14,560 tok / 576 MiB)</option>
            <option value="MLX_GTKV_4D_Ultra">4D-Ultra (SO4 4-bit · 4,096 tok / 162 MiB)</option>
            <option value="MLX_GTKV_v1_2_16bit">v1.2 16-bit (4,096 tok / 576 MiB)</option>
          </select>
        </div>
        <div class="field">
          <label>Preset Depth Question (10%–90%)</label>
          <select id="racePresetQ" onchange="syncCustomQuestionFromPreset()"></select>
        </div>
        <div class="field">
          <label>Audit Question (Editable / Custom)</label>
          <input id="raceQuestionInput" type="text" placeholder="Ask any question..." />
        </div>
        <button class="run-btn" id="runRaceBtn" onclick="startRace()">Run Live Race</button>
      </div>

      <div class="form-row hidden" id="folderFormRow">
        <div class="field">
          <label>Local Subfolder (.py / .md)</label>
          <input id="raceFolderInput" type="text" value="src/platonic_mri" />
        </div>
        <div class="field">
          <label>MLX-GTKV v1.3 Variant</label>
          <select id="raceFolderVariant" onchange="syncVariantFromFolder()">
            <option value="MLX_GTKV_4D_Parity" selected>4D-Parity (SO4 4-bit · 576 MiB)</option>
            <option value="MLX_GTKV_4D_Ultra">4D-Ultra (SO4 4-bit · 162 MiB)</option>
            <option value="MLX_GTKV_v1_2_16bit">v1.2 16-bit (576 MiB)</option>
          </select>
        </div>
        <div class="field">
          <label>Max Context Cap</label>
          <select id="raceFolderMaxTok">
            <option value="16384" selected>16K Tokens</option>
            <option value="32768">32K Tokens</option>
          </select>
        </div>
        <div class="field">
          <label>Custom Codebase Question</label>
          <input id="raceFolderQ" type="text" value="Summarize the core architecture and key classes in this folder." />
        </div>
        <button class="run-btn" id="runFolderRaceBtn" onclick="startRace()">Run Live Race</button>
      </div>

      <div id="arenaExpectedBar" style="margin-top:12px; font-family:var(--mono); font-size:11.5px; color:var(--text-dim);"></div>
    </section>

    <section class="race-grid" id="raceCards"></section>
  </main>

  <footer class="footnote">
    MLX-GTKV v1.3.0 · Locked 8-weight Grassmann-Torque law (SHA-256: 81cc70de0a52217aacbce18f076d79bb9eca470eb780719fba25b07619c715b3) · Canonical SO(4) R_64 Rotor · Zero Retraining · 100% Local Apple Silicon MLX
  </footer>
</div>

<div id="tooltip"></div>

<script>
window.__MLX_GTKV_SNAPSHOT__ = __SNAPSHOT_PAYLOAD__;
const IS_STATIC_SNAPSHOT = window.__MLX_GTKV_SNAPSHOT__ !== null;

const POLICIES = [
  { id: 'Full_KVCache',                      name: 'Full KV (16-bit Oracle)',    short: 'Full KV',        color: '#ef4444', cap: 'Unbounded' },
  { id: 'MLX_RotatingKVCache',               name: 'mlx-lm RotatingKV (16b)',    short: 'Rotating (16b)', color: '#94a3b8', cap: '4,096 / 576M' },
  { id: 'Chunked_SnapKV',                    name: 'Chunked SnapKV (16b)',       short: 'SnapKV (16b)',   color: '#f59e0b', cap: '4,096 / 576M' },
  { id: 'MLX_QuantizedSnapKV_4bit_NoRotor',  name: 'SnapKV 4-bit NoRotor',       short: 'SnapKV 4b NR',   color: '#fb923c', cap: '14,560 / 576M' },
  { id: 'MLX_GTKV_v1_2_16bit',               name: 'MLX-GTKV v1.2 (16b)',        short: 'GT-KV v1.2',     color: '#38bdf8', cap: '4,096 / 576M' },
  { id: 'MLX_GTKV_4D_Ultra',                 name: 'MLX-GTKV 4D-Ultra (SO4 4b)', short: '4D-Ultra (162M)',color: '#a78bfa', cap: '4,096 / 162M' },
  { id: 'MLX_GTKV_4D_Parity',                name: 'MLX-GTKV 4D-Parity (SO4 4b)',short: '4D-Parity (576M)',color:'#10b981', cap: '14,560 / 576M' },
];
const SCALING_LENGTHS = [4096, 8192, 16384, 32768, 65536, 98304, 131072];
const STREAM_LENGTHS  = [16384, 32768, 65536, 98304, 131072];
const DENSE_LENGTHS   = [16384, 32768];
const DEPTHS = ['10%', '30%', '50%', '70%', '90%'];

let DATA = null;
let visiblePolicies = new Set(POLICIES.map(p => p.id));
let activeRegime = 'stream';
let memMode = 'peak';
let speedMode = 'decode';
let so4Metric = 'crest';
let klLen = '16384';
let xrayLen = 65536;
let xrayPol = 'MLX_GTKV_4D_Parity';
let raceSourceMode = 'preset';
let activeRaceAbort = null;

function fmtNum(v, d = 1) { return (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : Number(v).toFixed(d); }
function escHtml(s) { return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function polObj(id) { return POLICIES.find(p => p.id === id) || { id, name: id, short: id, color: '#94a3b8', cap: '' }; }

const tt = document.getElementById('tooltip');
function showTooltip(evt, html) {
  tt.innerHTML = html;
  tt.style.display = 'block';
  const pad = 14;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  const r = tt.getBoundingClientRect();
  if (x + r.width > window.innerWidth - 10) x = evt.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 10) y = evt.clientY - r.height - pad;
  tt.style.left = Math.max(8, x) + 'px';
  tt.style.top = Math.max(8, y) + 'px';
}
function hideTooltip() { tt.style.display = 'none'; }

function switchTab(tab) {
  document.querySelectorAll('.tabs:not(.regime-tabs) .tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.getElementById('tab-bench').classList.toggle('hidden', tab !== 'bench');
  document.getElementById('tab-arena').classList.toggle('hidden', tab !== 'arena');
  document.getElementById('policyToggles').classList.toggle('hidden', tab !== 'bench');
  document.getElementById('regimeSwitcher').classList.toggle('hidden', tab !== 'bench');
}

function setRegime(reg) {
  activeRegime = reg;
  document.querySelectorAll('#regimeSwitcher .tab-btn').forEach(b => b.classList.toggle('active', b.dataset.regime === reg));
  xrayLen = (reg === 'dense') ? 32768 : 65536;
  renderHeaderAndKPIs();
  renderHeatmap();
  renderXrayLenButtons();
  renderXray();
}

function setMemMode(m) {
  memMode = m;
  document.getElementById('memModePeak').classList.toggle('active', m === 'peak');
  document.getElementById('memModeKv').classList.toggle('active', m === 'kv');
  renderMemoryChart();
}
function setSpeedMode(m) {
  speedMode = m;
  document.getElementById('spdModeDec').classList.toggle('active', m === 'decode');
  document.getElementById('spdModePre').classList.toggle('active', m === 'prefill');
  renderSpeedChart();
}
function setSo4Metric(m) {
  so4Metric = m;
  document.getElementById('so4MetricCrest').classList.toggle('active', m === 'crest');
  document.getElementById('so4MetricMse').classList.toggle('active', m === 'mse');
  document.getElementById('so4MetricKurt').classList.toggle('active', m === 'kurt');
  renderSo4SmoothingChart();
}
function setKlLen(L) {
  klLen = String(L);
  document.getElementById('klLen16').classList.toggle('active', klLen === '16384');
  document.getElementById('klLen32').classList.toggle('active', klLen === '32768');
  renderKlChart();
}
function setXrayLen(L) {
  xrayLen = Number(L);
  document.querySelectorAll('#xrayLenCtrl .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.len) === xrayLen));
  renderXray();
}
function setXrayPol(pol) {
  xrayPol = pol;
  document.querySelectorAll('#xrayPolCtrl .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.pol === pol));
  renderXray();
}

function renderPolicyToggles() {
  document.getElementById('policyToggles').innerHTML = POLICIES.map(p => `
    <span class="pol-pill ${visiblePolicies.has(p.id) ? '' : 'off'}" onclick="togglePolicy('${p.id}')">
      <span class="pol-swatch" style="background:${p.color}"></span>${p.short}
    </span>
  `).join('');
}
function togglePolicy(id) {
  if (visiblePolicies.has(id) && visiblePolicies.size > 1) visiblePolicies.delete(id);
  else visiblePolicies.add(id);
  renderPolicyToggles();
  renderMemoryChart();
  renderSpeedChart();
}

function renderHeaderAndKPIs() {
  const hw = DATA.hardware || {};
  document.getElementById('hwBadgeText').textContent =
    `${hw.device_name || 'Apple M4 Pro'} · ${hw.memory_size_gib || 24} GiB Unified Memory · Qwen3-4B-Instruct-2507-6bit · 576 MiB Parity / 162 MiB Ultra`;

  const r1 = (DATA.aggregates && DATA.aggregates.regime1) || {};
  const r2 = (DATA.aggregates && DATA.aggregates.regime2) || {};
  const so4 = (DATA.so4_smoothing_audit && DATA.so4_smoothing_audit.summary) || {};
  const kl16 = (DATA.kl_audit && DATA.kl_audit['16384']) || {};
  const sc = DATA.scaling_runs || {};

  const u128 = sc['131072_MLX_GTKV_4D_Ultra'] || sc['98304_MLX_GTKV_4D_Ultra'] || {};
  const p64 = sc['65536_MLX_GTKV_4D_Parity'] || {};
  const u64 = sc['65536_MLX_GTKV_4D_Ultra'] || {};
  const f64 = sc['65536_Full_KVCache'] || {};

  const accR1Ultra = (r1.MLX_GTKV_4D_Ultra && r1.MLX_GTKV_4D_Ultra.overall_accuracy != null) ? (r1.MLX_GTKV_4D_Ultra.overall_accuracy * 100) : null;
  const accR1Parity = (r1.MLX_GTKV_4D_Parity && r1.MLX_GTKV_4D_Parity.overall_accuracy != null) ? (r1.MLX_GTKV_4D_Parity.overall_accuracy * 100) : null;
  const accR1Rot = (r1.MLX_RotatingKVCache && r1.MLX_RotatingKVCache.overall_accuracy != null) ? (r1.MLX_RotatingKVCache.overall_accuracy * 100) : null;
  const accR1Snap = (r1.Chunked_SnapKV && r1.Chunked_SnapKV.overall_accuracy != null) ? (r1.Chunked_SnapKV.overall_accuracy * 100) : null;

  const accR2Parity = (r2.MLX_GTKV_4D_Parity && r2.MLX_GTKV_4D_Parity.overall_accuracy != null) ? (r2.MLX_GTKV_4D_Parity.overall_accuracy * 100) : null;
  const accR2V12 = (r2.MLX_GTKV_v1_2_16bit && r2.MLX_GTKV_v1_2_16bit.overall_accuracy != null) ? (r2.MLX_GTKV_v1_2_16bit.overall_accuracy * 100) : null;
  const accR2Snap = (r2.Chunked_SnapKV && r2.Chunked_SnapKV.overall_accuracy != null) ? (r2.Chunked_SnapKV.overall_accuracy * 100) : null;
  const accR2Full = (r2.Full_KVCache && r2.Full_KVCache.overall_accuracy != null) ? (r2.Full_KVCache.overall_accuracy * 100) : null;

  const klSo4 = kl16.MLX_GTKV_4D_Parity ? kl16.MLX_GTKV_4D_Parity.kl_full_to_policy : null;
  const klNr  = kl16.MLX_GTKV_4bit_NoRotor_Parity ? kl16.MLX_GTKV_4bit_NoRotor_Parity.kl_full_to_policy : null;

  const kpis = activeRegime === 'stream' ? [
    {
      label: '128K KV Compression (4D-Ultra)',
      val: `113.8<span class="unit">&times;</span>`,
      delta: `<span class="purp">18,432 MiB &rarr; 162.0 MiB</span> · Peak ${fmtNum(u128.peak_metal_gb, 2)} GB (OOM-proof)`,
      cls: 'purple',
    },
    {
      label: 'Regime 1 Recall (16K&rarr;128K, 75 Qs)',
      val: `${fmtNum(Math.max(accR1Ultra||0, accR1Parity||0), 1)}<span class="unit">%</span>`,
      delta: `4D-Ultra <span class="purp">${fmtNum(accR1Ultra,1)}%</span> · 4D-Parity <span class="good">${fmtNum(accR1Parity,1)}%</span> vs Rot ${fmtNum(accR1Rot,1)}% / Snap ${fmtNum(accR1Snap,1)}%`,
      cls: 'accent',
    },
    {
      label: 'SO(4) R_64 4-Bit MSE Drop',
      val: `-${fmtNum(so4.K_mse_reduction_pct, 1)}<span class="unit">% K</span>`,
      delta: `K P95 crest <span class="good">${fmtNum(so4.K_crest_raw_p95,2)}&rarr;${fmtNum(so4.K_crest_so4_p95,2)}</span> · V MSE <span class="good">-${fmtNum(so4.V_mse_reduction_pct,1)}%</span> · 0 weights`,
      cls: 'accent',
    },
    {
      label: '64K Fused 4-Bit Decode Speed',
      val: `${fmtNum(u64.decode_tok_per_sec || p64.decode_tok_per_sec, 1)}<span class="unit">tok/s</span>`,
      delta: f64.decode_tok_per_sec
        ? `<span class="good">${fmtNum((u64.decode_tok_per_sec||45)/f64.decode_tok_per_sec, 2)}&times; faster</span> than Full KV (${fmtNum(f64.decode_tok_per_sec,1)} t/s) · 83–100% obs skip`
        : `Native Metal mx.quantized_matmul (zero KV dequant)`,
      cls: '',
    },
  ] : [
    {
      label: '100%-Unique Dense Recall (16K–32K)',
      val: `${fmtNum(accR2Parity, 1)}<span class="unit">%</span>`,
      delta: `4D-Parity (576M) vs <span class="good">v1.2 16b ${fmtNum(accR2V12,1)}%</span> / Snap16b ${fmtNum(accR2Snap,1)}% (Full ${fmtNum(accR2Full,1)}%)`,
      cls: 'accent',
    },
    {
      label: '576 MiB Parity Token Capacity',
      val: `14,560<span class="unit">slots</span>`,
      delta: `<span class="good">3.55&times; more tokens</span> than 16-bit 4,096 cap in exact 575.9 MiB RAM`,
      cls: 'accent',
    },
    {
      label: '16K Dense KL(Full || Policy) &darr;',
      val: `${fmtNum(klSo4, 4)}`,
      delta: klNr != null
        ? `SO(4) beats unrotated 4-bit (<span class="good">${fmtNum(klNr,4)}</span>, ${fmtNum(100*(1-klSo4/Math.max(klNr,1e-9)),1)}% lower KL)`
        : `Teacher-forced next-token KL on unseen real repo code`,
      cls: 'purple',
    },
    {
      label: 'SO(4) R_64 Outlier Smoothing',
      val: `-${fmtNum(so4.K_mse_reduction_pct, 1)}<span class="unit">% K MSE</span>`,
      delta: `Zero learned weights · SNR K ${fmtNum(so4.K_snr_raw_db,1)}&rarr;<span class="good">${fmtNum(so4.K_snr_so4_db,1)} dB</span> · V ${fmtNum(so4.V_snr_raw_db,1)}&rarr;<span class="good">${fmtNum(so4.V_snr_so4_db,1)} dB</span>`,
      cls: '',
    },
  ];

  document.getElementById('kpiStrip').innerHTML = kpis.map(k => `
    <div class="kpi ${k.cls}">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-delta">${k.delta}</div>
    </div>
  `).join('');

  // Precision / Capacity Operating-Point Cards
  const r1V12 = (r1.MLX_GTKV_v1_2_16bit && r1.MLX_GTKV_v1_2_16bit.overall_accuracy != null) ? (r1.MLX_GTKV_v1_2_16bit.overall_accuracy * 100) : null;
  const r2U = (r2.MLX_GTKV_4D_Ultra && r2.MLX_GTKV_4D_Ultra.overall_accuracy != null) ? (r2.MLX_GTKV_4D_Ultra.overall_accuracy * 100) : null;
  document.getElementById('capacityCards').innerHTML = `
    <div class="cap-card base16">
      <div class="cap-top">
        <div class="cap-name" style="color:var(--v12)">16-Bit Baseline · MLX-GTKV v1.2</div>
        <span class="cap-pill">576.0 MiB · 4,096 tok</span>
      </div>
      <div class="cap-stats">
        <div><div class="ck">Footprint</div><div class="cv">144 KiB/tok</div></div>
        <div><div class="ck">Stream 16K–128K</div><div class="cv">${fmtNum(r1V12,1)}%</div></div>
        <div><div class="ck">Dense 16K–32K</div><div class="cv">${fmtNum(accR2V12,1)}%</div></div>
      </div>
      <div class="cap-note">Exact bfloat16 reference cap (4,096 slots). Suffers 96K–128K focus-drift cliff without v1.3 diffuse lock.</div>
    </div>
    <div class="cap-card parity">
      <div class="cap-top">
        <div class="cap-name" style="color:var(--parity)">SO(4) 4-Bit Parity · MLX-GTKV 4D-Parity</div>
        <span class="cap-pill" style="background:rgba(16,185,129,0.2);color:#34d399">575.9 MiB · 14,560 tok</span>
      </div>
      <div class="cap-stats">
        <div><div class="ck">Capacity Gain</div><div class="cv" style="color:#34d399">3.55&times; slots</div></div>
        <div><div class="ck">Stream 16K–128K</div><div class="cv">${fmtNum(accR1Parity,1)}%</div></div>
        <div><div class="ck">Dense 16K–32K</div><div class="cv" style="color:#34d399">${fmtNum(accR2Parity,1)}%</div></div>
      </div>
      <div class="cap-note">Exact &le; 576 MiB RAM parity (40.5 KiB/tok incl. scales/biases). Holds 88.9% of 16K &amp; 44.4% of 32K unique tokens.</div>
    </div>
    <div class="cap-card ultra">
      <div class="cap-top">
        <div class="cap-name" style="color:var(--ultra)">SO(4) 4-Bit Ultra · MLX-GTKV 4D-Ultra</div>
        <span class="cap-pill" style="background:rgba(167,139,250,0.2);color:#c4b5fd">162.0 MiB · 4,096 tok</span>
      </div>
      <div class="cap-stats">
        <div><div class="ck">128K Ratio</div><div class="cv" style="color:#c4b5fd">113.8&times;</div></div>
        <div><div class="ck">Stream 16K–128K</div><div class="cv" style="color:#c4b5fd">${fmtNum(accR1Ultra,1)}%</div></div>
        <div><div class="ck">Dense 16K–32K</div><div class="cv">${fmtNum(r2U,1)}%</div></div>
      </div>
      <div class="cap-note">Ultra-compact 162 MiB cap (56.9&times; @ 64K, 85.3&times; @ 96K, 113.8&times; @ 128K) at &lt; 5.0 GB total Metal GPU RAM.</div>
    </div>
  `;
}

function renderMemoryChart() {
  const sc = DATA.scaling_runs || {};
  const hw = DATA.hardware || {};
  const safeGb = Number(hw.safe_working_set_82pct_gb || 15.64);
  const W = 620, H = 305, padL = 52, padR = 24, padT = 18, padB = 36;
  const cw = W - padL - padR, ch = H - padT - padB;
  const maxY = memMode === 'peak' ? 24.0 : 20.0;
  const xOf = idx => padL + (idx / (SCALING_LENGTHS.length - 1)) * cw;
  const yOf = val => padT + ch - (Math.min(val, maxY) / maxY) * ch;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  if (memMode === 'peak') {
    const sy = yOf(safeGb);
    svg += `<rect x="${padL}" y="${padT}" width="${cw}" height="${Math.max(0, sy - padT)}" fill="rgba(239,68,68,0.08)"/>`;
    svg += `<line x1="${padL}" y1="${sy}" x2="${padL+cw}" y2="${sy}" stroke="#ef4444" stroke-dasharray="6,4" stroke-width="1.5"/>`;
    svg += `<text x="${padL+8}" y="${sy-6}" fill="#fca5a5" font-size="10" font-family="var(--mono)" font-weight="600">82% M4 Pro Safe Limit (${safeGb.toFixed(1)} GB)</text>`;
  }
  const stepY = memMode === 'peak' ? 6 : 5;
  for (let v = 0; v <= maxY; v += stepY) {
    const y = yOf(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${padL+cw}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${padL-8}" y="${y+4}" fill="#64748b" font-size="10" font-family="var(--mono)" text-anchor="end">${v} GB</text>`;
  }
  SCALING_LENGTHS.forEach((L, i) => {
    const x = xOf(i);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT+ch}" stroke="#141e33" stroke-width="1"/>`;
    svg += `<text x="${x}" y="${padT+ch+19}" fill="#94a3b8" font-size="10.5" font-family="var(--mono)" text-anchor="middle">${L/1024}K</text>`;
  });

  POLICIES.forEach(p => {
    if (!visiblePolicies.has(p.id)) return;
    const pts = [];
    SCALING_LENGTHS.forEach((L, i) => {
      const r = sc[`${L}_${p.id}`];
      if (!r) return;
      if (r.status === 'OK') {
        const val = memMode === 'peak' ? Number(r.peak_metal_gb) : Number(r.kv_cache_gb);
        pts.push({ x: xOf(i), y: yOf(val), val, proj: false });
      } else if (p.id === 'Full_KVCache') {
        const g = r.guard || r;
        const val = memMode === 'peak' ? Number(g.projected_total_gb) : Number(g.projected_kv_gb);
        if (!Number.isNaN(val)) pts.push({ x: xOf(i), y: yOf(val), val, proj: true });
      }
    });
    const solid = pts.filter(pt => !pt.proj);
    const projs = pts.filter(pt => pt.proj);
    const sw = (p.id === 'MLX_GTKV_4D_Parity' || p.id === 'MLX_GTKV_4D_Ultra') ? 3.0 : 1.9;
    if (solid.length >= 2) {
      const d = solid.map((pt, idx) => `${idx?'L':'M'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${p.color}" stroke-width="${sw}" stroke-linecap="round"/>`;
    }
    if (projs.length && solid.length) {
      const chain = [solid[solid.length - 1], ...projs];
      const d = chain.map((pt, idx) => `${idx?'L':'M'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${p.color}" stroke-dasharray="5,4" stroke-width="2.1"/>`;
    }
    pts.forEach(pt => {
      svg += `<circle cx="${pt.x}" cy="${pt.y}" r="${sw > 2.5 ? 4.4 : 3.3}" fill="${pt.proj ? '#070b14' : p.color}" stroke="${pt.proj ? p.color : '#070b14'}" stroke-width="${pt.proj ? 2 : 1.2}"/>`;
    });
  });

  SCALING_LENGTHS.forEach((L, i) => {
    const x = xOf(i), colW = cw / (SCALING_LENGTHS.length - 1);
    svg += `<rect x="${Math.max(padL, x - colW/2)}" y="${padT}" width="${colW}" height="${ch}" fill="transparent" style="cursor:crosshair"
            onmousemove="hoverScaling(event, ${L}, 'mem')" onmouseleave="hideTooltip()"/>`;
  });
  svg += `</svg>`;
  document.getElementById('chartMemory').innerHTML = svg;
}

function renderSpeedChart() {
  const sc = DATA.scaling_runs || {};
  const W = 620, H = 305, padL = 54, padR = 24, padT = 18, padB = 36;
  const cw = W - padL - padR, ch = H - padT - padB;
  const field = speedMode === 'decode' ? 'decode_tok_per_sec' : 'prefill_tok_per_sec';
  const vals = Object.values(sc).filter(r => r && r.status === 'OK' && r[field]).map(r => Number(r[field]));
  const maxRaw = Math.max(...vals, speedMode === 'decode' ? 55 : 650);
  const stepY = speedMode === 'decode' ? 15 : 200;
  const maxY = Math.ceil((maxRaw * 1.12) / stepY) * stepY;
  const xOf = idx => padL + (idx / (SCALING_LENGTHS.length - 1)) * cw;
  const yOf = val => padT + ch - (Math.min(val, maxY) / maxY) * ch;

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let v = 0; v <= maxY; v += stepY) {
    const y = yOf(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${padL+cw}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${padL-8}" y="${y+4}" fill="#64748b" font-size="10" font-family="var(--mono)" text-anchor="end">${v}</text>`;
  }
  SCALING_LENGTHS.forEach((L, i) => {
    const x = xOf(i);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT+ch}" stroke="#141e33" stroke-width="1"/>`;
    svg += `<text x="${x}" y="${padT+ch+19}" fill="#94a3b8" font-size="10.5" font-family="var(--mono)" text-anchor="middle">${L/1024}K</text>`;
  });

  POLICIES.forEach(p => {
    if (!visiblePolicies.has(p.id)) return;
    const pts = [];
    SCALING_LENGTHS.forEach((L, i) => {
      const r = sc[`${L}_${p.id}`];
      if (r && r.status === 'OK' && r[field]) pts.push({ x: xOf(i), y: yOf(Number(r[field])) });
    });
    const sw = (p.id === 'MLX_GTKV_4D_Parity' || p.id === 'MLX_GTKV_4D_Ultra') ? 3.0 : 1.9;
    if (pts.length >= 2) {
      const d = pts.map((pt, idx) => `${idx?'L':'M'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
      svg += `<path d="${d}" fill="none" stroke="${p.color}" stroke-width="${sw}" stroke-linecap="round"/>`;
    }
    pts.forEach(pt => {
      svg += `<circle cx="${pt.x}" cy="${pt.y}" r="${sw > 2.5 ? 4.4 : 3.3}" fill="${p.color}" stroke="#070b14" stroke-width="1.2"/>`;
    });
  });

  SCALING_LENGTHS.forEach((L, i) => {
    const x = xOf(i), colW = cw / (SCALING_LENGTHS.length - 1);
    svg += `<rect x="${Math.max(padL, x - colW/2)}" y="${padT}" width="${colW}" height="${ch}" fill="transparent" style="cursor:crosshair"
            onmousemove="hoverScaling(event, ${L}, 'speed')" onmouseleave="hideTooltip()"/>`;
  });
  svg += `</svg>`;
  document.getElementById('chartSpeed').innerHTML = svg;
}

function hoverScaling(evt, L, kind) {
  const sc = DATA.scaling_runs || {};
  let rows = '';
  POLICIES.forEach(p => {
    const r = sc[`${L}_${p.id}`];
    if (!r) return;
    if (r.status === 'OK') {
      const txt = kind === 'mem'
        ? `Peak ${fmtNum(r.peak_metal_gb,2)} GB · KV ${fmtNum(r.kv_cache_mb,0)} MiB`
        : `Dec ${fmtNum(r.decode_tok_per_sec,1)} t/s · Pre ${fmtNum(r.prefill_tok_per_sec,0)} t/s`;
      rows += `<div class="tt-row"><span style="color:${p.color};font-weight:700">${p.short}</span><span>${txt}</span></div>`;
    } else {
      const g = r.guard || r;
      rows += `<div class="tt-row"><span style="color:${p.color};font-weight:700">${p.short}</span><span style="color:#fca5a5">OOM Guard (${fmtNum(g.projected_total_gb,1)} GB)</span></div>`;
    }
  });
  showTooltip(evt, `<div class="tt-title">Context: ${L.toLocaleString()} tok (${L/1024}K)</div>${rows}`);
}

function renderSo4SmoothingChart() {
  const audit = DATA.so4_smoothing_audit || {};
  const layers = audit.per_layer || [];
  if (!layers.length) {
    document.getElementById('chartSo4Smooth').innerHTML = '<div style="padding:20px;color:var(--text-dim);font-family:var(--mono)">No SO(4) smoothing audit recorded.</div>';
    return;
  }
  const W = 620, H = 265, padL = 50, padR = 20, padT = 26, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xOf = idx => padL + (idx / Math.max(1, layers.length - 1)) * cw;

  let series = [];
  let maxY = 10;
  let unit = '';
  if (so4Metric === 'crest') {
    series = [
      { label: 'Key Raw P95', col: '#ef4444', dash: '4,3', vals: layers.map(r => r.K.crest_raw_p95) },
      { label: 'Key SO(4) P95', col: '#10b981', dash: '', vals: layers.map(r => r.K.crest_so4_p95) },
      { label: 'Val Raw P95', col: '#f59e0b', dash: '4,3', vals: layers.map(r => r.V.crest_raw_p95) },
      { label: 'Val SO(4) P95', col: '#38bdf8', dash: '', vals: layers.map(r => r.V.crest_so4_p95) },
    ];
    maxY = Math.ceil(Math.max(...series.flatMap(s => s.vals), 7) + 0.8);
  } else if (so4Metric === 'mse') {
    series = [
      { label: 'Key 4-bit MSE Drop %', col: '#10b981', dash: '', vals: layers.map(r => r.K.quant_mse_reduction_pct) },
      { label: 'Val 4-bit MSE Drop %', col: '#a78bfa', dash: '', vals: layers.map(r => r.V.quant_mse_reduction_pct) },
    ];
    maxY = Math.ceil(Math.max(...series.flatMap(s => s.vals), 75) / 10) * 10;
    unit = '%';
  } else {
    series = [
      { label: 'Key Raw Kurtosis', col: '#ef4444', dash: '4,3', vals: layers.map(r => Math.max(0, r.K.kurtosis_raw_mean)) },
      { label: 'Key SO(4) Kurtosis', col: '#10b981', dash: '', vals: layers.map(r => Math.max(0, r.K.kurtosis_so4_mean)) },
      { label: 'Val Raw Kurtosis', col: '#f59e0b', dash: '4,3', vals: layers.map(r => Math.max(0, r.V.kurtosis_raw_mean)) },
      { label: 'Val SO(4) Kurtosis', col: '#38bdf8', dash: '', vals: layers.map(r => Math.max(0, r.V.kurtosis_so4_mean)) },
    ];
    maxY = Math.ceil(Math.max(...series.flatMap(s => s.vals), 10) * 1.1);
  }

  const yOf = val => padT + ch - (Math.max(0, Math.min(val, maxY)) / maxY) * ch;
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = (maxY * i) / 4;
    const y = yOf(v);
    svg += `<line x1="${padL}" y1="${y}" x2="${padL+cw}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${padL-6}" y="${y+3.5}" fill="#64748b" font-size="9.5" font-family="var(--mono)" text-anchor="end">${v.toFixed(0)}${unit}</text>`;
  }
  layers.forEach((r, i) => {
    const x = xOf(i);
    svg += `<text x="${x}" y="${padT+ch+18}" fill="#94a3b8" font-size="9.5" font-family="var(--mono)" text-anchor="middle">L${r.layer}</text>`;
  });
  series.forEach(s => {
    const d = s.vals.map((v, i) => `${i?'L':'M'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${s.col}" stroke-width="2.4" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    s.vals.forEach((v, i) => {
      svg += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.2" fill="${s.col}"/>`;
    });
  });
  // Legend along top
  series.forEach((s, i) => {
    const lx = padL + i * 138;
    svg += `<rect x="${lx}" y="6" width="10" height="3.5" fill="${s.col}" rx="1.5"/>`;
    svg += `<text x="${lx+14}" y="11" fill="#cbd5e1" font-size="9.5" font-family="var(--mono)">${s.label}</text>`;
  });
  svg += `</svg>`;
  document.getElementById('chartSo4Smooth').innerHTML = svg;
}

function renderKlChart() {
  const klMap = (DATA.kl_audit && DATA.kl_audit[klLen]) || {};
  const order = [
    { id: 'MLX_GTKV_4D_Parity', label: '4D-Parity (SO4 4b · 576M)', col: '#10b981' },
    { id: 'MLX_GTKV_4bit_NoRotor_Parity', label: 'GT-KV 4b NoRotor (576M)', col: '#64748b' },
    { id: 'MLX_QuantizedSnapKV_4bit_NoRotor', label: 'SnapKV 4b NoRotor (576M)', col: '#fb923c' },
    { id: 'MLX_GTKV_4D_Ultra', label: '4D-Ultra (SO4 4b · 162M)', col: '#a78bfa' },
    { id: 'MLX_GTKV_v1_2_16bit', label: 'GT-KV v1.2 (16b · 576M)', col: '#38bdf8' },
    { id: 'Chunked_SnapKV', label: 'SnapKV (16b · 576M)', col: '#f59e0b' },
    { id: 'MLX_RotatingKVCache', label: 'RotatingKV (16b · 576M)', col: '#94a3b8' },
  ].filter(o => klMap[o.id]);

  if (!order.length) {
    document.getElementById('chartKlFidelity').innerHTML = '<div style="padding:20px;color:var(--text-dim);font-family:var(--mono)">No KL audit recorded for this length.</div>';
    return;
  }
  const refPpl = klMap.Full_KVCache ? klMap.Full_KVCache.perplexity : null;
  const W = 620, H = 265, padL = 178, padR = 115, padT = 24, rowH = 31;
  const cw = W - padL - padR;
  const maxKl = Math.max(...order.map(o => Number(klMap[o.id].kl_full_to_policy || 0)), 0.05);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  svg += `<text x="${padL}" y="14" fill="#cbd5e1" font-size="10.5" font-family="var(--mono)" font-weight="700">Teacher-Forced KL(Full || Policy) ↓ · Full Oracle PPL = ${fmtNum(refPpl, 3)}</text>`;
  order.forEach((o, i) => {
    const m = klMap[o.id];
    const kl = Number(m.kl_full_to_policy || 0);
    const y = padT + i * rowH;
    const bw = Math.max(4, (kl / maxKl) * cw);
    svg += `<text x="${padL - 8}" y="${y + 16}" fill="#e2e8f0" font-size="10" font-family="var(--mono)" text-anchor="end">${o.label}</text>`;
    svg += `<rect x="${padL}" y="${y + 5}" width="${cw}" height="15" rx="4" fill="#0b1222"/>`;
    svg += `<rect x="${padL}" y="${y + 5}" width="${bw.toFixed(1)}" height="15" rx="4" fill="${o.col}"/>`;
    svg += `<text x="${padL + cw + 8}" y="${y + 16}" fill="#f8fafc" font-size="10" font-family="var(--mono)" font-weight="700">${kl.toFixed(4)} (PPL ${fmtNum(m.perplexity,2)})</text>`;
  });
  svg += `</svg>`;
  document.getElementById('chartKlFidelity').innerHTML = svg;
}

function heatColor(acc) {
  if (acc === null || acc === undefined) return '#1e293b';
  if (acc >= 0.90) return '#059669';
  if (acc >= 0.70) return '#10b981';
  if (acc >= 0.50) return '#ca8a04';
  if (acc >= 0.25) return '#c2410c';
  return '#991b1b';
}

function renderHeatmap() {
  const isDense = activeRegime === 'dense';
  document.getElementById('heatTitle').innerHTML = isDense
    ? '4. Multi-Depth Recall Heatmap — Regime 2: 100%-Unique Dense Codebase + 5-Hop RULER VT (0% Clutter)'
    : '4. Multi-Depth Recall Heatmap — Regime 1: Agentic Coding Stream (16K &rarr; 128K)';
  document.getElementById('heatSub').textContent = isDense
    ? 'Strictly zero repeated templates (100% unique .py/.md + wild_corpus_v2 postmortems) · 3 contexts × 5 depths = 15 Qs/length · 4D-Parity packs 14,560 slots into 575.9 MiB'
    : 'Entire coding/log stream compressed chunk-by-chunk (2,048 tok/chunk) BEFORE any question arrives · 3 contexts × 5 depths = 15 Qs/length up to 128K';

  const agg = (DATA.aggregates && DATA.aggregates[isDense ? 'regime2' : 'regime1']) || {};
  const rowLens = isDense ? DENSE_LENGTHS : STREAM_LENGTHS;
  const order = [
    'MLX_GTKV_4D_Parity',
    'MLX_GTKV_4D_Ultra',
    'MLX_GTKV_v1_2_16bit',
    'Full_KVCache',
    'MLX_QuantizedSnapKV_4bit_NoRotor',
    'Chunked_SnapKV',
    'MLX_RotatingKVCache',
  ];

  const html = order.map(pid => {
    const p = polObj(pid);
    const pg = agg[pid] || {};
    const ovPct = pg.overall_accuracy != null ? `${(pg.overall_accuracy * 100).toFixed(1)}%` : '—';
    const cls = pid === 'MLX_GTKV_4D_Parity' ? 'gtkv-hi' : (pid === 'MLX_GTKV_4D_Ultra' ? 'ultra-hi' : '');

    const rowsHtml = rowLens.map(L => {
      const lenObj = (pg.by_length && pg.by_length[String(L)]) || {};
      if (lenObj.status === 'EXCEEDS_M4PRO_SAFE_WORKING_SET') {
        return `<tr><td class="row-lbl">${L/1024}K</td><td colspan="5" class="heat-cell" style="background:#2d1215;color:#fca5a5;font-size:9px;">OOM GUARD (${fmtNum(lenObj.projected_total_gb,1)}G)</td></tr>`;
      }
      const cells = DEPTHS.map(dl => {
        const d = (lenObj.by_depth && lenObj.by_depth[dl]) || {};
        const acc = d.accuracy;
        const txt = acc != null ? `${Math.round(acc * 100)}%` : '—';
        return `<td class="heat-cell" style="background:${heatColor(acc)}"
                 onmousemove="hoverHeatCell(event,'${pid}','${L}','${dl}')" onmouseleave="hideTooltip()">${txt}</td>`;
      }).join('');
      return `<tr><td class="row-lbl">${L/1024}K</td>${cells}</tr>`;
    }).join('');

    return `
      <div class="heat-card ${cls}">
        <div class="heat-card-hdr">
          <div class="heat-card-name" style="color:${p.color}">${p.short}</div>
          <div class="heat-card-score" style="background:${cls ? 'rgba(16,185,129,0.22)' : '#1e293b'};color:${cls ? '#34d399' : '#e2e8f0'}">${ovPct}</div>
        </div>
        <div class="heat-card-meta">${p.cap} · ${pg.overall_correct ?? 0}/${pg.overall_total ?? 0} exact</div>
        <table class="heat-table">
          <thead><tr><th></th>${DEPTHS.map(d => `<th>${d}</th>`).join('')}</tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
  }).join('');
  document.getElementById('heatmapContainer').innerHTML = html;
}

function hoverHeatCell(evt, pid, lkey, dl) {
  const isDense = activeRegime === 'dense';
  const p = polObj(pid);
  const pg = ((DATA.aggregates && DATA.aggregates[isDense ? 'regime2' : 'regime1']) || {})[pid] || {};
  const lenObj = (pg.by_length && pg.by_length[String(lkey)]) || {};
  const d = (lenObj.by_depth && lenObj.by_depth[dl]) || {};
  showTooltip(evt, `
    <div class="tt-title" style="color:${p.color}">${p.name} · ${Number(lkey)/1024}K @ ${dl}</div>
    <div class="tt-row"><span>Exact Accuracy</span><span>${d.correct ?? 0}/${d.total ?? 0} (${fmtNum((d.accuracy||0)*100,1)}%)</span></div>
    <div class="tt-row"><span>Mean Retained Density</span><span>${fmtNum((d.mean_retained_density||0)*100,1)}%</span></div>
    <div class="tt-row"><span>KV Cache / Peak</span><span>${fmtNum(lenObj.kv_cache_mb,0)} MiB / ${fmtNum(lenObj.peak_metal_gb,2)} GB</span></div>
  `);
}

function renderXrayLenButtons() {
  const lens = activeRegime === 'dense' ? DENSE_LENGTHS : STREAM_LENGTHS;
  if (!lens.includes(xrayLen)) xrayLen = lens[lens.length - 1];
  document.getElementById('xrayLenCtrl').innerHTML = lens.map(L =>
    `<button class="seg-btn ${L === xrayLen ? 'active' : ''}" data-len="${L}" onclick="setXrayLen(${L})">${L/1024}K</button>`
  ).join('');
}

function fileKindColor(kind) {
  if (kind && (kind.startsWith('audit_') || kind.startsWith('dense_'))) return '#10b981';
  if (kind === 'python') return '#38bdf8';
  if (kind === 'markdown' || kind === 'incident') return '#a78bfa';
  if (kind === 'header') return '#f59e0b';
  return '#334155';
}

function renderXray() {
  const snaps = activeRegime === 'dense' ? (DATA.dense_xray_snapshots || {}) : (DATA.xray_snapshots || {});
  const snap = snaps[`${xrayLen}_${xrayPol}`];
  const pObj = polObj(xrayPol);

  if (!snap) {
    document.getElementById('xrayFileSvg').innerHTML = `<div style="padding:24px;color:var(--text-dim);font-family:var(--mono)">No X-Ray snapshot recorded for ${xrayLen/1024}K / ${pObj.short}.</div>`;
    document.getElementById('xrayTargets').innerHTML = '';
    document.getElementById('xrayLayerSvg').innerHTML = '';
    return;
  }

  const W = 820, H = 210, padL = 42, padR = 12, padT = 18, mapH = 30, barTop = 62, barH = 112;
  const cw = W - padL - padR;
  const tot = Math.max(1, Number(snap.total_prefix_tokens));
  const files = snap.per_file || [];

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  svg += `<text x="${padL}" y="12" fill="#94a3b8" font-size="10.5" font-family="var(--mono)">${activeRegime === 'dense' ? '100%-Unique Dense Corpus' : 'Agentic Repo Stream'} (${files.length} files · ${tot.toLocaleString()} tok)</text>`;
  files.forEach((f, idx) => {
    const x0 = padL + (f.start_tok / tot) * cw;
    const x1 = padL + (f.end_tok / tot) * cw;
    const fw = Math.max(2.0, x1 - x0 - 0.5);
    const col = fileKindColor(f.kind);
    const dens = Math.max(0, Math.min(1, Number(f.retained_density || 0)));
    const bh = Math.max(1.5, dens * barH);
    const by = barTop + barH - bh;
    const isTgt = f.kind && (f.kind.startsWith('audit_') || f.kind.startsWith('dense_'));
    const barCol = isTgt ? '#10b981' : (f.kind === 'ci_log' ? '#475569' : pObj.color);
    svg += `<rect x="${x0.toFixed(1)}" y="${padT}" width="${fw.toFixed(1)}" height="${mapH}" rx="2" fill="${col}" opacity="${f.kind==='ci_log'?0.45:0.92}" style="cursor:pointer" onmousemove="hoverXrayFile(event,${idx})" onmouseleave="hideTooltip()"/>`;
    svg += `<rect x="${x0.toFixed(1)}" y="${by.toFixed(1)}" width="${fw.toFixed(1)}" height="${bh.toFixed(1)}" rx="1.5" fill="${barCol}" opacity="${f.kind==='ci_log'?0.65:0.9}" style="cursor:pointer" onmousemove="hoverXrayFile(event,${idx})" onmouseleave="hideTooltip()"/>`;
  });
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {
    const y = barTop + barH - v * barH;
    svg += `<line x1="${padL}" y1="${y}" x2="${padL+cw}" y2="${y}" stroke="#1e293b" stroke-width="0.8"/>`;
    svg += `<text x="${padL-6}" y="${y+3}" fill="#64748b" font-size="9.5" font-family="var(--mono)" text-anchor="end">${Math.round(v*100)}%</text>`;
  });
  [0, 25, 50, 75, 100].forEach(pct => {
    svg += `<text x="${padL + (pct/100)*cw}" y="${barTop + barH + 17}" fill="#94a3b8" font-size="10" font-family="var(--mono)" text-anchor="middle">${pct}%</text>`;
  });
  svg += `</svg>`;
  document.getElementById('xrayFileSvg').innerHTML = svg;

  // Target span retention comparison
  const sPar = snaps[`${xrayLen}_MLX_GTKV_4D_Parity`];
  const sUlt = snaps[`${xrayLen}_MLX_GTKV_4D_Ultra`];
  const sSn  = snaps[`${xrayLen}_Chunked_SnapKV`];
  const baseTargets = (sPar && sPar.target_spans) || (snap.target_spans || []);
  document.getElementById('xrayTargets').innerHTML = baseTargets.map((tg, i) => {
    const tp = (sPar && sPar.target_spans && sPar.target_spans[i]) || {};
    const tu = (sUlt && sUlt.target_spans && sUlt.target_spans[i]) || {};
    const ts = (sSn  && sSn.target_spans  && sSn.target_spans[i])  || {};
    const rows = [
      { lbl: '4D-Par', val: (tp.retained_density||0)*100, col: '#10b981' },
      { lbl: '4D-Ult', val: (tu.retained_density||0)*100, col: '#a78bfa' },
      { lbl: 'Snap16', val: (ts.retained_density||0)*100, col: '#f59e0b' },
    ];
    return `
      <div class="target-box">
        <div class="td-top"><span>Depth ${tg.depth_label}</span><span style="color:${tp.survived?'#34d399':'#fca5a5'}">${tp.survived?'KEPT':'LOW'}</span></div>
        ${rows.map(r => `
          <div class="mini-bar-row">
            <span class="mini-bar-lbl">${r.lbl}</span>
            <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${Math.min(100,r.val).toFixed(1)}%;background:${r.col}"></div></div>
            <span class="mini-bar-num">${Math.round(r.val)}%</span>
          </div>
        `).join('')}
      </div>
    `;
  }).join('');

  // 36-layer budget curve
  const budgets = snap.layer_budgets || snap.per_layer_budgets || [];
  const nL = budgets.length || 36;
  const maxB = Math.max(...budgets, 6400) * 1.1;
  const LW = 480, LH = 220, lpL = 50, lpR = 14, lpT = 18, lpB = 30;
  const lcw = LW - lpL - lpR, lch = LH - lpT - lpB;
  const lx = i => lpL + (i / Math.max(1, nL - 1)) * lcw;
  const ly = v => lpT + lch - (Math.min(v, maxB) / maxB) * lch;
  const sumSlots = budgets.reduce((a, b) => a + b, 0);
  document.getElementById('xrayLayerCaption').textContent =
    `36-Layer Per-Layer KV Budgets (${pObj.short} · sum = ${sumSlots.toLocaleString()} slots)`;

  let lsvg = `<svg viewBox="0 0 ${LW} ${LH}">`;
  for (let k = 0; k <= 3; k++) {
    const v = Math.round((maxB * k) / 3);
    const y = ly(v);
    lsvg += `<line x1="${lpL}" y1="${y}" x2="${lpL+lcw}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    lsvg += `<text x="${lpL-6}" y="${y+3.5}" fill="#64748b" font-size="9.5" font-family="var(--mono)" text-anchor="end">${v}</text>`;
  }
  const bx0 = lx(Math.floor(0.40 * (nL-1))), bx1 = lx(Math.ceil(0.60 * (nL-1)));
  lsvg += `<rect x="${bx0}" y="${lpT}" width="${bx1-bx0}" height="${lch}" fill="rgba(16,185,129,0.09)"/>`;
  lsvg += `<text x="${(bx0+bx1)/2}" y="${lpT+12}" fill="#34d399" font-size="9.5" font-family="var(--mono)" text-anchor="middle">Coordinate Band</text>`;
  if (budgets.length) {
    const d = budgets.map((v, i) => `${i?'L':'M'}${lx(i).toFixed(1)},${ly(v).toFixed(1)}`).join(' ');
    lsvg += `<path d="${d}" fill="none" stroke="${pObj.color}" stroke-width="2.8"/>`;
  }
  [0, 8, 17, 26, 35].forEach(li => {
    lsvg += `<text x="${lx(li)}" y="${lpT+lch+16}" fill="#94a3b8" font-size="9.5" font-family="var(--mono)" text-anchor="middle">L${li}</text>`;
  });
  lsvg += `</svg>`;
  document.getElementById('xrayLayerSvg').innerHTML = lsvg;

  const codeFiles = files.filter(f => f.kind !== 'ci_log' && f.kind !== 'header');
  const clutterFiles = files.filter(f => f.kind === 'ci_log');
  const meanCode = codeFiles.length ? codeFiles.reduce((a, f) => a + f.retained_density, 0) / codeFiles.length : 0;
  const meanClutter = clutterFiles.length ? clutterFiles.reduce((a, f) => a + f.retained_density, 0) / clutterFiles.length : 0;
  document.getElementById('xraySummaryNote').innerHTML = clutterFiles.length
    ? `<strong style="color:${pObj.color}">${pObj.name}</strong> @ ${xrayLen/1024}K: Unique Code/Audit = <strong style="color:#f8fafc">${(meanCode*100).toFixed(1)}%</strong> · CI Clutter = <strong style="color:#f8fafc">${(meanClutter*100).toFixed(1)}%</strong> · Signal/Clutter = <strong style="color:#34d399">${(meanCode/Math.max(meanClutter,0.001)).toFixed(1)}&times;</strong>`
    : `<strong style="color:${pObj.color}">${pObj.name}</strong> @ ${xrayLen/1024}K Dense (0% Clutter): Mean Unique Document Retention = <strong style="color:#34d399">${(meanCode*100).toFixed(1)}%</strong> across ${codeFiles.length} unique files`;
}

function hoverXrayFile(evt, idx) {
  const snaps = activeRegime === 'dense' ? (DATA.dense_xray_snapshots || {}) : (DATA.xray_snapshots || {});
  const snap = snaps[`${xrayLen}_${xrayPol}`];
  if (!snap || !snap.per_file || !snap.per_file[idx]) return;
  const f = snap.per_file[idx];
  showTooltip(evt, `
    <div class="tt-title">${escHtml(f.name)}</div>
    <div class="tt-row"><span>Kind / Depth</span><span>${f.kind} · ${f.depth_pct}%</span></div>
    <div class="tt-row"><span>Token Span</span><span>${f.start_tok.toLocaleString()}–${f.end_tok.toLocaleString()}</span></div>
    <div class="tt-row"><span>Retained Density</span><span>${(f.retained_density*100).toFixed(1)}%</span></div>
    <div class="tt-row"><span>Coord L14–22</span><span>${(f.coord_density*100).toFixed(1)}%</span></div>
  `);
}

/* ---------------- LIVE RACE ARENA ---------------- */
function getRacePolicies() {
  const v = document.getElementById('raceGtkvVariant') ? document.getElementById('raceGtkvVariant').value : 'MLX_GTKV_4D_Parity';
  const vp = polObj(v);
  return [
    { id: 'MLX_RotatingKVCache', name: 'mlx-lm RotatingKVCache', sub: 'Official FIFO 16-bit (576 MiB)', color: '#94a3b8' },
    { id: 'Chunked_SnapKV',      name: 'Chunked SnapKV',         sub: 'Trailing-32 16-bit (576 MiB)',  color: '#f59e0b' },
    { id: vp.id,                 name: vp.name,                  sub: `${vp.cap} · SO(4) + Schur`,     color: vp.color },
  ];
}

function setRaceSourceMode(mode) {
  raceSourceMode = mode;
  document.getElementById('srcModePreset').classList.toggle('active', mode === 'preset');
  document.getElementById('srcModeDense').classList.toggle('active', mode === 'dense');
  document.getElementById('srcModeFolder').classList.toggle('active', mode === 'folder');
  document.getElementById('presetFormRow').classList.toggle('hidden', mode === 'folder');
  document.getElementById('folderFormRow').classList.toggle('hidden', mode !== 'folder');
  populatePresetQuestions();
}

function syncVariantFromFolder() {
  document.getElementById('raceGtkvVariant').value = document.getElementById('raceFolderVariant').value;
  renderInitialRaceCards();
}

function getBundleMeta(L) {
  const cat = DATA.bundle_catalog || {};
  if (raceSourceMode === 'dense') return cat[`dense_${L}`] || cat[`dense_16384`];
  return cat[String(L)] || cat[`${L}_ctx0`];
}

function populatePresetQuestions() {
  if (raceSourceMode === 'folder') { updateArenaExpectedBar(); return; }
  const L = Number(document.getElementById('raceLenSelect').value);
  const meta = getBundleMeta(L);
  const sel = document.getElementById('racePresetQ');
  if (!meta || !meta.questions) { sel.innerHTML = ''; updateArenaExpectedBar(); return; }
  sel.innerHTML = meta.questions.map((q, i) =>
    `<option value="${i}">Depth ${q.depth_label} (${q.kind}) · ${escHtml(q.file_name)}</option>`
  ).join('');
  syncCustomQuestionFromPreset();
}

function syncCustomQuestionFromPreset() {
  const L = Number(document.getElementById('raceLenSelect').value);
  const idx = Number(document.getElementById('racePresetQ').value || 0);
  const meta = getBundleMeta(L);
  if (meta && meta.questions && meta.questions[idx]) {
    document.getElementById('raceQuestionInput').value = meta.questions[idx].question;
  }
  updateArenaExpectedBar();
}

function updateArenaExpectedBar() {
  const bar = document.getElementById('arenaExpectedBar');
  if (raceSourceMode === 'folder') {
    bar.innerHTML = IS_STATIC_SNAPSHOT
      ? `Static Snapshot Mode: Launch <code style="color:#34d399">mlx-gtkv-demo --port 8765</code> for live local subfolder races.`
      : `Local Subfolder Mode: Loads all .py/.md files from the path above and runs a live 3-way M4 Pro race.`;
    return;
  }
  const L = Number(document.getElementById('raceLenSelect').value);
  const idx = Number(document.getElementById('racePresetQ').value || 0);
  const meta = getBundleMeta(L);
  const q = meta && meta.questions && meta.questions[idx];
  if (!q) { bar.textContent = ''; return; }
  const modeNote = IS_STATIC_SNAPSHOT
    ? ` <span style="color:#fbbf24">[Static Snapshot: Replays recorded M4 Pro run · Run mlx-gtkv-demo for live custom SSE]</span>`
    : '';
  bar.innerHTML = `Ground Truth @ <strong>${q.depth_label}</strong>: <code style="color:#34d399">${escHtml(q.answer)}</code> · Evidence: <code>${escHtml(q.evidence_snippet)}</code>${modeNote}`;
}

function renderInitialRaceCards() {
  const rps = getRacePolicies();
  document.getElementById('raceCards').innerHTML = rps.map(p => `
    <div class="race-card" id="rcard_${p.id}">
      <div class="race-hdr">
        <div class="race-title"><span class="pol-swatch" style="background:${p.color}"></span>${p.name}</div>
        <span class="verdict-badge" id="rverdict_${p.id}">IDLE</span>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;font-size:10.5px;font-family:var(--mono);color:var(--text-dim);margin-bottom:4px;">
          <span id="rphase_${p.id}">${p.sub}</span>
          <span id="rpct_${p.id}">0%</span>
        </div>
        <div class="prog-track"><div class="prog-fill" id="rprog_${p.id}" style="background:${p.color}"></div></div>
      </div>
      <div class="race-metrics">
        <div class="rm-cell"><div class="rm-k">Peak Metal</div><div class="rm-v" id="rmem_${p.id}">—</div></div>
        <div class="rm-cell"><div class="rm-k">KV Cache</div><div class="rm-v" id="rkv_${p.id}">—</div></div>
        <div class="rm-cell"><div class="rm-k">Decode Speed</div><div class="rm-v" id="rtps_${p.id}">—</div></div>
      </div>
      <div class="answer-box" id="rans_${p.id}">Click "Run Live Race" to stream prefill &amp; generation on Apple M4 Pro...</div>
      <div class="evidence-box" id="revi_${p.id}">Retained evidence telemetry will appear here.</div>
    </div>
  `).join('');
}

async function startRace() {
  if (IS_STATIC_SNAPSHOT) { replayRecordedRace(); return; }
  if (activeRaceAbort) activeRaceAbort.abort();
  activeRaceAbort = new AbortController();
  renderInitialRaceCards();

  const btn1 = document.getElementById('runRaceBtn');
  const btn2 = document.getElementById('runFolderRaceBtn');
  btn1.disabled = true; btn2.disabled = true;
  const variant = encodeURIComponent(document.getElementById('raceGtkvVariant').value);

  let url = '';
  if (raceSourceMode === 'folder') {
    const folder = encodeURIComponent(document.getElementById('raceFolderInput').value);
    const maxTok = document.getElementById('raceFolderMaxTok').value;
    const q = encodeURIComponent(document.getElementById('raceFolderQ').value);
    url = `/api/race?mode=folder&folder=${folder}&max_tokens=${maxTok}&custom_question=${q}&gtkv_policy=${variant}`;
  } else {
    const L = document.getElementById('raceLenSelect').value;
    const qIdx = document.getElementById('racePresetQ').value;
    const customQ = encodeURIComponent(document.getElementById('raceQuestionInput').value);
    url = `/api/race?mode=${raceSourceMode}&length=${L}&question_idx=${qIdx}&custom_question=${customQ}&gtkv_policy=${variant}`;
  }

  try {
    const resp = await fetch(url, { signal: activeRaceAbort.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const block of parts) {
        const line = block.split('\n').find(l => l.startsWith('data:'));
        if (!line) continue;
        handleRaceEvent(JSON.parse(line.slice(5).trim()));
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      getRacePolicies().forEach(p => {
        const box = document.getElementById(`rans_${p.id}`);
        if (box && box.textContent.includes('Click')) box.textContent = 'Error: ' + err.message;
      });
    }
  } finally {
    btn1.disabled = false; btn2.disabled = false;
  }
}

function handleRaceEvent(ev) {
  const pid = ev.policy;
  if (!pid || !document.getElementById(`rverdict_${pid}`)) return;
  if (ev.type === 'policy_start') {
    document.getElementById(`rverdict_${pid}`).className = 'verdict-badge running';
    document.getElementById(`rverdict_${pid}`).textContent = 'PREFILLING';
    document.getElementById(`rans_${pid}`).textContent = '';
  } else if (ev.type === 'chunk') {
    const pct = Math.round((ev.progress || 0) * 100);
    document.getElementById(`rphase_${pid}`).textContent = `Chunk ${ev.chunk_idx}/${ev.n_chunks} (${(ev.tokens_seen||0).toLocaleString()} tok)`;
    document.getElementById(`rpct_${pid}`).textContent = pct + '%';
    document.getElementById(`rprog_${pid}`).style.width = pct + '%';
    document.getElementById(`rmem_${pid}`).textContent = fmtNum(ev.peak_metal_gb, 2) + ' GB';
    document.getElementById(`rkv_${pid}`).textContent = fmtNum(ev.kv_cache_mb, 0) + ' MiB';
  } else if (ev.type === 'decode_start') {
    document.getElementById(`rverdict_${pid}`).textContent = 'STREAMING';
    document.getElementById(`rphase_${pid}`).textContent = `Prefilled in ${fmtNum(ev.prefill_sec, 1)}s · Decoding...`;
  } else if (ev.type === 'token') {
    document.getElementById(`rans_${pid}`).textContent = ev.text || '';
    document.getElementById(`rtps_${pid}`).textContent = fmtNum(ev.tok_per_sec, 1) + ' t/s';
  } else if (ev.type === 'policy_done') {
    document.getElementById(`rprog_${pid}`).style.width = '100%';
    document.getElementById(`rpct_${pid}`).textContent = '100%';
    document.getElementById(`rphase_${pid}`).textContent = `Prefilled in ${fmtNum(ev.prefill_sec, 1)}s · Complete`;
    document.getElementById(`rmem_${pid}`).textContent = fmtNum(ev.peak_metal_gb, 2) + ' GB';
    document.getElementById(`rkv_${pid}`).textContent = fmtNum(ev.kv_cache_mb, 0) + ' MiB';
    document.getElementById(`rtps_${pid}`).textContent = fmtNum(ev.decode_tok_per_sec, 1) + ' t/s';
    document.getElementById(`rans_${pid}`).textContent = ev.text || '(empty)';
    const vb = document.getElementById(`rverdict_${pid}`);
    if (ev.has_ground_truth) {
      vb.className = 'verdict-badge ' + (ev.correct ? 'ok' : 'miss');
      vb.textContent = ev.correct ? 'EXACT MATCH' : 'MISS';
      if (ev.correct && pid.includes('GTKV')) document.getElementById(`rcard_${pid}`).classList.add('winner');
    } else {
      vb.className = 'verdict-badge ok';
      vb.textContent = 'DONE';
    }
    const evi = document.getElementById(`revi_${pid}`);
    if (ev.target_retained_density != null) {
      evi.innerHTML = `Target Span Retention: <strong style="color:${ev.target_survived?'#34d399':'#fca5a5'}">${(ev.target_retained_density*100).toFixed(1)}%</strong> ` +
        `(Coord L14–22: ${(ev.target_coord_density*100).toFixed(1)}%) · Prefill ${fmtNum(ev.prefill_sec,1)}s (comp ${fmtNum(ev.total_compaction_ms,0)}ms)` +
        (ev.evidence_snippet ? `<br/>Evidence: <code>${escHtml(ev.evidence_snippet)}</code>` : '');
    } else {
      evi.innerHTML = `Prefill: ${fmtNum(ev.prefill_sec,1)}s (comp ${fmtNum(ev.total_compaction_ms,0)}ms)`;
    }
  }
}

async function replayRecordedRace() {
  renderInitialRaceCards();
  const L = Number(document.getElementById('raceLenSelect').value);
  const idx = Number(document.getElementById('racePresetQ').value || 0);
  const meta = getBundleMeta(L);
  const qMeta = meta && meta.questions && meta.questions[idx];
  const runsMap = raceSourceMode === 'dense' ? (DATA.regime2_dense_runs || {}) : (DATA.regime1_recall_runs || {});
  const prefix = raceSourceMode === 'dense' ? `dense_${L}_ctx0_` : `${L}_ctx0_`;
  for (const p of getRacePolicies()) {
    const run = runsMap[prefix + p.id];
    if (!run || !run.queries || !run.queries[idx]) continue;
    const qr = run.queries[idx];
    handleRaceEvent({ type: 'policy_start', policy: p.id });
    for (let step = 1; step <= 4; step++) {
      handleRaceEvent({
        type: 'chunk', policy: p.id, chunk_idx: step, n_chunks: 4,
        tokens_seen: Math.round(L * step / 4), progress: step / 4,
        peak_metal_gb: run.peak_metal_gb, kv_cache_mb: run.kv_cache_mb,
      });
      await new Promise(r => setTimeout(r, 65));
    }
    handleRaceEvent({
      type: 'policy_done', policy: p.id, text: qr.prediction, has_ground_truth: true,
      correct: qr.correct, peak_metal_gb: run.peak_metal_gb, kv_cache_mb: run.kv_cache_mb,
      decode_tok_per_sec: qr.decode_tok_per_sec, prefill_sec: run.prefill_sec,
      total_compaction_ms: run.total_compaction_ms, target_retained_density: qr.target_retained_density,
      target_coord_density: qr.target_coord_density, target_survived: qr.target_survived,
      evidence_snippet: qMeta ? qMeta.evidence_snippet : '',
    });
  }
}

async function boot() {
  if (IS_STATIC_SNAPSHOT) {
    DATA = window.__MLX_GTKV_SNAPSHOT__;
    document.getElementById('arenaModeBadge').textContent = 'SNAPSHOT REPLAY';
  } else {
    const resp = await fetch('/api/benchmark');
    DATA = await resp.json();
  }
  renderPolicyToggles();
  renderHeaderAndKPIs();
  renderMemoryChart();
  renderSpeedChart();
  renderSo4SmoothingChart();
  renderKlChart();
  renderHeatmap();
  renderXrayLenButtons();
  renderXray();
  populatePresetQuestions();
  renderInitialRaceCards();
}

boot();
</script>
</body>
</html>
"""


def render_gui_html(snapshot_data: dict[str, Any] | None = None) -> str:
    """Render the interactive ``v1.3`` GUI HTML (live server mode when ``snapshot_data is None``)."""
    payload = "null" if snapshot_data is None else json.dumps(snapshot_data)
    return HTML_TEMPLATE.replace("__SNAPSHOT_PAYLOAD__", payload)


def export_demo_snapshot(benchmark_json_path: str | Path, out_html_path: str | Path) -> Path:
    """Write standalone offline ``demo_snapshot_v1_3.html`` embedding the M4 Pro results JSON."""
    data = json.loads(Path(benchmark_json_path).read_text(encoding="utf-8"))
    html = render_gui_html(snapshot_data=data)
    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
