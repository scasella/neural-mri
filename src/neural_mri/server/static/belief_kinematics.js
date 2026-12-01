/* Interactive Belief Kinematics Lab Frontend */
(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  let SUMMARY = null;
  let activePeel = 0;

  const $ = (id) => document.getElementById(id);
  const fmt = (v, d = 4) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const pct = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(d)}%`);

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = String(text);
    return el;
  }

  function clearSvg(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function renderKPIs(data) {
    const bm = data.benchmark || {};
    const full = bm.Distilled_Full_Platonic_Kinematics || {};
    const tan = bm.Baseline_Tan2016_Lexical || {};
    const cons = bm.Consensus_CrossModel_Teacher || {};
    const cmp = data.comparisons || {};
    const zt = (data.zero_torch_subprocess || {}).throughput || {};

    const optWr = full.optima ? full.optima.paired_win_rate : null;
    const optDelta = cmp.full_vs_tan2016_optima ? cmp.full_vs_tan2016_optima.delta_wr : null;
    const optP = cmp.full_vs_tan2016_optima ? cmp.full_vs_tan2016_optima.p_value : null;
    $("kpiOptFull").textContent = pct(optWr, 1);
    $("kpiOptDelta").textContent = optDelta != null
      ? `${optDelta >= 0 ? "+" : ""}${(optDelta * 100).toFixed(1)} pp vs Tan2016 (p=${optP < 0.001 ? optP.toExponential(1) : optP.toFixed(3)})`
      : "Unseen domains";

    const retOpt = (data.teacher_excess_retention || {}).optima;
    $("kpiRetention").textContent = pct(retOpt, 1);
    $("kpiTeacherRef").textContent = `Consensus Teacher: Val ${pct(cons.discovery_val?.paired_win_rate)} · OPTIMA ${pct(cons.optima?.paired_win_rate)}`;

    const nPlat = data.platonic?.n_platonic_1to1;
    const tcQ = data.topic_cancellation?.qwen?.v_over_h_f1_ratio;
    const tcG = data.topic_cancellation?.granite?.v_over_h_f1_ratio;
    $("kpiPlatonic").textContent = nPlat != null ? `${nPlat} blocks` : "—";
    $("kpiTopicCancel").textContent = `Topic cancel: Qwen ${fmt(tcQ, 2)}× · Granite ${fmt(tcG, 2)}×`;

    const pa = full.parkinsons_a?.paired_win_rate;
    const pb = full.parkinsons_b?.paired_win_rate;
    $("kpiParkinsons").textContent = `${pct(pa, 1)} / ${pct(pb, 1)}`;
    $("kpiPkNote").textContent = `|dev| ≤ ${fmt(Math.max(full.parkinsons_a?.abs_dev_from_50 || 0, full.parkinsons_b?.abs_dev_from_50 || 0), 3)} (target ≤ 0.08)`;

    $("kpiSpeed").textContent = zt.args_per_sec ? `${Math.round(zt.args_per_sec).toLocaleString()} args/s` : "—";
    const us = zt.us_per_arg;
    $("kpiSpeedup").textContent = us ? `${us.toFixed(1)} µs/arg · 0 PyTorch · 0 NumPy` : "0 PyTorch · 0 NumPy";
    $("speedBadge").textContent = us ? `Zero-AI Scorer · ${us.toFixed(1)} µs/arg` : "Zero-AI Scorer";

    const bq = data.bsf_qwen || {};
    const bg = data.bsf_granite || {};
    $("bsfPill").textContent = `BSF Val FVE: Qwen ${fmt(bq.val_fve, 3)} (${pct(bq.live_frac, 0)} live) · Granite ${fmt(bg.val_fve, 3)} (${pct(bg.live_frac, 0)} live)`;
  }

  function renderPlatonicMatrix(data) {
    const svg = $("platonicSvg");
    clearSvg(svg);
    const pairs = data.platonic?.top_pairs || [];
    const peelBlocks = new Set((data.platonic_peels?.peels || []).map((p) => `${p.block_a}:${p.block_b}`));
    const W = 480, H = 230, ml = 46, mr = 18, mt = 18, mb = 34;
    const pw = W - ml - mr, ph = H - mt - mb;

    const rhos = pairs.map((p) => p.rho_act_val);
    const coss = pairs.map((p) => p.subspace_cos_val);
    const xMin = Math.min(0.18, ...rhos, 0.2), xMax = Math.max(0.65, ...rhos, 0.5) + 0.03;
    const yMin = Math.min(0.10, ...coss, 0.1), yMax = Math.max(0.75, ...coss, 0.5) + 0.05;
    const sx = (x) => ml + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
    const sy = (y) => mt + ph - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

    // Gridlines
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const yy = sy(yv);
      svg.appendChild(svgEl("line", { x1: ml, y1: yy, x2: W - mr, y2: yy, stroke: "rgba(148,163,184,0.14)" }));
      svg.appendChild(svgEl("text", { x: ml - 6, y: yy + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, yv.toFixed(2)));
    }
    for (let i = 0; i <= 4; i++) {
      const xv = xMin + (i / 4) * (xMax - xMin);
      const xx = sx(xv);
      svg.appendChild(svgEl("line", { x1: xx, y1: mt, x2: xx, y2: mt + ph, stroke: "rgba(148,163,184,0.10)" }));
      svg.appendChild(svgEl("text", { x: xx, y: H - 16, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "middle" }, xv.toFixed(2)));
    }
    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 3, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle" }, "Held-Out Val Activation Spearman ρ (Qwen3 × Granite)"));
    svg.appendChild(svgEl("text", { x: 12, y: mt + ph / 2, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle", transform: `rotate(-90 12 ${mt + ph / 2})` }, "O(4) Procrustes Cosine"));

    for (const p of pairs) {
      const isPeel = peelBlocks.has(`${p.block_a}:${p.block_b}`);
      const cx = sx(p.rho_act_val), cy = sy(p.subspace_cos_val);
      svg.appendChild(svgEl("circle", {
        cx, cy,
        r: isPeel ? 5.5 : 3.6,
        fill: isPeel ? "#34d399" : "#60a5fa",
        "fill-opacity": isPeel ? 0.95 : 0.65,
        stroke: isPeel ? "#ffffff" : "none",
        "stroke-width": isPeel ? 1.2 : 0,
      }));
      if (isPeel) {
        const idx = (data.platonic_peels?.peels || []).find((x) => x.block_a === p.block_a)?.peel;
        svg.appendChild(svgEl("text", {
          x: cx + (cx > W - 70 ? -8 : 8),
          y: cy + 3,
          fill: "#34d399",
          "font-size": 9.5,
          "font-weight": 700,
          "text-anchor": cx > W - 70 ? "end" : "start",
        }, `P${idx}`));
      }
    }
    // Legend
    svg.appendChild(svgEl("circle", { cx: ml + 8, cy: mt + 8, r: 4, fill: "#34d399", stroke: "#fff", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: ml + 16, y: mt + 11, fill: "#cbd5e1", "font-size": 9.5 }, "Peeled Platonic Operators (P1–P5)"));
    svg.appendChild(svgEl("circle", { cx: ml + 185, cy: mt + 8, r: 3.5, fill: "#60a5fa", "fill-opacity": 0.75 }));
    svg.appendChild(svgEl("text", { x: ml + 193, y: mt + 11, fill: "#94a3b8", "font-size": 9.5 }, "Other Replicated Blocks (p < 1e-4)"));
  }

  function renderPolarTrajectory(trace) {
    const svg = $("polarSvg");
    clearSvg(svg);
    if (!trace) return;
    $("polarTitle").textContent = `Judo vs. Sumo Arc · [${trace.domain}] ${trace.op_title.slice(0, 56)}`;
    const W = 480, H = 230, ml = 48, mr = 18, mt = 20, mb = 34;
    const pw = W - ml - mr, ph = H - mt - mb;

    const allX = [...trace.win.cos_alpha, ...trace.lose.cos_alpha];
    const allY = [...trace.win.e_perp, ...trace.lose.e_perp];
    const xMin = Math.min(...allX) - 0.04, xMax = Math.max(...allX) + 0.04;
    const yMin = Math.max(0, Math.min(...allY) - 0.01), yMax = Math.min(1.005, Math.max(...allY) + 0.005);
    const sx = (x) => ml + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
    const sy = (y) => mt + ph - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const yy = sy(yv);
      svg.appendChild(svgEl("line", { x1: ml, y1: yy, x2: W - mr, y2: yy, stroke: "rgba(148,163,184,0.14)" }));
      svg.appendChild(svgEl("text", { x: ml - 6, y: yy + 3, fill: "#94a3b8", "font-size": 9, "text-anchor": "end" }, yv.toFixed(3)));
    }
    for (let i = 0; i <= 4; i++) {
      const xv = xMin + (i / 4) * (xMax - xMin);
      const xx = sx(xv);
      svg.appendChild(svgEl("text", { x: xx, y: H - 16, fill: "#94a3b8", "font-size": 9, "text-anchor": "middle" }, xv.toFixed(2)));
    }
    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 3, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle" }, "OP Stance Alignment cos α(t)"));
    svg.appendChild(svgEl("text", { x: 12, y: mt + ph / 2, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle", transform: `rotate(-90 12 ${mt + ph / 2})` }, "Orthogonal Velocity E⊥(t)"));

    const drawSeries = (ser, color, label) => {
      const pts = ser.cos_alpha.map((x, i) => `${sx(x).toFixed(1)},${sy(ser.e_perp[i]).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: color, "stroke-width": 2.2, "stroke-opacity": 0.9 }));
      ser.cos_alpha.forEach((x, i) => {
        const cx = sx(x), cy = sy(ser.e_perp[i]);
        const isFirst = i === 0, isLast = i === ser.cos_alpha.length - 1;
        svg.appendChild(svgEl("circle", { cx, cy, r: isFirst || isLast ? 4.8 : 2.8, fill: color, stroke: isFirst ? "#fff" : "none", "stroke-width": 1.2 }));
        if (isFirst || isLast) {
          svg.appendChild(svgEl("text", {
            x: cx + (cx > W - 50 ? -7 : 7),
            y: cy - 4,
            fill: color,
            "font-size": 9,
            "font-weight": 700,
            "text-anchor": cx > W - 50 ? "end" : "start",
          }, isFirst ? `${label} s1` : `${label} s${ser.n_sentences}`));
        }
      });
    };
    drawSeries(trace.lose, "#f87171", "Lose");
    drawSeries(trace.win, "#34d399", "Win");

    svg.appendChild(svgEl("line", { x1: W - 160, y1: H - 48, x2: W - 144, y2: H - 48, stroke: "#34d399", "stroke-width": 2.4 }));
    svg.appendChild(svgEl("text", { x: W - 140, y: H - 45, fill: "#34d399", "font-size": 9.5 }, "Δ Winner"));
    svg.appendChild(svgEl("line", { x1: W - 82, y1: H - 48, x2: W - 66, y2: H - 48, stroke: "#f87171", "stroke-width": 2.4 }));
    svg.appendChild(svgEl("text", { x: W - 62, y: H - 45, fill: "#f87171", "font-size": 9.5 }, "0-Δ Loser"));
  }

  function renderLawsCards(data) {
    const laws = data.laws || {};
    const l1eq = laws.law1_judo_vs_sumo?.qwen?.e_perp_open?.heldout_all || {};
    const l1eg = laws.law1_judo_vs_sumo?.granite?.e_perp_open?.heldout_all || {};
    const l1q = laws.law1_judo_vs_sumo?.qwen?.judo_composite?.heldout_all || {};
    const l1g = laws.law1_judo_vs_sumo?.granite?.judo_composite?.heldout_all || {};
    const l2q = laws.law2_crux_concentration?.qwen?.platonic_dir_coherence?.heldout_all || {};
    const l2g = laws.law2_crux_concentration?.granite?.platonic_dir_coherence?.heldout_all || {};
    const l3q = laws.law3_post_peel0_persistence?.qwen?.heldout_all || {};
    const l3g = laws.law3_post_peel0_persistence?.granite?.heldout_all || {};
    const p0 = laws.peel0_annihilation || {};

    const pFmt = (p) => (p == null ? "—" : p < 1e-4 ? p.toExponential(1) : p.toFixed(4));
    $("lawsGrid").innerHTML = `
      <div class="law-card">
        <h3>Law 1 · Judo Entry × Orthogonal Pivot</h3>
        <div class="law-row"><span>Qwen3 E⊥(open) Entry WR</span><span class="val">${pct(l1eq.paired_win_rate)} (p=${pFmt(l1eq.p_wilcoxon)})</span></div>
        <div class="law-row"><span>Granite E⊥(open) Entry WR</span><span class="val">${pct(l1eg.paired_win_rate)} (p=${pFmt(l1eg.p_wilcoxon)})</span></div>
        <div class="law-row"><span>Composite Arc (Qwen / Gran)</span><span class="val">${pct(l1q.paired_win_rate)} / ${pct(l1g.paired_win_rate)}</span></div>
      </div>
      <div class="law-card">
        <h3>Law 2 · Platonic Crux Concentration</h3>
        <div class="law-row"><span>Qwen3-4B Directional Coherence</span><span class="val">${pct(l2q.paired_win_rate)} (p=${pFmt(l2q.p_wilcoxon)})</span></div>
        <div class="law-row"><span>Granite-3.1-2B Coherence</span><span class="val">${pct(l2g.paired_win_rate)} (p=${pFmt(l2g.p_wilcoxon)})</span></div>
        <div class="law-row"><span>Sustained Momentum (Qwen/Gran)</span><span class="val">${pct(laws.law2_crux_concentration?.qwen?.platonic_sustained_momentum?.heldout_all?.paired_win_rate)} / ${pct(laws.law2_crux_concentration?.granite?.platonic_sustained_momentum?.heldout_all?.paired_win_rate)}</span></div>
      </div>
      <div class="law-card">
        <h3>Law 3 · Post-Peel-0 Structural Persistence</h3>
        <div class="law-row"><span>Qwen3-4B Excess Retention</span><span class="val">${pct(l3q.excess_retention)} (${pct(l3q.wr_before_peel0)} → ${pct(l3q.wr_after_peel0)})</span></div>
        <div class="law-row"><span>Granite-3.1-2B Excess Retention</span><span class="val">${pct(l3g.excess_retention)} (${pct(l3g.wr_before_peel0)} → ${pct(l3g.wr_after_peel0)})</span></div>
        <div class="law-row"><span>Peel-0 Max Residual (6 confounds)</span><span class="val">${(p0.vel_qwen_max_resid || 0).toExponential(1)}</span></div>
      </div>
    `;
  }

  function renderPeel(idx) {
    activePeel = idx;
    const peels = SUMMARY.bound_platonic_peels || [];
    const b = peels[idx];
    if (!b) return;
    const pp = (SUMMARY.platonic_peels?.peels || [])[idx] || {};
    const term = (SUMMARY.rule?.peel_terms || [])[idx] || {};

    document.querySelectorAll(".peel-tab").forEach((btn, i) => btn.classList.toggle("active", i === idx));

    $("peelNameTitle").textContent = `Peel ${b.peel} · ${b.operator_name || b.feature}`;
    $("peelFeatureBadge").textContent = b.feature;
    $("peelSummaryText").textContent = b.operator_summary || "";
    $("peelMetaChips").innerHTML = [
      `Blocks: Qwen #${pp.block_a} ↔ Granite #${pp.block_b}`,
      `SR: (${pp.stable_rank_a}, ${pp.stable_rank_b})`,
      `Val align r=${b.val_spearman_r}`,
      `x*=${fmt(b.kink.kink_x, 4)} (q50=${fmt(b.kink.median_x, 4)})`,
      `κ peak=${fmt(b.kink.peak_ratio, 2)}×`,
      `Rule w=${term.weight >= 0 ? "+" : ""}${fmt(term.weight, 3)}`,
    ].map((t) => `<span class="chip">${t}</span>`).join("");

    $("polePosList").innerHTML = (b.pole_examples_pos || []).map((s) => `<li>${s}</li>`).join("");
    $("poleNegList").innerHTML = (b.pole_examples_neg || []).map((s) => `<li>${s}</li>`).join("");

    // Render consensus + Qwen + Granite kappa_p(x) curve
    const svg = $("stretchSvg");
    clearSvg(svg);
    const k = b.kink;
    const W = 480, H = 220, ml = 46, mr = 18, mt = 24, mb = 34;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xs = k.grid, kc = k.kappa_consensus, ka = k.kappa_a, kb = k.kappa_b;
    const xMin = xs[0], xMax = xs[xs.length - 1];
    const yMax = Math.max(...kc, ...ka, ...kb) * 1.12 || 1;
    const sx = (x) => ml + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
    const sy = (y) => mt + ph - (y / yMax) * ph;

    for (let i = 0; i <= 4; i++) {
      const yv = (i / 4) * yMax;
      const yy = sy(yv);
      svg.appendChild(svgEl("line", { x1: ml, y1: yy, x2: W - mr, y2: yy, stroke: "rgba(148,163,184,0.13)" }));
      svg.appendChild(svgEl("text", { x: ml - 6, y: yy + 3, fill: "#94a3b8", "font-size": 9, "text-anchor": "end" }, yv.toFixed(1)));
    }
    const linePts = (arr) => xs.map((x, i) => `${sx(x).toFixed(1)},${sy(arr[i]).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: linePts(ka), fill: "none", stroke: "#60a5fa", "stroke-width": 1.3, "stroke-dasharray": "4,3", "stroke-opacity": 0.75 }));
    svg.appendChild(svgEl("polyline", { points: linePts(kb), fill: "none", stroke: "#c084fc", "stroke-width": 1.3, "stroke-dasharray": "2,3", "stroke-opacity": 0.75 }));
    svg.appendChild(svgEl("polyline", { points: linePts(kc), fill: "none", stroke: "#34d399", "stroke-width": 2.4 }));

    const xKink = sx(k.kink_x), xMed = sx(Math.min(xMax, Math.max(xMin, k.median_x)));
    svg.appendChild(svgEl("line", { x1: xMed, y1: mt, x2: xMed, y2: mt + ph, stroke: "#fb923c", "stroke-width": 1.2, "stroke-dasharray": "3,3" }));
    svg.appendChild(svgEl("line", { x1: xKink, y1: mt, x2: xKink, y2: mt + ph, stroke: "#34d399", "stroke-width": 1.8 }));

    const kinkAnchor = xKink > W - 110 ? "end" : "start";
    const kinkDx = kinkAnchor === "end" ? -6 : 6;
    const medAnchor = Math.abs(xKink - xMed) < 55 ? (kinkAnchor === "end" ? "start" : "end") : (xMed > W - 90 ? "end" : "start");
    const medDx = medAnchor === "end" ? -6 : 6;
    svg.appendChild(svgEl("text", { x: xKink + kinkDx, y: mt + 11, fill: "#34d399", "font-size": 9.5, "font-weight": 700, "text-anchor": kinkAnchor }, `x*=${k.kink_x.toFixed(3)} (${k.peak_ratio.toFixed(2)}×)`));
    svg.appendChild(svgEl("text", { x: xMed + medDx, y: mt + ph - 6, fill: "#fb923c", "font-size": 9, "text-anchor": medAnchor }, `q50=${k.median_x.toFixed(3)}`));

    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 5, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle" }, `${b.feature} (Discovery-Train interior [q10, q90])`));
    // Compact top legend
    svg.appendChild(svgEl("text", { x: ml + 4, y: 12, fill: "#34d399", "font-size": 9.5, "font-weight": 600 }, "— Consensus κ(x)"));
    svg.appendChild(svgEl("text", { x: ml + 112, y: 12, fill: "#60a5fa", "font-size": 9 }, "-- Qwen3"));
    svg.appendChild(svgEl("text", { x: ml + 170, y: 12, fill: "#c084fc", "font-size": 9 }, "·· Granite"));
  }

  function renderBenchmark(data) {
    $("formulaCode").textContent = data.formula || "—";
    const bm = data.benchmark || {};
    const order = [
      ["Baseline_Tan2016_Lexical", "Tan2016 Lexical (12)", "#f87171"],
      ["Qwen3-4B_L20_Teacher", "Qwen3-4B L20", "#60a5fa"],
      ["Granite-3.1-2B_L22_Teacher", "Granite-3.1-2B L22", "#c084fc"],
      ["Consensus_CrossModel_Teacher", "Consensus Teacher", "#38bdf8"],
      ["Distilled_Peel1_Only", "Peel-1 Only", "#a78bfa"],
      ["Distilled_SingleModel_NonPlatonic", "Non-Platonic 5P", "#fb923c"],
      ["Distilled_Linear_Unkinked", "Linear Unkinked", "#fbbf24"],
      ["Distilled_Naive_MedianSplit", "Naive Median-Split", "#f59e0b"],
      ["Distilled_Full_Platonic_Kinematics", "Full Platonic (0 GPU)", "#34d399"],
    ];

    const tbody = $("benchTable").querySelector("tbody");
    tbody.innerHTML = order.map(([key, label]) => {
      const r = bm[key];
      if (!r) return "";
      const hl = key === "Distilled_Full_Platonic_Kinematics" ? ' class="highlight"' : "";
      return `<tr${hl}>
        <td>${label}</td>
        <td>${pct(r.discovery_val?.paired_win_rate)} (${fmt(r.discovery_val?.unpaired_auroc, 3)})</td>
        <td>${pct(r.optima?.paired_win_rate)} (${fmt(r.optima?.unpaired_auroc, 3)})</td>
        <td>${pct(r.parkinsons_a?.paired_win_rate)}</td>
        <td>${pct(r.parkinsons_b?.paired_win_rate)}</td>
      </tr>`;
    }).join("");

    // Render compact OPTIMA bar chart
    const svg = $("benchSvg");
    clearSvg(svg);
    const W = 480, H = 220, ml = 132, mr = 46, mt = 16, mb = 26;
    const pw = W - ml - mr, ph = H - mt - mb;
    const items = order.filter(([k]) => bm[k]);
    const rowH = ph / Math.max(1, items.length);
    const sx = (v) => ml + (Math.max(0.45, Math.min(0.90, v)) - 0.45) / 0.45 * pw;

    const x50 = sx(0.50);
    svg.appendChild(svgEl("line", { x1: x50, y1: mt, x2: x50, y2: mt + ph, stroke: "rgba(148,163,184,0.4)", "stroke-dasharray": "3,3" }));
    items.forEach(([key, label, color], i) => {
      const val = bm[key].optima.paired_win_rate;
      const y = mt + i * rowH + 3;
      const bh = Math.max(8, rowH - 6);
      const x1 = sx(val);
      svg.appendChild(svgEl("text", { x: ml - 6, y: y + bh / 2 + 3, fill: key === "Distilled_Full_Platonic_Kinematics" ? "#34d399" : "#cbd5e1", "font-size": 9.5, "text-anchor": "end", "font-weight": key === "Distilled_Full_Platonic_Kinematics" ? 700 : 400 }, label));
      svg.appendChild(svgEl("rect", { x: ml, y, width: Math.max(2, x1 - ml), height: bh, rx: 3, fill: color, "fill-opacity": key === "Distilled_Full_Platonic_Kinematics" ? 0.95 : 0.72 }));
      svg.appendChild(svgEl("text", { x: x1 + 5, y: y + bh / 2 + 3, fill: "#e2e8f0", "font-size": 9.5, "font-family": "monospace" }, pct(val, 1)));
    });
    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 4, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "middle" }, "Unseen OPTIMA Domains — Same-OP Paired Win-Rate (chance = 50%)"));
  }

  async function runInspect() {
    const op_text = $("opInput").value.trim();
    const reply_a = $("replyAInput").value.trim();
    const reply_b = $("replyBInput").value.trim();
    if (!op_text || !reply_a) return;

    const resp = await fetch("/api/belief-kinematics/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op_text, reply_a, reply_b: reply_b || null }),
    });
    const res = await resp.json();
    renderInspectResults(res);
  }

  function renderInspectResults(res) {
    const a = res.argument_a;
    const b = res.argument_b;
    const cmp = res.comparison;
    if (cmp) {
      $("verdictBar").innerHTML = `
        <strong>Zero-AI Verdict (${res.scorer_us.toFixed(1)} µs/arg):</strong>
        Platonic Kinematics predicts <strong>Challenger ${cmp.kinematics_winner}</strong>
        (margin <code>${cmp.kinematics_margin >= 0 ? "+" : ""}${cmp.kinematics_margin.toFixed(3)}</code>,
        P(A wins)=<strong>${pct(cmp.kinematics_win_prob_a)}</strong>) ·
        Challenger A logit <code>${a.kinematics.logit}</code> vs. B logit <code>${b.kinematics.logit}</code> ·
        Tan2016 Lexical predicts <strong>${cmp.tan2016_winner}</strong> (margin <code>${cmp.tan2016_margin >= 0 ? "+" : ""}${cmp.tan2016_margin.toFixed(3)}</code>)
      `;
    } else {
      $("verdictBar").innerHTML = `
        <strong>Zero-AI Score (${res.scorer_us.toFixed(1)} µs):</strong>
        Logit <code>${a.kinematics.logit}</code> · Persuasion Probability <strong>${pct(a.kinematics.prob)}</strong> ·
        ${a.kinematics.n_sentences} sentences analyzed
      `;
    }

    // Progressive sentence-by-sentence curve
    const svg = $("curveSvg");
    clearSvg(svg);
    const W = 480, H = 190, ml = 44, mr = 16, mt = 18, mb = 28;
    const pw = W - ml - mr, ph = H - mt - mb;
    const ca = a.prefix_curve || [];
    const cb = b ? (b.prefix_curve || []) : [];
    const vals = [...ca.map((x) => x.logit), ...cb.map((x) => x.logit), 0];
    const yMin = Math.min(...vals) - 0.15, yMax = Math.max(...vals) + 0.15;
    const sx = (u) => ml + u * pw;
    const sy = (y) => mt + ph - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

    svg.appendChild(svgEl("line", { x1: ml, y1: sy(0), x2: W - mr, y2: sy(0), stroke: "rgba(148,163,184,0.3)", "stroke-dasharray": "3,3" }));
    if (cb.length) {
      svg.appendChild(svgEl("polyline", { points: cb.map((p) => `${sx(p.u).toFixed(1)},${sy(p.logit).toFixed(1)}`).join(" "), fill: "none", stroke: "#f87171", "stroke-width": 2 }));
    }
    if (ca.length) {
      svg.appendChild(svgEl("polyline", { points: ca.map((p) => `${sx(p.u).toFixed(1)},${sy(p.logit).toFixed(1)}`).join(" "), fill: "none", stroke: "#34d399", "stroke-width": 2.4 }));
    }
    svg.appendChild(svgEl("text", { x: ml + pw / 2, y: H - 5, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "middle" }, "Normalized Argument Arc u = t / T (Green: A, Red: B)"));

    // Per-peel contribution bars
    const csvg = $("contribSvg");
    clearSvg(csvg);
    const pa = a.kinematics.peel_contributions || [];
    const pb = b ? (b.kinematics.peel_contributions || []) : [];
    const maxAbs = Math.max(0.25, ...pa.map((x) => Math.abs(x.contribution)), ...pb.map((x) => Math.abs(x.contribution)));
    const cw = 480, ch = 190, cml = 168, cmr = 16, cmt = 14, cmb = 24;
    const cpw = cw - cml - cmr, cph = ch - cmt - cmb;
    const x0 = cml + cpw / 2;
    const csx = (v) => x0 + (v / maxAbs) * (cpw / 2);
    csvg.appendChild(svgEl("line", { x1: x0, y1: cmt, x2: x0, y2: cmt + cph, stroke: "rgba(148,163,184,0.4)" }));
    const rh = cph / Math.max(1, pa.length);
    pa.forEach((p, i) => {
      const y = cmt + i * rh + 4;
      const bh = Math.max(6, (rh - 10) / (pb.length ? 2 : 1));
      csvg.appendChild(svgEl("text", { x: cml - 6, y: y + rh / 2 - 2, fill: "#cbd5e1", "font-size": 9.2, "text-anchor": "end" }, `P${p.peel}: ${p.operator_name.slice(0, 26)}`));
      const xa = csx(p.contribution);
      csvg.appendChild(svgEl("rect", { x: Math.min(x0, xa), y, width: Math.max(2, Math.abs(xa - x0)), height: bh, rx: 2, fill: "#34d399" }));
      if (pb[i]) {
        const xb = csx(pb[i].contribution);
        csvg.appendChild(svgEl("rect", { x: Math.min(x0, xb), y: y + bh + 2, width: Math.max(2, Math.abs(xb - x0)), height: bh, rx: 2, fill: "#f87171" }));
      }
    });

    const renderSents = (elId, sents) => {
      $(elId).innerHTML = (sents || []).map((s) => `
        <div class="sent-card">
          <div class="sent-meta">
            <span class="chip">s${s.t} (${s.phase})</span>
            ${(s.tags || []).map((t) => `<span class="tag ${t}">${t.replaceAll("_", " ")}</span>`).join("")}
          </div>
          <div>${esc(s.text)}</div>
        </div>
      `).join("");
    };
    renderSents("sentsAList", a.kinematics.sentences);
    renderSents("sentsBList", b ? b.kinematics.sentences : []);
  }

  // -------------------------------------------------------------------------
  // PANEL 4: Platonic Coordinate Equation & Zero-Shot Cross-Species Transfer
  // -------------------------------------------------------------------------
  let PW_DATA = null;

  function renderPwTransferMatrix(pw) {
    const grid = $("pwTransferMatrix");
    if (!grid) return;
    const tm = pw.transfer_matrix || {};
    const cellHtml = (plat, ctrl, cls, badge) => {
      const pAll = plat?.heldout_all?.paired_win_rate;
      const pVal = plat?.discovery_val?.paired_win_rate;
      const pOpt = plat?.optima?.paired_win_rate;
      const cAll = ctrl?.heldout_all?.paired_win_rate;
      const pa = plat?.parkinsons_a?.paired_win_rate;
      const pb = plat?.parkinsons_b?.paired_win_rate;
      const deltaPp = pAll != null && cAll != null ? (pAll - cAll) * 100 : null;
      return `
        <div class="tm-cell ${cls}">
          <div class="tm-main">${pct(pAll, 1)} <span style="font-size:10px;font-weight:600;color:#94a3b8">${badge}</span></div>
          <div class="tm-sub">Val <b>${pct(pVal, 1)}</b> · OPTIMA <b>${pct(pOpt, 1)}</b> · W=${plat?.n_weights ?? "—"}</div>
          <div class="tm-sub">ParkA ${pct(pa, 1)} · ParkB ${pct(pb, 1)}</div>
          <div class="tm-ctrl">Non-Platonic: ${pct(cAll, 1)} ${deltaPp != null ? `<strong>(${deltaPp >= 0 ? "+" : ""}${deltaPp.toFixed(1)} pp)</strong>` : ""}</div>
        </div>
      `;
    };
    grid.innerHTML = `
      <div class="tm-head">Train ↓ / Eval →</div>
      <div class="tm-head" style="color:var(--qwen)">Eval on Qwen3-4B (L20)</div>
      <div class="tm-head" style="color:var(--granite)">Eval on Granite-3.1-2B (L22)</div>
      <div class="tm-row-label" style="border-left:3px solid var(--qwen)">Fit 100% on Qwen3-4B<small>Discovery-Train only</small></div>
      ${cellHtml(tm.qwen_to_qwen, tm.nonplat_qwen_to_qwen, "within", "Within")}
      ${cellHtml(tm.qwen_to_granite, tm.nonplat_qwen_to_granite, "transfer", "Zero-Shot Q→G")}
      <div class="tm-row-label" style="border-left:3px solid var(--granite)">Fit 100% on Granite-2B<small>Discovery-Train only</small></div>
      ${cellHtml(tm.granite_to_qwen, tm.nonplat_granite_to_qwen, "transfer", "Zero-Shot G→Q")}
      ${cellHtml(tm.granite_to_granite, tm.nonplat_granite_to_granite, "within", "Within")}
    `;
  }

  function renderPwGapChart(pw) {
    const svg = $("pwGapSvg");
    if (!svg) return;
    clearSvg(svg);
    const bm = pw.benchmark || {};
    const rows = [
      ["Distilled_Stdlib_Regex_v1", "Regex v1 (7w)", "#f87171"],
      ["WhiteBox_4Scalar_Kinematics", "4-Scalar K1..K4", "#94a3b8"],
      ["Tier1_WhiteBox_Velocity_Operators", "Tier-1 Velocity (6w)", "#fb923c"],
      ["Baseline_Tan2016_Lexical", "Tan2016 Lexical*", "#fbbf24"],
      ["ZeroShot_Transfer_Granite_to_Qwen3", "Zero-Shot G→Q (8w)", "#c084fc"],
      ["ZeroShot_Transfer_Qwen3_to_Granite", "Zero-Shot Q→G (12w)", "#60a5fa"],
      ["Tier2_WhiteBox_Platonic_Consensus", "Tier-2 Platonic (10w)", "#34d399"],
      ["BlackBox_4608D_Consensus_Teacher", "4,608-D Teacher", "#e2e8f0"],
    ];
    const W = 480, H = 235, ml = 132, mr = 48, mt = 14, mb = 28;
    const plotW = W - ml - mr, plotH = H - mt - mb;
    const xMin = 0.38, xMax = 0.68;
    const sx = (v) => ml + Math.max(0, Math.min(1, (v - xMin) / (xMax - xMin))) * plotW;

    [0.40, 0.50, 0.60, 0.65].forEach((g) => {
      const gx = sx(g);
      svg.appendChild(svgEl("line", {
        x1: gx, y1: mt, x2: gx, y2: mt + plotH,
        stroke: g === 0.50 ? "rgba(248,113,113,0.5)" : "rgba(148,163,184,0.16)",
        "stroke-dasharray": g === 0.50 ? "4,3" : "2,2",
      }));
      svg.appendChild(svgEl("text", { x: gx, y: mt + plotH + 13, fill: "#94a3b8", "font-size": 9, "text-anchor": "middle" }, `${Math.round(g * 100)}%`));
    });

    const rh = plotH / rows.length;
    rows.forEach(([key, label, col], i) => {
      const r = bm[key];
      if (!r) return;
      const y = mt + i * rh;
      const wrAll = r.heldout_all?.paired_win_rate ?? 0.5;
      const wrVal = r.discovery_val?.paired_win_rate ?? 0.5;
      const wrOpt = r.optima?.paired_win_rate ?? 0.5;
      svg.appendChild(svgEl("text", { x: ml - 6, y: y + rh * 0.62, fill: key === "Tier2_WhiteBox_Platonic_Consensus" ? "#34d399" : "#cbd5e1", "font-size": 9.3, "font-weight": key.includes("Tier2") ? "700" : "500", "text-anchor": "end" }, label));
      // Held-out All-418 solid bar
      svg.appendChild(svgEl("rect", {
        x: ml, y: y + 4, width: Math.max(2, sx(wrAll) - ml), height: Math.max(7, rh - 10), rx: 3, fill: col, "fill-opacity": key.includes("BlackBox") ? 0.45 : 0.82,
      }));
      // Val gold dot & OPTIMA white ring markers
      svg.appendChild(svgEl("circle", { cx: sx(wrOpt), cy: y + rh * 0.48, r: 3.1, fill: "#080d16", stroke: "#ffffff", "stroke-width": 1.3 }));
      svg.appendChild(svgEl("circle", { cx: sx(wrVal), cy: y + rh * 0.48, r: 2.6, fill: "#fbbf24" }));
      svg.appendChild(svgEl("text", { x: W - 6, y: y + rh * 0.62, fill: "#e2e8f0", "font-size": 9.2, "font-family": "ui-monospace,monospace", "text-anchor": "end" }, `${(wrAll * 100).toFixed(1)}%`));
    });
    svg.appendChild(svgEl("text", { x: W / 2, y: H - 4, fill: "#94a3b8", "font-size": 8.6, "text-anchor": "middle" }, "Bars: All-418 · White ring: OPTIMA (246) · Gold dot: Val (172) · *Tan2016 fails ParkA 72.8%"));
  }

  function renderPwCard(idx) {
    if (!PW_DATA) return;
    const cards = PW_DATA.operator_cards_tier2 || [];
    const c = cards[idx];
    if (!c) return;
    document.querySelectorAll("#pwCardTabs .peel-tab").forEach((b, i) => b.classList.toggle("active", i === idx));

    $("pwCardTitle").textContent = `T${String(c.term_idx).padStart(2, "0")} · ${c.human_name}`;
    $("pwCardWeightBadge").textContent = `w = ${c.weight >= 0 ? "+" : ""}${Number(c.weight).toFixed(4)} (${c.family})`;
    $("pwCardSummary").textContent = c.summary || "";

    $("pwCardChips").innerHTML = [
      `feature: ${c.feature}`,
      `r_val(Q,G): ${c.val_ab_corr >= 0 ? "+" : ""}${Number(c.val_ab_corr).toFixed(3)}`,
      `stab: ${pct(c.bootstrap_sign_stability, 0)}`,
      `κ peak: ${Number(c.kappa_peak_ratio).toFixed(2)}× @ ${Number(c.kink_x).toFixed(2)} (q50=${Number(c.median_x).toFixed(2)})`,
      `co-active ≥2.5σ: ${c.coactive_25sd_count}`,
    ].map((t) => `<span class="chip">${esc(t)}</span>`).join("");

    const tel = c.diff_telemetry || {};
    $("pwCardTelemetry").innerHTML = Object.entries(tel).slice(0, 6).map(([k, v]) => {
      const val = Number(v);
      return `<div class="pw-tel-row"><span>${esc(k.replaceAll("_", " "))}</span><span style="color:${val >= 0 ? "var(--platonic)" : "var(--tan)"}">${val >= 0 ? "+" : ""}${val.toFixed(3)}</span></div>`;
    }).join("");

    const renderTrans = (list) => (list || []).slice(0, 3).map((ex) => `
      <li>
        <span class="pw-trans-meta">Q=${Number(ex.z_qwen) >= 0 ? "+" : ""}${Number(ex.z_qwen).toFixed(2)}σ · G=${Number(ex.z_granite) >= 0 ? "+" : ""}${Number(ex.z_granite).toFixed(2)}σ · ${esc((ex.op_title || "").slice(0, 44))}</span>
        <span>“${esc((ex.prev_sentence || "").slice(0, 95))}” <b>→</b> “${esc((ex.curr_sentence || "").slice(0, 95))}”</span>
      </li>
    `).join("") || "<li>No co-active transitions</li>";
    $("pwCardPosList").innerHTML = renderTrans(c.pos_transitions);
    $("pwCardNegList").innerHTML = renderTrans(c.neg_transitions);
  }

  function renderPwDecomp(idx) {
    if (!PW_DATA) return;
    const decomps = PW_DATA.optima_decompositions || [];
    const d = decomps[idx];
    if (!d) return;

    $("pwDecompTitle").textContent = `[${d.conversation_id} · ${d.domain.replaceAll("_", " ")}] ${d.op_title}`;
    $("pwDecompMargins").textContent = `Consensus Δ=${d.consensus_margin >= 0 ? "+" : ""}${d.consensus_margin.toFixed(3)} (${d.correct_consensus ? "WIN" : "MISS"}) · Qwen Δ=${d.qwen_margin >= 0 ? "+" : ""}${d.qwen_margin.toFixed(3)} · Granite Δ=${d.granite_margin >= 0 ? "+" : ""}${d.granite_margin.toFixed(3)}`;
    $("pwDecompVerdict").textContent = d.correct_consensus ? "✓ Correct on Consensus, Qwen & Granite" : "✗ Missed (Consistent across models)";

    const svg = $("pwDecompSvg");
    clearSvg(svg);
    const terms = (d.terms || []).slice(0, 10);
    const maxAbs = Math.max(0.08, ...terms.map((t) => Math.abs(t.delta_contrib)));
    const W = 480, H = 215, ml = 148, mr = 46, mt = 10, mb = 22;
    const pw = W - ml - mr, ph = H - mt - mb;
    const x0 = ml + pw / 2;
    const sx = (v) => x0 + (v / maxAbs) * (pw / 2);
    svg.appendChild(svgEl("line", { x1: x0, y1: mt, x2: x0, y2: mt + ph, stroke: "rgba(148,163,184,0.45)" }));

    const rh = ph / Math.max(1, terms.length);
    terms.forEach((t, i) => {
      const y = mt + i * rh;
      const x1 = sx(t.delta_contrib);
      const col = t.delta_contrib >= 0 ? "#34d399" : "#f87171";
      svg.appendChild(svgEl("text", { x: ml - 6, y: y + rh * 0.68, fill: "#cbd5e1", "font-size": 9.2, "text-anchor": "end", "font-family": "ui-monospace,monospace" }, t.feature));
      svg.appendChild(svgEl("rect", {
        x: Math.min(x0, x1), y: y + 3, width: Math.max(2, Math.abs(x1 - x0)), height: Math.max(7, rh - 6), rx: 2, fill: col, "fill-opacity": 0.85,
      }));
      svg.appendChild(svgEl("text", {
        x: t.delta_contrib >= 0 ? x1 + 4 : x1 - 4,
        y: y + rh * 0.68,
        fill: col,
        "font-size": 8.8,
        "font-family": "ui-monospace,monospace",
        "text-anchor": t.delta_contrib >= 0 ? "start" : "end",
      }, `${t.delta_contrib >= 0 ? "+" : ""}${t.delta_contrib.toFixed(3)}`));
    });
    svg.appendChild(svgEl("text", { x: x0, y: H - 5, fill: "#94a3b8", "font-size": 8.8, "text-anchor": "middle" }, "Term Contribution w_j · (φ_j(Win) − φ_j(Lose))"));

    const top3 = terms.slice(0, 3).map((t) =>
      `<span class="chip">${esc(t.feature)} (${t.delta_contrib >= 0 ? "+" : ""}${t.delta_contrib.toFixed(3)})</span>`
    ).join(" ");
    $("pwDecompText").innerHTML = `
      <div class="meta-chips">${top3}</div>
      <div class="pw-quote-box win"><strong>Δ-Winning Reply Preview</strong>${esc((d.win_preview || "").slice(0, 260))}…</div>
      <div class="pw-quote-box lose"><strong>0-Δ Losing Reply Preview</strong>${esc((d.lose_preview || "").slice(0, 260))}…</div>
    `;
  }

  function renderPlatonicWhiteboxPanel(pw) {
    const sec = $("panelPlatonicWhitebox");
    if (!sec) return;
    if (!pw || !pw.benchmark) {
      sec.style.display = "none";
      return;
    }
    PW_DATA = pw;
    const retAll = pw.teacher_retention?.tier2_cons_heldout_all;
    const q2g = pw.benchmark?.ZeroShot_Transfer_Qwen3_to_Granite?.heldout_all?.paired_win_rate;
    const g2q = pw.benchmark?.ZeroShot_Transfer_Granite_to_Qwen3?.heldout_all?.paired_win_rate;
    $("pwRetentionPill").textContent = `10w Teacher Retention: ${pct(retAll, 1)}`;
    $("pwTransferPill").textContent = `Zero-Shot Q→G ${pct(q2g, 1)} · G→Q ${pct(g2q, 1)}`;
    $("pwPerfPill").textContent = `0 LLMs · ${pw.elapsed_seconds}s · ${pw.peak_rss_gb} GB RSS`;
    $("pwFormulaCode").textContent = pw.equations?.tier2_consensus || "—";

    renderPwTransferMatrix(pw);
    renderPwGapChart(pw);

    const tabs = $("pwCardTabs");
    tabs.innerHTML = "";
    (pw.operator_cards_tier2 || []).forEach((c, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "peel-tab" + (i === 0 ? " active" : "");
      btn.textContent = `T${String(c.term_idx).padStart(2, "0")}: ${c.feature} (${c.weight >= 0 ? "+" : ""}${Number(c.weight).toFixed(2)})`;
      btn.addEventListener("click", () => renderPwCard(i));
      tabs.appendChild(btn);
    });
    if ((pw.operator_cards_tier2 || []).length) renderPwCard(0);

    const sel = $("pwDecompSelect");
    sel.innerHTML = "";
    (pw.optima_decompositions || []).forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `[${d.conversation_id}] ${d.op_title.slice(0, 48)} (Δ=${d.consensus_margin >= 0 ? "+" : ""}${d.consensus_margin.toFixed(2)})`;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", () => renderPwDecomp(Number(sel.value)));
    if ((pw.optima_decompositions || []).length) renderPwDecomp(0);
  }

  async function init() {
    const resp = await fetch("/api/belief-kinematics/summary");
    SUMMARY = await resp.json();
    renderKPIs(SUMMARY);
    renderPlatonicMatrix(SUMMARY);
    renderLawsCards(SUMMARY);
    renderBenchmark(SUMMARY);
    renderPlatonicWhiteboxPanel(SUMMARY.platonic_whitebox);

    // Polar trace selector
    const traces = SUMMARY.ui_polar_traces || [];
    const pSel = $("polarSelect");
    traces.forEach((tr, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `[${tr.domain.split("_")[0]}] ${tr.op_title.slice(0, 48)}`;
      pSel.appendChild(opt);
    });
    pSel.addEventListener("change", () => renderPolarTrajectory(traces[Number(pSel.value)]));
    if (traces.length) renderPolarTrajectory(traces[0]);

    // Peel tabs
    const tabs = $("peelTabs");
    (SUMMARY.bound_platonic_peels || []).forEach((b, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "peel-tab" + (i === 0 ? " active" : "");
      btn.textContent = `Peel ${b.peel}: ${(b.operator_name || b.feature).slice(0, 32)}`;
      btn.addEventListener("click", () => renderPeel(i));
      tabs.appendChild(btn);
    });
    if ((SUMMARY.bound_platonic_peels || []).length) renderPeel(0);

    // Sandbox presets
    const presets = SUMMARY.ui_optima_presets || [];
    const preSel = $("presetSelect");
    presets.forEach((pr, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = `[${pr.domain.split("_")[0]}] ${pr.op_title.slice(0, 46)} (Δ=${pr.distilled_margin >= 0 ? "+" : ""}${pr.distilled_margin})`;
      preSel.appendChild(opt);
    });
    const loadPreset = (i) => {
      const pr = presets[i];
      if (!pr) return;
      $("opInput").value = pr.op_text;
      $("replyAInput").value = pr.win_text;
      $("replyBInput").value = pr.lose_text;
      runInspect();
    };
    preSel.addEventListener("change", () => loadPreset(Number(preSel.value)));
    $("runInspectBtn").addEventListener("click", runInspect);
    if (presets.length) loadPreset(0);
  }

  init().catch((err) => {
    console.error("Belief Kinematics Lab init error:", err);
  });
})();
