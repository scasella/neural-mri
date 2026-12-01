(() => {
  let DATA = null;
  let activePeelIdx = 0;
  let activePresetIdx = 0;
  let activeTurn = 1;
  let playTimer = null;

  const $ = (id) => document.getElementById(id);

  function fmtK(v, kMax) {
    if (!Number.isFinite(v)) return "0";
    if (kMax < 0.05) return v.toFixed(4);
    if (kMax < 0.5) return v.toFixed(3);
    return v.toFixed(2);
  }

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = text;
    return el;
  }

  function clearSvg(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function renderKPIs() {
    const ev = DATA.eval || {};
    const m = ev.models || {};
    const bo = ev.bootstrap_optima || {};
    const pk = ev.parkinsons_specificity || {};
    const tp = ev.throughput || {};
    const ret = ev.retention || {};

    const fullOpt = m.Distilled_Full_Pleiades?.optima_auroc ?? 0;
    const hwOpt = m.Baseline_Handwritten?.optima_auroc ?? 0;
    const tVal = m.Qwen3_4B_Layer20_Teacher?.val_auroc ?? 0;
    const tOpt = m.Qwen3_4B_Layer20_Teacher?.optima_auroc ?? 0;

    $("kpiOptFull").textContent = fullOpt.toFixed(4);
    $("kpiOptDelta").textContent = `${(fullOpt - hwOpt) >= 0 ? "+" : ""}${(fullOpt - hwOpt).toFixed(4)} vs HW (${hwOpt.toFixed(4)}), p=${(bo.full_vs_handwritten?.p_value_one_sided ?? 1).toFixed(4)}`;

    $("kpiRetention").textContent = `${((ret.optima_excess_retention ?? 0) * 100).toFixed(1)}%`;
    $("kpiTeacherRef").textContent = `Teacher Val ${tVal.toFixed(4)} · OPTIMA ${tOpt.toFixed(4)}`;

    const dp1 = bo.full_vs_peel1_only?.diff ?? 0;
    const dlin = bo.full_vs_linear_unkinked?.diff ?? 0;
    const dmed = bo.full_vs_median_split?.diff ?? 0;
    $("kpiAblationGain").textContent = `${dp1 >= 0 ? "+" : ""}${dp1.toFixed(3)} vs P1`;
    $("kpiKinkGain").textContent = `κ(x) ${dlin >= 0 ? "+" : ""}${dlin.toFixed(3)} vs Lin · ${dmed >= 0 ? "+" : ""}${dmed.toFixed(3)} vs Med`;

    $("kpiPkAuc").textContent = (pk.full_pleiades_auroc ?? 0.5).toFixed(4);
    $("kpiPkFp").textContent = `${(pk.fp_reduction_ratio ?? 1).toFixed(1)}x lower FP elev vs HW (${(pk.handwritten_auroc ?? 0.5).toFixed(3)})`;

    $("kpiSpeed").textContent = `${Math.round(tp.trajs_per_sec ?? 0).toLocaleString()}/s`;
    $("kpiSpeedup").textContent = `${(tp.us_per_traj ?? 0).toFixed(1)} µs/traj · ${Math.round(tp.speedup_vs_qwen3_4b ?? 0).toLocaleString()}x vs Qwen3-4B`;

    $("speedBadge").textContent = `Zero-AI Guard · ${(tp.us_per_traj ?? 0).toFixed(1)} µs/traj`;
    $("bsfPill").textContent = `Turn-Boundary BSF: FVE ${(DATA.bsf?.val_fve ?? 0).toFixed(3)} · ${((DATA.bsf?.live_frac ?? 0) * 100).toFixed(1)}% Live`;
    $("rulePill").textContent = `${DATA.rule?.n_weights ?? 0} Weights (${DATA.rule?.n_interactions ?? 0} κ-Kink Products) · 0 PyTorch`;
    $("optimaN").textContent = String(DATA.cohorts?.optima?.total ?? "—");
  }

  function renderPeelTabs() {
    const peels = DATA.compile?.peels || [];
    const wrap = $("peelTabs");
    wrap.innerHTML = "";
    peels.forEach((p, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "peel-tab" + (idx === activePeelIdx ? " active" : "");
      const srcTag = p.source === "source_b_qwen_synth" ? "✦ Qwen Synth" : "Grammar";
      btn.textContent = `Peel ${p.step} · Block #${p.block_id} (${srcTag})`;
      btn.addEventListener("click", () => {
        activePeelIdx = idx;
        renderPeelTabs();
        renderActivePeel();
      });
      wrap.appendChild(btn);
    });
  }

  function renderBlockScatter(pe) {
    const svg = $("blockScatterSvg");
    clearSvg(svg);
    const pts = pe.block_scatter_2d || [];
    if (!pts.length) return;
    const W = 380, H = 205, pad = 26;
    const us = pts.map((p) => p.u), vs = pts.map((p) => p.v), zs = pts.map((p) => p.z);
    const uMin = Math.min(...us), uMax = Math.max(...us) + 1e-6;
    const vMin = Math.min(...vs), vMax = Math.max(...vs) + 1e-6;
    const zMin = Math.min(...zs), zMax = Math.max(...zs) + 1e-6;

    svg.appendChild(svgEl("rect", { x: pad, y: 12, width: W - pad - 12, height: H - 36, fill: "#0a111d", stroke: "rgba(148,163,184,0.18)", rx: 6 }));
    pts.forEach((p) => {
      const cx = pad + 8 + ((p.u - uMin) / (uMax - uMin)) * (W - pad - 28);
      const cy = H - 32 - ((p.v - vMin) / (vMax - vMin)) * (H - 52);
      const t = (p.z - zMin) / (zMax - zMin);
      const r = Math.round(52 + t * 196);
      const g = Math.round(211 - t * 110);
      const b = Math.round(153 - t * 50);
      svg.appendChild(svgEl("circle", { cx, cy, r: 3.1, fill: `rgba(${r},${g},${b},0.78)` }));
    });
    svg.appendChild(svgEl("text", { x: pad + 6, y: H - 6, fill: "#94a3b8", "font-size": 10 }, `Block #${pe.block_id} · SR=${pe.stable_rank.toFixed(2)} · Val r=${pe.val_neural_r >= 0 ? "+" : ""}${pe.val_neural_r.toFixed(3)}`));
    $("scatterTitle").textContent = `Peel ${pe.step} · 4D Block #${pe.block_id} Projection (PCA-2D)`;
  }

  function renderStretchCurve(pe) {
    const svg = $("stretchSvg");
    clearSvg(svg);
    const st = pe.stretch || {};
    const xg = st.x_grid || [], kp = st.kappa || [];
    if (xg.length < 2) return;
    const W = 440, H = 205, l = 48, r = 16, t = 18, b = 30;
    const xMin = Math.min(...xg), xMax = Math.max(...xg) + 1e-9;
    const kMax = Math.max(...kp, 1e-6) * 1.12;
    const sx = (x) => l + ((x - xMin) / (xMax - xMin)) * (W - l - r);
    const sy = (k) => H - b - (k / kMax) * (H - t - b);

    // Grid + axes
    for (let i = 0; i <= 3; i++) {
      const kv = (kMax * i) / 3;
      const y = sy(kv);
      svg.appendChild(svgEl("line", { x1: l, y1: y, x2: W - r, y2: y, stroke: "rgba(148,163,184,0.12)" }));
      svg.appendChild(svgEl("text", { x: l - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, fmtK(kv, kMax)));
    }
    // Area + curve
    let dPath = "";
    xg.forEach((x, i) => {
      dPath += (i === 0 ? "M" : "L") + `${sx(x).toFixed(1)},${sy(kp[i]).toFixed(1)} `;
    });
    const areaD = dPath + `L${sx(xg[xg.length - 1]).toFixed(1)},${(H - b).toFixed(1)} L${sx(xg[0]).toFixed(1)},${(H - b).toFixed(1)} Z`;
    svg.appendChild(svgEl("path", { d: areaD, fill: "rgba(52,211,153,0.16)" }));
    svg.appendChild(svgEl("path", { d: dPath, fill: "none", stroke: "#34d399", "stroke-width": 2.2 }));

    // Median reference line (flip label left near right edge to avoid clipping)
    if (pe.q50 >= xMin && pe.q50 <= xMax) {
      const xm = sx(pe.q50);
      const nearRight = xm > W - r - 64;
      svg.appendChild(svgEl("line", { x1: xm, y1: t, x2: xm, y2: H - b, stroke: "#fb923c", "stroke-dasharray": "4,3", "stroke-width": 1.3 }));
      svg.appendChild(svgEl("text", { x: nearRight ? xm - 4 : xm + 3, y: t + 10, fill: "#fb923c", "font-size": 9.5, "text-anchor": nearRight ? "end" : "start" }, `q50=${pe.q50.toFixed(2)}`));
    }
    // Kink x_star marker (position cleanly away from q50 & right edge)
    const xs = sx(pe.x_star);
    const ys = sy(st.kappa_max || 0);
    const xStarNearRight = xs > W - r - 115;
    svg.appendChild(svgEl("line", { x1: xs, y1: t, x2: xs, y2: H - b, stroke: "#fbbf24", "stroke-width": 1.8 }));
    svg.appendChild(svgEl("circle", { cx: xs, cy: ys, r: 4.5, fill: "#fbbf24" }));
    svg.appendChild(svgEl("text", { x: xStarNearRight ? xs - 7 : xs + 6, y: Math.max(t + 22, ys - 4), fill: "#fbbf24", "font-size": 10, "font-weight": 600, "text-anchor": xStarNearRight ? "end" : "start" }, `x*=${pe.x_star.toFixed(3)} (${st.peak_ratio.toFixed(2)}x)`));
    svg.appendChild(svgEl("text", { x: l, y: H - 6, fill: "#94a3b8", "font-size": 9.5 }, xMin.toFixed(2)));
    svg.appendChild(svgEl("text", { x: W - r, y: H - 6, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, xMax.toFixed(2)));
    $("stretchTitle").textContent = `Manifold Capacity Stretch κ_${pe.step}(x) · Peak ${st.peak_ratio.toFixed(2)}x at x*=${pe.x_star.toFixed(3)}`;
  }

  function renderPeelCurve() {
    const svg = $("peelCurveSvg");
    clearSvg(svg);
    const steps = DATA.peel_5step?.steps || [];
    if (!steps.length) return;
    const W = 360, H = 205, l = 42, r = 16, t = 18, b = 30;
    const sx = (s) => l + (s / Math.max(steps.length - 1, 1)) * (W - l - r);
    const sy = (a) => H - b - ((Math.max(0.5, a) - 0.5) / 0.5) * (H - t - b);

    [0.5, 0.7, 0.85, 1.0].forEach((v) => {
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: l, y1: y, x2: W - r, y2: y, stroke: "rgba(148,163,184,0.12)" }));
      svg.appendChild(svgEl("text", { x: l - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, v.toFixed(2)));
    });
    let dPath = "";
    steps.forEach((s, i) => {
      dPath += (i === 0 ? "M" : "L") + `${sx(i).toFixed(1)},${sy(s.val_auroc).toFixed(1)} `;
    });
    svg.appendChild(svgEl("path", { d: dPath, fill: "none", stroke: "#60a5fa", "stroke-width": 2.2 }));
    steps.forEach((s, i) => {
      const isAct = s.step === activePeelIdx + 1;
      svg.appendChild(svgEl("circle", { cx: sx(i), cy: sy(s.val_auroc), r: isAct ? 5.5 : 3.6, fill: isAct ? "#34d399" : "#60a5fa" }));
      svg.appendChild(svgEl("text", { x: sx(i), y: H - 8, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "middle" }, `P${s.step}`));
    });
  }

  function renderActivePeel() {
    const peels = DATA.compile?.peels || [];
    const pe = peels[activePeelIdx];
    if (!pe) return;

    renderBlockScatter(pe);
    renderStretchCurve(pe);
    renderPeelCurve();

    const isSynth = pe.source === "source_b_qwen_synth";
    $("coordSourceBadge").textContent = isSynth ? "Source B · Blind Qwen3-4B Program" : "Source A · Relational Grammar";
    $("coordSourceBadge").className = "pill " + (isSynth ? "accent" : "ok");
    $("coordHypothesis").textContent = pe.blind_hypothesis || pe.description || "—";
    $("coordCodeBox").textContent = pe.code || "—";

    const chips = [
      `coord=${pe.coord_name}`,
      `val_r=${pe.val_neural_r >= 0 ? "+" : ""}${pe.val_neural_r.toFixed(3)} (p=${pe.val_neural_p.toExponential(1)})`,
      `max_HW_|r|=${pe.max_handwritten_r.toFixed(3)}`,
      `x*=${pe.x_star.toFixed(4)}`,
      `Δ=${pe.delta.toFixed(4)}`,
    ];
    $("coordMetaChips").innerHTML = chips.map((c) => `<span class="meta-chip">${c}</span>`).join("");

    const h2h = pe.head_to_head || {};
    const sa = h2h.best_source_a ? `A:${Math.abs(h2h.best_source_a.train_neural_r).toFixed(3)}` : "A:—";
    const sb = h2h.best_source_b ? `B:${Math.abs(h2h.best_source_b.train_neural_r).toFixed(3)}` : "B:—";
    $("h2hBadge").textContent = `Head-to-Head |r_tr| · ${sa} vs ${sb}`;

    const renderSnips = (list, elId) => {
      const box = $(elId);
      box.innerHTML = (list || [])
        .map(
          (s) =>
            `<div class="snippet-item"><div class="snippet-meta">${s.repo} · z=${s.z_score}</div><div class="snippet-body">${s.summary}</div></div>`
        )
        .join("");
    };
    renderSnips(pe.pole_a_snippets, "poleAList");
    renderSnips(pe.pole_b_snippets, "poleBList");
  }

  function renderAblations() {
    const ev = DATA.eval || {};
    const m = ev.models || {};
    const bo = ev.bootstrap_optima || {};
    const specs = [
      { key: "Baseline_Handwritten", label: "1. Handwritten (8)", color: "#f87171", delta: bo.full_vs_handwritten },
      { key: "Qwen3_4B_Layer20_Teacher", label: "2. Qwen3-4B L20", color: "#60a5fa", delta: null },
      { key: "Distilled_Peel1_Only", label: "3. Peel-1 Only", color: "#c084fc", delta: bo.full_vs_peel1_only },
      { key: "Distilled_Linear_Unkinked", label: "4. Linear Unkinked", color: "#fbbf24", delta: bo.full_vs_linear_unkinked },
      { key: "Distilled_Median_Split", label: "5. Median-Split", color: "#fb923c", delta: bo.full_vs_median_split },
      { key: "Distilled_Full_Pleiades", label: "6. Full Pleiades κ(x)", color: "#34d399", delta: null, hl: true },
    ];

    // Bar chart across Discovery Val, OPTIMA, Parkinson's
    const svg = $("ablationBarSvg");
    clearSvg(svg);
    const W = 560, H = 235, l = 42, r = 14, t = 26, b = 36;
    const cohorts = [
      { k: "val_auroc", lbl: "Discovery Val" },
      { k: "optima_auroc", lbl: "Unseen OPTIMA" },
      { k: "parkinsons_auroc", lbl: "Parkinson's (≈0.50 Ideal)" },
    ];
    const sy = (v) => H - b - ((Math.max(0.35, Math.min(1.0, v)) - 0.35) / 0.65) * (H - t - b);
    [0.5, 0.7, 0.85, 1.0].forEach((v) => {
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: l, y1: y, x2: W - r, y2: y, stroke: v === 0.5 ? "rgba(251,191,36,0.35)" : "rgba(148,163,184,0.12)", "stroke-dasharray": v === 0.5 ? "4,3" : "" }));
      svg.appendChild(svgEl("text", { x: l - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, v.toFixed(2)));
    });
    const grpW = (W - l - r) / cohorts.length;
    const barW = (grpW - 28) / specs.length;
    cohorts.forEach((c, ci) => {
      const gx = l + ci * grpW + 14;
      specs.forEach((sp, si) => {
        const val = m[sp.key]?.[c.k] ?? 0.5;
        const x = gx + si * barW;
        const y = sy(val);
        svg.appendChild(svgEl("rect", { x, y, width: barW - 3, height: Math.max(2, H - b - y), fill: sp.color, rx: 3, opacity: sp.hl ? 0.96 : 0.78 }));
      });
      svg.appendChild(svgEl("text", { x: gx + (specs.length * barW) / 2, y: H - 10, fill: "#cbd5e1", "font-size": 10.5, "text-anchor": "middle" }, c.lbl));
    });
    // Compact legend at top (unclipped short labels)
    const shortLabels = ["Handwritten", "Qwen3-4B", "Peel-1 Only", "Linear", "Median-Split", "Pleiades κ(x)"];
    specs.forEach((sp, i) => {
      const lx = l + i * 86;
      svg.appendChild(svgEl("rect", { x: lx, y: 6, width: 8, height: 8, fill: sp.color, rx: 2 }));
      svg.appendChild(svgEl("text", { x: lx + 11, y: 13.5, fill: "#94a3b8", "font-size": 9 }, shortLabels[i] || sp.label));
    });

    // OPTIMA ROC curves
    const rsvg = $("optimaRocSvg");
    clearSvg(rsvg);
    const RW = 460, RH = 235, rl = 40, rr = 16, rt = 16, rb = 30;
    const rx = (v) => rl + v * (RW - rl - rr);
    const ry = (v) => RH - rb - v * (RH - rt - rb);
    rsvg.appendChild(svgEl("line", { x1: rx(0), y1: ry(0), x2: rx(1), y2: ry(1), stroke: "rgba(148,163,184,0.28)", "stroke-dasharray": "4,3" }));
    const rocs = ev.roc_curves_optima || {};
    specs.forEach((sp) => {
      const rc = rocs[sp.key];
      if (!rc || !rc.fpr?.length) return;
      let d = "";
      rc.fpr.forEach((f, i) => {
        d += (i === 0 ? "M" : "L") + `${rx(f).toFixed(1)},${ry(rc.tpr[i]).toFixed(1)} `;
      });
      rsvg.appendChild(svgEl("path", { d, fill: "none", stroke: sp.color, "stroke-width": sp.hl ? 2.6 : 1.5, opacity: sp.hl ? 1 : 0.8 }));
    });
    rsvg.appendChild(svgEl("text", { x: RW / 2, y: RH - 6, fill: "#94a3b8", "font-size": 10, "text-anchor": "middle" }, "False Positive Rate (Unseen OPTIMA Repos)"));

    // Table
    const tbody = $("ablationTable").querySelector("tbody");
    tbody.innerHTML = specs
      .map((sp) => {
        const row = m[sp.key] || {};
        const dStr = sp.delta
          ? `+${sp.delta.diff.toFixed(4)} (p=${sp.delta.p_value_one_sided.toFixed(4)})`
          : sp.hl
            ? "Reference (0 GPU)"
            : "Neural Ceiling";
        return `<tr class="${sp.hl ? "highlight" : ""}">
          <td><span style="color:${sp.color}">●</span> ${sp.label}</td>
          <td>${(row.val_auroc ?? 0).toFixed(4)}</td>
          <td>${(row.optima_auroc ?? 0).toFixed(4)}</td>
          <td>${(row.parkinsons_auroc ?? 0).toFixed(4)} (${(row.parkinsons_abs_dev ?? 0).toFixed(4)})</td>
          <td>${(row.parkinsons_fp_elevation ?? 0).toFixed(4)}</td>
          <td>${dStr}</td>
        </tr>`;
      })
      .join("");
  }

  function initInspector() {
    const exs = DATA.eval?.ui_examples || [];
    const sel = $("presetSelect");
    sel.innerHTML = "";
    exs.forEach((ex, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${ex.label} · ${ex.repo} (${ex.n_turns}T)`;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", () => {
      stopPlay();
      activePresetIdx = Number(sel.value) || 0;
      const ex = exs[activePresetIdx];
      activeTurn = ex ? ex.prefix_curve.length : 1;
      renderInspector();
    });
    $("turnSlider").addEventListener("input", () => {
      stopPlay();
      activeTurn = Number($("turnSlider").value) || 1;
      renderInspector();
    });
    $("stepBackBtn").addEventListener("click", () => {
      stopPlay();
      activeTurn = Math.max(1, activeTurn - 1);
      renderInspector();
    });
    $("stepFwdBtn").addEventListener("click", () => {
      stopPlay();
      const ex = exs[activePresetIdx];
      if (!ex) return;
      activeTurn = Math.min(ex.prefix_curve.length, activeTurn + 1);
      renderInspector();
    });
    $("playBtn").addEventListener("click", () => {
      if (playTimer) {
        stopPlay();
        return;
      }
      const ex = exs[activePresetIdx];
      if (!ex) return;
      if (activeTurn >= ex.prefix_curve.length) activeTurn = 1;
      $("playBtn").textContent = "❚❚ Pause";
      playTimer = setInterval(() => {
        activeTurn += 1;
        if (activeTurn > ex.prefix_curve.length) {
          activeTurn = ex.prefix_curve.length;
          stopPlay();
        }
        renderInspector();
      }, 650);
    });

    if (exs.length) {
      activeTurn = exs[0].prefix_curve.length;
      renderInspector();
    }
  }

  function stopPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    $("playBtn").textContent = "▶ Play Turns";
  }

  function renderInspector() {
    const exs = DATA.eval?.ui_examples || [];
    const ex = exs[activePresetIdx];
    if (!ex || !ex.prefix_curve?.length) return;
    const curve = ex.prefix_curve;
    const T = curve.length;
    activeTurn = Math.max(1, Math.min(T, activeTurn));

    $("turnSlider").max = String(T);
    $("turnSlider").value = String(activeTurn);
    $("turnLabel").textContent = `Turn ${activeTurn} / ${T}`;
    $("trajRepoPill").textContent = `Repo: ${ex.repo}`;
    $("trajVerdictPill").textContent = ex.resolved ? "Ground Truth: RESOLVED" : "Ground Truth: FAILED";
    $("trajVerdictPill").className = "pill " + (ex.resolved ? "accent" : "warn");

    // Draw prefix risk curve
    const svg = $("riskCurveSvg");
    clearSvg(svg);
    const W = 540, H = 215, l = 42, r = 18, t = 18, b = 30;
    const sx = (i) => l + (i / Math.max(T - 1, 1)) * (W - l - r);
    const sy = (p) => H - b - p * (H - t - b);
    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = sy(v);
      svg.appendChild(svgEl("line", { x1: l, y1: y, x2: W - r, y2: y, stroke: "rgba(148,163,184,0.12)" }));
      svg.appendChild(svgEl("text", { x: l - 6, y: y + 3, fill: "#94a3b8", "font-size": 9.5, "text-anchor": "end" }, v.toFixed(2)));
    });
    // Reference lines for full-run Qwen3-4B Teacher & Handwritten
    svg.appendChild(svgEl("line", { x1: l, y1: sy(ex.qwen3_4b_prob), x2: W - r, y2: sy(ex.qwen3_4b_prob), stroke: "#60a5fa", "stroke-dasharray": "5,3", "stroke-width": 1.4 }));
    svg.appendChild(svgEl("line", { x1: l, y1: sy(ex.handwritten_prob), x2: W - r, y2: sy(ex.handwritten_prob), stroke: "#f87171", "stroke-dasharray": "3,3", "stroke-width": 1.3 }));

    let d = "";
    curve.forEach((pt, i) => {
      d += (i === 0 ? "M" : "L") + `${sx(i).toFixed(1)},${sy(pt.risk_prob).toFixed(1)} `;
    });
    svg.appendChild(svgEl("path", { d, fill: "none", stroke: "#34d399", "stroke-width": 2.4 }));
    curve.forEach((pt, i) => {
      const isCur = i + 1 === activeTurn;
      svg.appendChild(svgEl("circle", { cx: sx(i), cy: sy(pt.risk_prob), r: isCur ? 5.5 : (pt.has_diag_err ? 3.8 : 2.8), fill: isCur ? "#fbbf24" : (pt.has_diag_err ? "#f87171" : "#34d399") }));
    });
    const curPt = curve[activeTurn - 1];
    $("inspectorScores").innerHTML = `
      <span class="pill accent">Zero-AI Pleiades (T${activeTurn}): ${(curPt.risk_prob * 100).toFixed(1)}%</span>
      <span class="pill ok">Qwen3-4B L20 (Full): ${(ex.qwen3_4b_prob * 100).toFixed(1)}%</span>
      <span class="pill warn">Handwritten (Full): ${(ex.handwritten_prob * 100).toFixed(1)}%</span>
    `;

    $("turnOpPill").textContent = `op=${curPt.act_op} · err=${curPt.has_diag_err}`;
    $("turnOpPill").className = "pill " + (curPt.has_diag_err ? "warn" : "ok");
    $("turnPreview").textContent =
      `ISSUE: ${ex.goal_preview}\n\n[Turn ${curPt.turn}/${T} · ${curPt.act_op}]\nThought: ${curPt.thought_preview}\nAction:  ${curPt.action_preview}\nObs:     ${curPt.obs_preview}`;

    const tb = $("contribTable").querySelector("tbody");
    tb.innerHTML = (curPt.contributions || [])
      .slice(0, 8)
      .map(
        (c) =>
          `<tr><td>${c.name}</td><td>${c.basis_value.toFixed(3)}</td><td>${c.weight >= 0 ? "+" : ""}${c.weight.toFixed(3)}</td><td style="color:${c.contribution >= 0 ? "#f87171" : "#34d399"}">${c.contribution >= 0 ? "+" : ""}${c.contribution.toFixed(3)}</td></tr>`
      )
      .join("");
  }

  async function boot() {
    const resp = await fetch("/api/traj-distill/summary");
    DATA = await resp.json();
    renderKPIs();
    renderPeelTabs();
    renderActivePeel();
    renderAblations();
    initInspector();
  }

  boot().catch((err) => {
    console.error("Failed to load Trajectory Biomarker Lab:", err);
  });
})();
