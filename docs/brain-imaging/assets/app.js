/* High-Dimensional Brain Imaging: Main Visual Essay Orchestrator (index.html)
 * Uses shared WebGL2 HDR engine + parameterized builders from assets/theater.js.
 * Zero external dependencies, zero CDN, XSS-safe DOM creation, 100% locked repository tensors.
 */
(function () {
  "use strict";

  const C = window.__OBSERVATORY_CORE__;
  const STAGES = window.__OBSERVATORY_STAGES__;
  const Theater = window.__MAXIMAL_THEATER__;
  if (!C || !STAGES) return;

  const B = C.B;
  const COLORS = C.COLORS;
  const PULSES = C.PULSES;
  const el = C.el;
  const setMetrics = C.setMetrics;
  const setBarList = C.setBarList;
  const fmtPct = C.fmtPct;
  const isScreenshot = C.isScreenshot;
  const forceReduced = C.forceReduced;

  // =========================================================================
  // Global Masthead Reveal, Mode Switcher & 2.5D Scroll/Pointer Parallax
  // =========================================================================
  const masthead = document.getElementById("corner-masthead");
  const wordmarkTop = document.getElementById("wordmark-top");
  const heroLayers = Array.from(document.querySelectorAll(".hero-stage [data-parallax]"));
  const chapterStages = Array.from(document.querySelectorAll(".parallax-stage"));
  let pointerX = 0;
  let pointerY = 0;
  let rafScheduled = false;

  function updateMastheadVisibility() {
    const revealed = window.scrollY > 140 || document.body.classList.contains("compact-mode");
    if (masthead) {
      masthead.classList.toggle("revealed", revealed);
      if (revealed) masthead.removeAttribute("inert");
      else masthead.setAttribute("inert", "");
    }
  }

  function applyParallaxFrame() {
    rafScheduled = false;
    updateMastheadVisibility();
    if (forceReduced || document.body.classList.contains("compact-mode")) return;

    const sy = window.scrollY;
    const vh = Math.max(window.innerHeight, 1);
    const heroP = Math.max(0, Math.min(1.2, sy / vh));

    for (const layer of heroLayers) {
      const k = parseFloat(layer.getAttribute("data-parallax") || "0.2");
      const ty = -heroP * k * 90;
      const px = pointerX * k * 18;
      const py = pointerY * k * 12;
      layer.style.transform =
        "translate3d(" + px.toFixed(1) + "px," + (ty + py).toFixed(1) + "px,0)";
    }

    for (const st of chapterStages) {
      const rect = st.getBoundingClientRect();
      if (rect.bottom < -120 || rect.top > vh + 120) continue;
      const norm = (rect.top + rect.height * 0.5 - vh * 0.5) / vh;
      const planes = st.querySelectorAll("[data-depth]");
      for (const pl of planes) {
        const d = parseFloat(pl.getAttribute("data-depth") || "0.15");
        const ty = norm * d * 55;
        const px = pointerX * d * 14;
        pl.style.transform = "translate3d(" + px.toFixed(1) + "px," + ty.toFixed(1) + "px,0)";
      }
    }
  }

  function scheduleParallax() {
    if (!rafScheduled) {
      rafScheduled = true;
      window.requestAnimationFrame(applyParallaxFrame);
    }
  }

  window.addEventListener("scroll", scheduleParallax, { passive: true });
  window.addEventListener(
    "resize",
    function () {
      window.__RENDER_ALL_MANIFOLD_GL__();
      scheduleParallax();
    },
    { passive: true }
  );
  if (window.matchMedia && window.matchMedia("(pointer: fine)").matches && !forceReduced) {
    window.addEventListener(
      "pointermove",
      function (ev) {
        pointerX = (ev.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2;
        pointerY = (ev.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2;
        scheduleParallax();
      },
      { passive: true }
    );
  }

  if (wordmarkTop) {
    wordmarkTop.addEventListener("click", function () {
      window.scrollTo({ top: 0, behavior: forceReduced ? "auto" : "smooth" });
    });
  }

  const modeBtns = Array.from(document.querySelectorAll("[data-view-mode]"));
  for (const btn of modeBtns) {
    btn.addEventListener("click", function () {
      const mode = btn.getAttribute("data-view-mode");
      const compact = mode === "compact";
      document.body.classList.toggle("compact-mode", compact);
      for (const b of modeBtns) {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      }
      updateMastheadVisibility();
      window.requestAnimationFrame(window.__RENDER_ALL_MANIFOLD_GL__);
    });
  }

  // Helper to mount a compact essay ManifoldGL instance from a shared STAGE_DEFS entry
  function mountEssayStage(canvasId, slug, overrides) {
    const canvas = document.getElementById(canvasId);
    const def = STAGES[slug];
    if (!canvas || !def) return null;
    const cfg = Object.assign({}, def.camera, overrides || {}, {
      onBuild: function (geo, st, t) {
        def.build(geo, st, t, false);
      },
      onHud: function (ctx, glInst, st) {
        def.hud(ctx, glInst, st, false);
      },
    });
    return new C.ManifoldGL(canvas, cfg);
  }

  // =========================================================================
  // STAGE 1: OPENING HERO VOLUMETRIC MANIFOLD
  // =========================================================================
  const heroGL = mountEssayStage("hero-manifold-canvas", "01-undulating-manifold", {
    yaw: -0.34,
    pitch: 0.36,
    dist: 3.35,
    fov: 42,
    target: [0.0, 0.16, 0.0],
    clear: [0.0, 0.0, 0.0, 1.0],
    exposure: 1.12,
    vignette: 0.06,
    pointScale: 4.0,
    fogNear: 1.5,
    fogFar: 6.4,
    autoSpin: 0.065,
    hud: false,
  });
  if (heroGL) heroGL.rebuild({ speciesMode: "consensus", strataSep: 1.0, phaseVel: 0.45, beaconBlock: "block_426" });

  // =========================================================================
  // CHAPTER 0 RIG: 3D Thesis Manifold (Left) + All-16-Block 4D Cloud (Right)
  // =========================================================================
  const ch0Angle = document.getElementById("ch0-angle");
  const ch0Compress = document.getElementById("ch0-compress");
  const ch0Block = document.getElementById("ch0-block");

  if (ch0Block && B.ch0.block_order) {
    const existing = new Set(Array.from(ch0Block.options).map(function (o) { return o.value; }));
    for (const bk of B.ch0.block_order) {
      if (existing.has(bk)) continue;
      const b = B.ch0.blocks[bk];
      const shortOpt = b.title.replace(" Boundary", "").replace(" Decision Tree", "");
      ch0Block.appendChild(el("option", { value: bk }, shortOpt + " (" + b.n_total + ")"));
    }
  }

  const ch0DepthGL = mountEssayStage("ch0-depth-canvas", "02-double-shadow-collapse", {
    yaw: -0.34, pitch: 0.26, dist: 4.66, fov: 38, target: [0.0, 0.02, 0.0],
    bloomTight: 0.56, bloomWide: 0.40, exposure: 1.15, pointScale: 3.6, fogNear: 2.2, fogFar: 7.4, autoSpin: 0.0,
  });
  const ch0CloudGL = mountEssayStage("ch0-cloud-canvas", "03-grassmannian-4d-cloud", {
    yaw: 0.46, pitch: 0.28, dist: 3.78, fov: 38, target: [0.0, 0.0, 0.0],
    bloomThreshold: 0.26, bloomTight: 0.54, bloomWide: 0.38, exposure: 1.14, pointScale: 4.0, fogNear: 1.8, fogFar: 6.8, autoSpin: 0.0,
  });

  function renderCh0() {
    const deg = parseFloat(ch0Angle.value);
    const compPct = parseFloat(ch0Compress.value);
    const comp = compPct / 100.0;
    const blkKey = ch0Block.value;
    const blk = C.getSelectedCh0Block(blkKey);

    document.getElementById("ch0-angle-val").textContent = deg + "°";
    document.getElementById("ch0-compress-val").textContent =
      compPct === 0 ? "0% (Full 3D)" : compPct === 100 ? "100% (Flat Line)" : compPct + "%";

    ch0DepthGL.targetYaw = -0.58 + (deg / 180.0) * 1.15;
    if (isScreenshot || forceReduced) ch0DepthGL.yaw = ch0DepthGL.targetYaw;

    ch0DepthGL.rebuild({ deg: deg, comp: comp, curveSet: "qm", rayCurtain: "9" });
    ch0CloudGL.rebuild({ deg: deg, degYZ: deg * 0.65, comp: comp, blk: blk, blockKey: blkKey, isAll16: blkKey === "all_16", poleIsolate: "all" });

    const sepFn = STAGES["03-grassmannian-4d-cloud"].computeBlockPoleSepPx;
    let meanSep = 0;
    if (blkKey === "all_16" && B.ch0.block_order) {
      let sepSum = 0;
      for (const bk of B.ch0.block_order) {
        sepSum += sepFn(ch0CloudGL, B.ch0.blocks[bk].pts, deg, deg * 0.65, comp);
      }
      meanSep = sepSum / Math.max(1, B.ch0.block_order.length);
    } else {
      meanSep = sepFn(ch0CloudGL, blk.pts, deg, deg * 0.65, comp);
    }

    const spL1 = B.ch0.w10_1_l1.species;
    setMetrics("ch0-metrics", [
      { label: "Qwen3 Middle Opening", value: spL1.qwen3.expansion_factor + "× wider (" + spL1.qwen3.pr_expansion[0].toFixed(1) + " -> " + spL1.qwen3.pr_expansion[1].toFixed(1) + ")", tone: "" },
      { label: "Granite Middle Opening", value: spL1.granite.expansion_factor + "× wider (" + spL1.granite.pr_expansion[0].toFixed(1) + " -> " + spL1.granite.pr_expansion[1].toFixed(1) + ")", tone: "magenta" },
      { label: "Mamba Middle Opening", value: spL1.mamba.expansion_factor + "× wider (" + spL1.mamba.pr_expansion[0].toFixed(1) + " -> " + spL1.mamba.pr_expansion[1].toFixed(1) + ")", tone: "amber" },
      { label: "Gap Between Idea Corners", value: meanSep.toFixed(1) + " px (" + (comp > 0.7 ? "Crashing Together" : "Cleanly Apart") + ")", tone: comp > 0.7 ? "rose" : "emerald" },
    ]);
    document.getElementById("ch0-readout").textContent =
      "Angle " + deg + "° | Flattened " + compPct + "% | Corner gap " + meanSep.toFixed(1) + " px";
  }

  ch0Angle.addEventListener("input", renderCh0);
  ch0Compress.addEventListener("input", renderCh0);
  ch0Block.addEventListener("change", renderCh0);
  renderCh0();

  // =========================================================================
  // CHAPTER 1 RIG: 3D Gyroscopic Multi-Pulse Gantry + 3D Spectral Landscape
  // =========================================================================
  let activePulseIdx = 4;
  const pulseTabsHost = document.getElementById("ch1-pulse-tabs");
  const duelSelect = document.getElementById("ch1-duel-select");

  PULSES.forEach(function (p, idx) {
    const btn = el(
      "button",
      {
        type: "button",
        class: "seg-btn" + (idx === activePulseIdx ? " active" : ""),
        role: "tab",
        "aria-selected": idx === activePulseIdx ? "true" : "false",
        "data-pulse-idx": String(idx),
      },
      p.short
    );
    btn.addEventListener("click", function () {
      activePulseIdx = idx;
      for (const child of pulseTabsHost.children) {
        const on = child === btn;
        child.classList.toggle("active", on);
        child.setAttribute("aria-selected", on ? "true" : "false");
      }
      renderCh1();
    });
    pulseTabsHost.appendChild(btn);
  });

  const ch1GantryGL = mountEssayStage("ch1-gantry-canvas", "04-mri-eval-gyro-gantry", {
    yaw: 0.36, pitch: 0.40, dist: 4.25, fov: 38, target: [0.0, 0.02, 0.0],
    bloomTight: 0.58, bloomWide: 0.42, exposure: 1.16, pointScale: 3.8, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.08,
  });
  const ch1CompareGL = mountEssayStage("ch1-compare-canvas", "05-spectral-pulse-landscape", {
    yaw: -0.22, pitch: 0.30, dist: 4.18, fov: 38, target: [0.0, 0.02, 0.0],
    bloomTight: 0.56, bloomWide: 0.40, exposure: 1.16, pointScale: 3.9, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.0,
  });

  function renderCh1() {
    const duel = duelSelect.value;
    const spec = C.getDuelSpec(duel);
    const vecA = C.tomoNormVec(spec.tomoA);
    const vecB = C.tomoNormVec(spec.tomoB);

    ch1GantryGL.targetYaw = 0.28 + activePulseIdx * 0.42;
    if (isScreenshot || forceReduced) ch1GantryGL.yaw = ch1GantryGL.targetYaw;
    ch1GantryGL.rebuild({
      vecA: vecA, vecB: vecB, tomoA: spec.tomoA, tomoB: spec.tomoB,
      labelA: spec.labelA, labelB: spec.labelB, pulseIdx: activePulseIdx, pulseSel: String(activePulseIdx), cutaway: 0,
    });
    ch1CompareGL.rebuild({
      vecA: vecA, vecB: vecB, cmpBars: spec.cmpBars, duelKey: duel, pulseIdx: activePulseIdx, scaleMode: "linear",
    });

    setMetrics("ch1-metrics", spec.metrics);
    document.getElementById("ch1-readout").textContent = spec.readoutText;

    const pc = B.ch1.track_b1.predictive_correlations;
    setBarList("ch1-corr-bars", [
      {
        label: "6-Checkup Overall Brain Score",
        frac: Math.abs(pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_r),
        color: COLORS.cyan,
        valueText: (Math.abs(pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_r) * 100).toFixed(1) + "% match (reliable)",
      },
      {
        label: "Checkup 5: Broken-Step Catch",
        frac: Math.abs(pc.pulse5_step_corruption_sensitivity.vs_holdout_choice_acc.pearson_r),
        color: COLORS.emerald,
        valueText: (Math.abs(pc.pulse5_step_corruption_sensitivity.vs_holdout_choice_acc.pearson_r) * 100).toFixed(1) + "% match (reliable)",
      },
      {
        label: "Checkup 6: Hard-Puzzle Load",
        frac: Math.abs(pc.pulse6_bpb_s2_high_holonomy_neg.vs_holdout_choice_acc.pearson_r),
        color: COLORS.magenta,
        valueText: (Math.abs(pc.pulse6_bpb_s2_high_holonomy_neg.vs_holdout_choice_acc.pearson_r) * 100).toFixed(1) + "% match (reliable)",
      },
      {
        label: "Standard All-Word Guessing Score",
        frac: Math.abs(pc["1d_bpb_all_neg"].vs_holdout_choice_acc.pearson_r),
        color: COLORS.amber,
        valueText: (Math.abs(pc["1d_bpb_all_neg"].vs_holdout_choice_acc.pearson_r) * 100).toFixed(1) + "% (unreliable)",
      },
      {
        label: "Standard Everyday Filler-Word Score",
        frac: Math.abs(pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_r),
        color: COLORS.rose,
        valueText: (Math.abs(pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_r) * 100).toFixed(1) + "% (unreliable)",
      },
    ]);
  }

  duelSelect.addEventListener("change", renderCh1);
  renderCh1();

  // =========================================================================
  // CHAPTER 2 RIG: WebGL2 Twin Crystalline Icosahedra Angiography + Decomposer
  // =========================================================================
  let ch2Stage = 0;
  const ch2Tabs = Array.from(document.querySelectorAll("#ch2-stage-tabs .seg-btn"));
  const ch2AngioGL = mountEssayStage("ch2-angiography-gl", "06-shortcut-angiography-crystals", {
    yaw: 0.0, pitch: 0.10, dist: 3.35, fov: 38, target: [0.0, -0.02, 0.0],
    bloomThreshold: 0.22, bloomKnee: 0.20, bloomTight: 0.68, bloomWide: 0.50, exposure: 1.24, pointScale: 4.5, fogNear: 1.8, fogFar: 6.5, autoSpin: 0.0,
  });

  function renderCh2() {
    const c2 = B.ch2;
    const stages = [
      {
        note: "Raw test charts mix lucky math guesses, rambling long text, and confident corporate buzzwords right in with real thinking.",
        readout: "Raw Scores: boosted by lucky guesses & fancy wording",
        rows: [
          { label: "Answers Marked 'Correct' on First Try", frac: 1.0, color: COLORS.amber, valueText: "70 / 70 (100% unchecked)" },
          { label: "Rambling Long-Answer Bias (Unfiltered)", frac: c2.gate5_scaling.raw_allpairs_wr, color: COLORS.rose, valueText: fmtPct(c2.gate5_scaling.raw_allpairs_wr) + " fooled" },
          { label: "Smooth-Talking Buzzword Trick (Unfiltered)", frac: c2.parkinsons_placebo.v1_unconditional_wr, color: COLORS.rose, valueText: fmtPct(c2.parkinsons_placebo.v1_unconditional_wr) + " fooled" },
          { label: "Real Engineering Problem-Solving", frac: 0.8516, color: COLORS.cyan, valueText: "85.2% (before cleanup)" },
        ],
      },
      {
        note: "Checking every single math step reveals that 25 of 70 (35.7%) 'correct' answers actually had broken arithmetic inside!",
        readout: "Math-Step Check: 35.7% lucky guesses caught & removed",
        rows: [
          { label: "Truly Sound Step-by-Step Math", frac: c2.gate_s0.clean_sound_pct / 100, color: COLORS.emerald, valueText: "45 / 70 (" + c2.gate_s0.clean_sound_pct.toFixed(1) + "% sound)" },
          { label: "Lucky Guesses With Broken Math", frac: c2.gate_s0.poisoned_pct / 100, color: COLORS.rose, valueText: "25 / 70 (" + c2.gate_s0.poisoned_pct.toFixed(1) + "% broken)" },
          { label: "Honest Failure: Live Mid-Answer Nudging", frac: c2.live_pilot.arms.Arm1_Static_P5_Rule.solve_rate_pct / 25, color: COLORS.amber, valueText: "16.7% simple rule vs 10.0% live" },
          { label: "Real Engineering Problem-Solving", frac: 0.8516, color: COLORS.cyan, valueText: "85.2%" },
        ],
      },
      {
        note: "Balancing for answer length knocks the rambling-word trick down from 94.4% to a fair 42.6%, while catching bad tries halfway still solves 72.2% (vs. 47.3% by word matching).",
        readout: "Length Fairness: rambling-answer illusion eliminated",
        rows: [
          { label: "Rambling-Text Trick After Fair Balancing", frac: c2.gate5_scaling.brownian_leace_wr, color: COLORS.emerald, valueText: fmtPct(c2.gate5_scaling.brownian_leace_wr) + " (fair / not fooled)" },
          { label: "Crude Length Division (Over-Corrected)", frac: c2.gate5_scaling.naive_1_over_m_wr, color: COLORS.amber, valueText: fmtPct(c2.gate5_scaling.naive_1_over_m_wr) + " swung too far" },
          { label: "Simple Word-Matching Grader", frac: c2.gate5_scaling.tfidf_within_optima_wr, color: COLORS.rose, valueText: fmtPct(c2.gate5_scaling.tfidf_within_optima_wr) + " (coin flip)" },
          { label: "Halfway Internal Warning Check (50% in)", frac: c2.gate5_scaling.platonic_p50_both_completed_wr, color: COLORS.cyan, valueText: fmtPct(c2.gate5_scaling.platonic_p50_optima_wr) + " / " + fmtPct(c2.gate5_scaling.platonic_p50_both_completed_wr) + " finished" },
        ],
      },
      {
        note: "Stripping away fancy corporate wording drops the smooth-talk trick from 95.31% down to 56.25% (no better than chance), while real engineering accuracy stays strong at 80.47%!",
        readout: "Fancy Wording Stripped: 80.5% real accuracy, fluff defeated",
        rows: [
          { label: "Smooth-Talking Buzzword Test (Cleaned)", frac: c2.parkinsons_placebo.v11_varnish_free_wr, color: COLORS.emerald, valueText: fmtPct(c2.parkinsons_placebo.v11_varnish_free_wr, 2) + " (chance level)" },
          { label: "Brand-New Engineering Problems", frac: c2.parkinsons_placebo.v11_optima_engineering_wr, color: COLORS.cyan, valueText: fmtPct(c2.parkinsons_placebo.v11_optima_engineering_wr, 2) },
          { label: "Brand-New Software Outage Problems", frac: c2.parkinsons_placebo.v11_optima_software_wr, color: COLORS.magenta, valueText: fmtPct(c2.parkinsons_placebo.v11_optima_software_wr, 2) },
          { label: "Brand-New Power-Grid Problems", frac: c2.parkinsons_placebo.v11_optima_powergrid_wr, color: COLORS.amber, valueText: fmtPct(c2.parkinsons_placebo.v11_optima_powergrid_wr, 2) },
        ],
      },
    ];

    ch2AngioGL.rebuild({ stage: ch2Stage, quench: [0.0, 0.38, 0.72, 1.0][ch2Stage], pulse5Regime: "default", fresnelAlpha: 0.65 });
    const st = stages[ch2Stage];
    setBarList("ch2-decomp-bars", st.rows);
    document.getElementById("ch2-stage-note").textContent = st.note;
    document.getElementById("ch2-readout").textContent = st.readout;
    document.getElementById("ch2-pilot-badge").textContent = "Live Nudging Trial: Stopped Early (Did Not Beat Simple Rule)";

    setBarList(
      "ch2-pulse5-bars",
      c2.live_pulse5_bars.map(function (b) {
        return {
          label: b.label,
          frac: Math.max(0.03, b.step_sens / 0.95),
          color: b.step_sens > 0.5 ? COLORS.cyan : b.step_sens > 0.2 ? COLORS.amber : COLORS.rose,
          valueText: "+" + b.step_sens.toFixed(2) + " alarm (" + b.mid_vs_shal.toFixed(1) + "× deeper)",
        };
      })
    );
  }

  ch2Tabs.forEach(function (btn) {
    btn.addEventListener("click", function () {
      ch2Stage = parseInt(btn.getAttribute("data-stage"), 10);
      for (const b of ch2Tabs) {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      }
      renderCh2();
    });
  });
  renderCh2();

  // =========================================================================
  // CHAPTER 3 RIG: WebGL2 SO(4) Hopf-Torus Bridge & 3D Cutaway Gate #1 Null
  // =========================================================================
  const ch3T = document.getElementById("ch3-t");
  const ch3TopK = document.getElementById("ch3-topk");
  const ch3Suite = document.getElementById("ch3-suite");

  const ch3GeoGL = mountEssayStage("ch3-geodesic-canvas", "07-so4-hopf-geodesic-bridge", {
    yaw: 0.24, pitch: 0.36, dist: 4.25, fov: 38, target: [0.0, 0.0, 0.0],
    bloomTight: 0.58, bloomWide: 0.42, exposure: 1.18, pointScale: 3.9, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.06,
  });
  const ch3Gate1GL = mountEssayStage("ch3-gate1-canvas", "08-gate1-hollow-donut-null", {
    yaw: 0.28, pitch: 0.44, dist: 4.25, fov: 38, target: [0.0, -0.04, 0.0],
    bloomTight: 0.58, bloomWide: 0.42, exposure: 1.18, pointScale: 3.8, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.05,
  });

  function renderCh3() {
    const tVal = parseFloat(ch3T.value) / 100.0;
    const topK = parseFloat(ch3TopK.value);
    const suite = B.ch3.geodesic_suites[ch3Suite.value];
    document.getElementById("ch3-t-val").textContent = Math.round(tVal * 100) + "%";
    document.getElementById("ch3-topk-val").textContent =
      topK === 100 ? "100% (All)" : topK + "% (" + Math.max(1, Math.round((topK / 100) * 128)) + "/128)";

    const geoAtT = C.interpSweep(suite.geodesic, tVal);
    const chdAtT = C.interpSweep(suite.chord, tVal);
    const rCut = topK === 100 ? 0 : C.chiQuantile(topK / 100.0, 4);

    ch3GeoGL.rebuild({ suite: suite, suiteKey: ch3Suite.value, tVal: tVal, geoAtT: geoAtT, chdAtT: chdAtT });
    ch3Gate1GL.rebuild({ topK: topK, rCut: rCut, dimD: 4 });

    const pl = B.ch3.platonic_law;
    const g1 = B.ch3.gate1_clifford;
    setMetrics("ch3-metrics", [
      { label: "Tiny Shared Rule", value: pl.n_weights_whitebox + " numbers (" + pl.compression_ratio_x + "× smaller, " + pl.recovery_pct.toFixed(1) + "% match)", tone: "" },
      { label: "Qwen3 -> Granite Transfer", value: fmtPct(pl.zeroshot_q2g_wr, 2) + " (+" + pl.zeroshot_q2g_lift_pp.toFixed(1) + " pts, no retraining)", tone: "emerald" },
      { label: "Error Cut at Halfway", value: "-" + suite.midpoint_d_off_reduction_pct.toFixed(1) + "% (" + B.ch3.multidim_blocks.eligible + "/" + B.ch3.multidim_blocks.total + " curved groups)", tone: "amber" },
      { label: "Fake Donuts Caught", value: g1.cellgemma_naive_fdr05 + "/128 fooled -> " + g1.cellgemma_cond_fdr05 + "/128 fair test", tone: "rose" },
    ]);
    document.getElementById("ch3-readout").textContent =
      "Path " + Math.round(tVal * 100) + "% | Curved error " + geoAtT.d_off.toFixed(3) + " vs Straight " + chdAtT.d_off.toFixed(3) + " | Hole radius " + rCut.toFixed(2);
  }

  ch3T.addEventListener("input", renderCh3);
  ch3TopK.addEventListener("input", renderCh3);
  ch3Suite.addEventListener("change", renderCh3);
  renderCh3();

  // =========================================================================
  // CHAPTER 4 RIG: WebGL2 3D Uncollapsed Manifold Sideband & 16D RK4 Vortex
  // =========================================================================
  let ch4Mode = "depth";
  const ch4Scrub = document.getElementById("ch4-scrub");
  const ch4ModeBtns = Array.from(document.querySelectorAll("#ch4-mode-tabs .seg-btn"));
  const ch4PlateCursor = document.getElementById("ch4-plate-cursor");

  const ch4SidebandGL = mountEssayStage("ch4-sideband-canvas", "09-uncollapsed-sideband-chamber", {
    yaw: 0.08, pitch: 0.25, dist: 3.92, fov: 38, target: [0.0, -0.05, 0.0],
    bloomTight: 0.58, bloomWide: 0.42, exposure: 1.18, pointScale: 4.1, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.0,
  });

  function renderCh4() {
    const pPct = parseFloat(ch4Scrub.value);
    const p = pPct / 100.0;
    document.getElementById("ch4-scrub-val").textContent = pPct + "%";
    if (ch4PlateCursor) {
      const cxPlate = 110 + p * 1060;
      ch4PlateCursor.setAttribute("x1", cxPlate.toFixed(1));
      ch4PlateCursor.setAttribute("x2", cxPlate.toFixed(1));
    }

    const nBlocks = 18;
    const activeBlock = Math.min(nBlocks - 1, Math.floor(p * nBlocks));
    const reserve = Math.max(0.02, 1.0 - p * 0.96);

    ch4SidebandGL.rebuild({ mode: ch4Mode, p: p, activeBlock: activeBlock, reserve: reserve, trackIsolate: "all", sliceOpacity: 0.65 });

    if (ch4Mode === "depth") {
      const mm = B.ch4.mind_vs_mouth;
      const kn = B.ch4.kink;
      const layerIdx = Math.min(mm.n_layers - 1, Math.round(p * (mm.n_layers - 1)));
      const kinkIdx = Math.min(kn.x_grid.length - 1, Math.round(p * (kn.x_grid.length - 1)));
      const curEpi = mm.epi_agreement_by_layer[layerIdx];
      const curBody = mm.body_agreement_by_layer[layerIdx];
      const curK = kn.kappa[kinkIdx];
      setMetrics("ch4-metrics", [
        { label: "Current Depth (Layer 0–35)", value: "Layer " + layerIdx + " (Thinking " + (curEpi * 100).toFixed(1) + "%)", tone: "" },
        { label: "Speaking Layer (Mouth)", value: "Layer 33: " + (mm.body_l33_agreement * 100).toFixed(1) + "% (now " + (curBody * 100).toFixed(1) + "%)", tone: "amber" },
        { label: "Sharpest Reasoning Turn", value: curK.toFixed(3) + " (" + kn.peak_ratio + "× sharper at " + Math.round(kn.x_star * 100) + "%)", tone: "magenta" },
        { label: "Word Chunk Highlighted", value: "#" + (activeBlock + 1) + " of " + nBlocks, tone: "emerald" },
      ]);
      document.getElementById("ch4-readout").textContent =
        "Layer " + layerIdx + " | Mind " + (curEpi * 100).toFixed(1) + "% | Mouth " + (curBody * 100).toFixed(1) + "% | Turn sharpness " + curK.toFixed(3);
    } else if (ch4Mode === "horizon") {
      const hz = B.ch4.search_horizon;
      const tauIdx = Math.min(3, Math.floor(p * 3.99));
      const p5Row = hz.policies.P5_Platonic_Bivector_Kink_Guard[tauIdx];
      const p0Row = hz.policies.P0_Unpruned_Baseline[tauIdx];
      setMetrics("ch4-metrics", [
        { label: "Check-In Point", value: Math.round(p5Row.tau * 100) + "% through answer", tone: "" },
        { label: "Early-Warning Rule Accuracy", value: fmtPct(p5Row.top1_solve), tone: "emerald" },
        { label: "Time & Words Saved", value: p5Row.tokens_saved_pct.toFixed(1) + "%", tone: "amber" },
        { label: "No Early-Stop Baseline", value: fmtPct(p0Row.top1_solve), tone: "rose" },
      ]);
      document.getElementById("ch4-readout").textContent =
        Math.round(p5Row.tau * 100) + "% in | Best pick " + fmtPct(p5Row.top1_solve) + " | Saved " + p5Row.tokens_saved_pct.toFixed(1) + "% wasted work";
    } else {
      const rk = B.ch4.rk4_tournament;
      const p5 = rk.policies[0];
      const p3 = rk.policies[3];
      setMetrics("ch4-metrics", [
        { label: "Safety Cushion Left", value: Math.round(reserve * 100) + "%" + (reserve < 0.25 ? " (Tipping Point!)" : " (Safe)"), tone: reserve < 0.25 ? "rose" : "emerald" },
        { label: "Context-Aware Steering", value: fmtPct(p5.stab_rate) + " fixed / " + fmtPct(p5.backfire_rate) + " backfire", tone: "" },
        { label: "One-Size-Fits-All Rule", value: fmtPct(p3.stab_rate) + " fixed / " + fmtPct(p3.backfire_rate) + " backfire", tone: "rose" },
        { label: "Crisis Ranking Accuracy", value: (p5.auroc * 100).toFixed(1) + "% (" + rk.n_unseen + " new crises)", tone: "amber" },
      ]);
      document.getElementById("ch4-readout").textContent =
        "Safety cushion " + Math.round(reserve * 100) + "% | Smart rule fixes 93.3% vs One-size-fits-all backfiring 63.3%";
    }
  }

  ch4Scrub.addEventListener("input", renderCh4);
  ch4ModeBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      ch4Mode = btn.getAttribute("data-sideband");
      for (const b of ch4ModeBtns) {
        const on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      }
      renderCh4();
    });
  });
  renderCh4();

  // =========================================================================
  // CHAPTER 5 RIG: WebGL2 3D Keystone Arches + 3D 16K-128K Recall Ribbons
  // =========================================================================
  const ch5Clones = document.getElementById("ch5-clones");
  const ch5Ridge = document.getElementById("ch5-ridge");

  const ch5SchurGL = mountEssayStage("ch5-schur-canvas", "10-grassmannian-keystone-arches", {
    yaw: 0.06, pitch: 0.28, dist: 4.85, fov: 38, target: [0.0, 0.02, 0.0],
    bloomTight: 0.58, bloomWide: 0.42, exposure: 1.18, pointScale: 4.0, fogNear: 2.2, fogFar: 8.2, autoSpin: 0.0,
  });
  const ch5KvGL = mountEssayStage("ch5-kv-canvas", "11-long-context-128k-ribbons", {
    yaw: -0.24, pitch: 0.30, dist: 4.30, fov: 38, target: [0.0, -0.02, 0.0],
    bloomTight: 0.56, bloomWide: 0.40, exposure: 1.16, pointScale: 3.8, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.0,
  });

  function renderCh5() {
    const k = parseInt(ch5Clones.value, 10);
    const lam = parseFloat(ch5Ridge.value);
    document.getElementById("ch5-clones-val").textContent = k + (k === 1 ? " copy" : " copies");

    const sim = C.computeExactSchurLeverageJS(k, lam, 6, 1.25);
    ch5SchurGL.rebuild({ k: k, lam: lam, budget: 6, ksSignal: 1.25, sim: sim });
    if (ch5KvGL.drawCount === 0) ch5KvGL.rebuild({});
    else ch5KvGL.renderNow();

    const qa = B.ch5.quotient_atlas;
    setMetrics("ch5-metrics", [
      { label: "Key Clue Priority Boost", value: sim.ratio.toFixed(2) + "× over each copy (" + k + " copies)", tone: "" },
      { label: "Smart Memory @ 128K Book", value: "80.0% recall (82.7% avg · 576 MB)", tone: "emerald" },
      { label: "Tiny Smart Memory @ 128K", value: "66.7% recall (162 MB · " + B.ch5.compression_128k_ultra_x + "× smaller)", tone: "amber" },
      { label: "Cross-Field Twin Matching", value: fmtPct(qa.top1_quotient_consensus, 1) + " 1st try / " + fmtPct(qa.top3_quotient_consensus, 1) + " top 3", tone: "magenta" },
    ]);
    document.getElementById("ch5-readout").textContent =
      k + " copies | Smart memory boosts clue " + sim.ratio.toFixed(2) + "x | Basic memory " + (sim.keystoneKept1D ? "kept" : "dropped") + " the key clue";
  }

  ch5Clones.addEventListener("input", renderCh5);
  ch5Ridge.addEventListener("change", renderCh5);
  renderCh5();

  // =========================================================================
  // CHAPTER 6 RIG: WebGL2 3D Optical Erasure Plane & 8D Dark Continuum Mandala
  // =========================================================================
  let ch6Stage = 3;
  const ch6Tabs = Array.from(document.querySelectorAll("#ch6-erasure-tabs .seg-btn"));
  const ch6ContinuumGL = mountEssayStage("ch6-continuum-canvas", "12-dark-continuum-synthesizer", {
    yaw: 0.14, pitch: 0.14, dist: 3.82, fov: 38, target: [0.0, 0.0, 0.0],
    bloomTight: 0.60, bloomWide: 0.44, exposure: 1.18, pointScale: 4.1, fogNear: 2.0, fogFar: 7.4, autoSpin: 0.0,
  });

  function syncCh6Tabs() {
    ch6Tabs.forEach(function (b, idx) {
      const on = idx === ch6Stage;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
  }

  function renderCh6Switchboard() {
    syncCh6Tabs();
    const dc = B.ch6.dark_continuum;
    const tb = B.ch6.torus_and_bpe_trap;
    const st = STAGES["12-dark-continuum-synthesizer"].getCh6StageInfo(ch6Stage);
    ch6ContinuumGL.rebuild({ stage: ch6Stage, sweep: ch6Stage / 3.0, info: st, modeSpotlight: "all", pairFilter: "all" });

    setMetrics("ch6-metrics", [
      { label: "8-Direction Shared Core", value: dc.pr_8d.toFixed(2) + " / 8.00 full width (99.9% balanced)", tone: "" },
      { label: "3-AI Agreement (85 Stripped)", value: (dc.pairs.granite_vs_mamba.mean_r * 100).toFixed(0) + "%–" + (dc.pairs.qwen3_vs_granite.mean_r * 100).toFixed(0) + "% match across 3 families", tone: "magenta" },
      { label: "Granite Word-Quirk Illusion", value: "Dropped from +" + tb.granite_raw_bpe_z.toFixed(2) + " to +" + tb.granite_clean_z.toFixed(2), tone: "emerald" },
      { label: "Honest Rejected Claims", value: "0/7 & 0/3 passed (0.0% cheating leak)", tone: "rose" },
    ]);
    document.getElementById("ch6-hint").textContent = st.note;
    document.getElementById("ch6-readout").textContent =
      "Granite fake ring +" + st.graniteZ.toFixed(2) + " | Real shared ring +" + st.tier1TorusZ.toFixed(2) + " | Cheating leak " + (st.darkG6 * 100).toFixed(2) + "%";
  }

  ch6Tabs.forEach(function (btn) {
    btn.addEventListener("click", function () {
      ch6Stage = parseInt(btn.getAttribute("data-erasure"), 10);
      renderCh6Switchboard();
    });
  });
  renderCh6Switchboard();

  // =========================================================================
  // 9-Gate Falsification Ledger Search & Filter
  // =========================================================================
  const ledgerSearch = document.getElementById("ledger-search");
  const ledgerCat = document.getElementById("ledger-category");
  const ledgerBody = document.getElementById("ledger-tbody");
  const ledgerCount = document.getElementById("ledger-count");

  function renderLedger() {
    const q = (ledgerSearch.value || "").trim().toLowerCase();
    const cat = ledgerCat.value;
    const rows = B.ch6.nine_gate_ledger.filter(function (row) {
      if (cat !== "ALL" && row.category !== cat) return false;
      if (!q) return true;
      const hay = (row.gate + " " + row.name + " " + row.status + " " + row.metric + " " + row.finding).toLowerCase();
      return hay.includes(q);
    });

    ledgerBody.replaceChildren();
    for (const r of rows) {
      const tr = el("tr");
      tr.appendChild(el("td", { style: "font-weight:700;color:#f1f5f9;white-space:nowrap;" }, r.gate));
      tr.appendChild(el("td", { style: "font-weight:600;color:#f1f5f9;" }, r.name));
      const tdSt = el("td");
      const cls =
        r.category === "Candid Falsification"
          ? "status-falsified"
          : r.category === "Null Trap Exposed"
          ? "status-trap"
          : "status-promoted";
      const badgeLabel =
        r.category === "Candid Falsification"
          ? "Did Not Hold Up"
          : r.category === "Null Trap Exposed"
          ? "Trap Caught"
          : "Confirmed";
      tdSt.appendChild(el("span", { class: "status-cell " + cls }, badgeLabel));
      tr.appendChild(tdSt);
      tr.appendChild(el("td", null, r.metric));
      tr.appendChild(el("td", null, r.finding));
      ledgerBody.appendChild(tr);
    }
    ledgerCount.textContent = "Showing " + rows.length + " of " + B.ch6.nine_gate_ledger.length + " checks";
  }

  ledgerSearch.addEventListener("input", renderLedger);
  ledgerCat.addEventListener("change", renderLedger);
  renderLedger();

  // =========================================================================
  // One-Click In-Essay Expand-to-Theater Bindings + ?view=<slug> Deep-Link
  // =========================================================================
  function getLiveSeedForSlug(slug) {
    if (slug === "02-double-shadow-collapse") {
      return { deg: parseFloat(ch0Angle.value), comp: parseFloat(ch0Compress.value) / 100.0 };
    }
    if (slug === "03-grassmannian-4d-cloud") {
      const deg = parseFloat(ch0Angle.value);
      return { blockKey: ch0Block.value, deg: deg, degYZ: Math.round(deg * 0.65), comp: parseFloat(ch0Compress.value) / 100.0 };
    }
    if (slug === "04-mri-eval-gyro-gantry") {
      return { pulseSel: String(activePulseIdx), duelKey: duelSelect.value };
    }
    if (slug === "05-spectral-pulse-landscape") {
      return { pulseIdx: activePulseIdx, duelKey: duelSelect.value };
    }
    if (slug === "06-shortcut-angiography-crystals") {
      return { stage: ch2Stage, quench: [0.0, 0.38, 0.72, 1.0][ch2Stage] };
    }
    if (slug === "07-so4-hopf-geodesic-bridge") {
      return { tVal: parseFloat(ch3T.value) / 100.0, suiteKey: ch3Suite.value };
    }
    if (slug === "08-gate1-hollow-donut-null") {
      return { topK: parseFloat(ch3TopK.value) };
    }
    if (slug === "09-uncollapsed-sideband-chamber") {
      return { mode: ch4Mode, p: parseFloat(ch4Scrub.value) / 100.0 };
    }
    if (slug === "10-grassmannian-keystone-arches") {
      return { k: parseInt(ch5Clones.value, 10), lam: parseFloat(ch5Ridge.value) };
    }
    if (slug === "12-dark-continuum-synthesizer") {
      return { stage: ch6Stage, sweep: ch6Stage / 3.0 };
    }
    return null;
  }

  if (Theater) {
    const maxBtns = Array.from(document.querySelectorAll("[data-maximize-view]"));
    for (const btn of maxBtns) {
      btn.addEventListener("click", function () {
        const slug = btn.getAttribute("data-maximize-view");
        Theater.open(slug, getLiveSeedForSlug(slug));
      });
    }
    const askBtns = Array.from(document.querySelectorAll("[data-ask-neon-view]"));
    for (const btn of askBtns) {
      btn.addEventListener("click", function () {
        const slug = btn.getAttribute("data-ask-neon-view");
        Theater.open(slug, getLiveSeedForSlug(slug), { selectMode: true, openAnalyst: true });
      });
    }
  }

  // =========================================================================
  // Optional Private Vault Deep-Dive Drawer (Present ONLY in --tier vault)
  // =========================================================================
  const vaultOpenBtn = document.getElementById("vault-open-btn");
  const vaultCloseBtn = document.getElementById("vault-close-btn");
  const vaultDialog = document.getElementById("vault-dialog");
  const vaultBody = document.getElementById("vault-dialog-body");

  if (vaultOpenBtn && vaultDialog && vaultBody && B.vault_deep_dive) {
    const vd = B.vault_deep_dive;
    const inv = vd.kl_gsm8k_inversion;
    const fr = vd.bpb_frontier;
    vaultBody.replaceChildren();
    vaultBody.appendChild(
      el(
        "p",
        { style: "margin-top:0;color:#d6e0ec;" },
        "Private Lab Preview: Comparing a standard word-matching winner against the true math-reasoning winner."
      )
    );
    const grid = el("div", { class: "metrics-strip" });
    const cells = [
      { label: "Standard Word-Match Winner (Misleading)", value: "Word gap " + inv.kl_vi2.toFixed(3) + " | Math " + fmtPct(inv.gsm8k_vi2, 1), tone: "rose" },
      { label: "True Problem-Solving Winner", value: "Word gap " + inv.kl_highiq.toFixed(3) + " | Math " + fmtPct(inv.gsm8k_highiq, 1), tone: "emerald" },
      { label: "Real Math Accuracy Advantage", value: "+" + inv.gsm8k_delta_pp.toFixed(1) + " percentage points", tone: "amber" },
      { label: "Hard-Puzzle Training Frontier", value: "Improved " + fr.c5_s2_bpb.toFixed(3) + " vs baseline " + fr.c0_s2_bpb.toFixed(3), tone: "" },
    ];
    for (const c of cells) {
      const box = el("div", { class: "metric-cell " + c.tone });
      box.appendChild(el("p", { class: "metric-label" }, c.label));
      box.appendChild(el("p", { class: "metric-value" }, c.value));
      grid.appendChild(box);
    }
    vaultBody.appendChild(grid);
    vaultOpenBtn.addEventListener("click", function () { vaultDialog.showModal(); });
    if (vaultCloseBtn) vaultCloseBtn.addEventListener("click", function () { vaultDialog.close(); });
  }

  // Footer provenance
  const footProv = document.getElementById("footer-provenance");
  if (footProv) {
    footProv.textContent =
      "Looking Inside an AI's Brain (" +
      (B.meta.tier === "vault" ? "private preview" : "public guide") +
      ") · " +
      B.meta.manifests_verified +
      " tamper-checked lab records (" +
      B.meta.files_verified +
      " files verified)";
  }

  // Deep-link ?view=<slug> auto-open on index.html
  const deepSlug = C.params.get("view");
  if (deepSlug && Theater && STAGES[deepSlug]) {
    Theater.open(deepSlug, null);
  }

  // Deterministic QA hooks (?p=<0..1>, ?screenshot=1)
  if (C.params.has("p")) {
    const pFrac = Math.max(0, Math.min(1, parseFloat(C.params.get("p") || "0")));
    const maxY = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    window.scrollTo(0, Math.round(pFrac * maxY));
  }
  applyParallaxFrame();
  window.__RENDER_ALL_MANIFOLD_GL__();
  C.startEssayLoop();

  if (isScreenshot) {
    window.requestAnimationFrame(function () {
      window.__RENDER_ALL_MANIFOLD_GL__();
      if (window.__RENDER_THEATER_GL__) window.__RENDER_THEATER_GL__();
      window.requestAnimationFrame(function () {
        window.__RENDER_ALL_MANIFOLD_GL__();
        if (window.__RENDER_THEATER_GL__) window.__RENDER_THEATER_GL__();
        document.body.id = "screenshot-ready";
        document.body.dataset.qaReady = "true";
      });
    });
  }
})();
