/* High-Dimensional Brain Imaging: Parameterized WebGL2 Stage Builders (Views 01 - 06)
 * Shared by compact essay stages (density: "essay") and Maximal Theater (density: "maximal", 60k-85k pts + 3D probes).
 */
(function () {
  "use strict";

  const C = window.__OBSERVATORY_CORE__;
  if (!C) return;

  const B = C.B;
  const COLORS = C.COLORS;
  const POLE_HDR = C.POLE_HDR;
  const PULSES = C.PULSES;
  const clamp = C.clamp;
  const lerp = C.lerp;
  const smoothstep = C.smoothstep;
  const mulberry32 = C.mulberry32;
  const catmullRom = C.catmullRom;
  const plasmaColor = C.plasmaColor;
  const HUD = C.HUD;

  const STAGE_DEFS = (window.__OBSERVATORY_STAGES__ = window.__OBSERVATORY_STAGES__ || {});

  // Helper: precompute 1D thesis manifold curves so 80,000-pt builds finish in < 3 ms!
  function buildThesisSurface(geo, opts) {
    const nx = opts.nx;
    const nz = opts.nz;
    const nLayers = opts.nLayers || 2;
    const bx = opts.bx;
    const bz = opts.bz;
    const yOffset = opts.yOffset || -0.12;
    const phase = opts.phase || 0;
    const speciesMode = opts.speciesMode || "consensus";
    const strataSep = opts.strataSep !== undefined ? opts.strataSep : 1.0;
    const alphaScale = opts.alphaScale || 1.0;
    const sizeScale = opts.sizeScale || 1.0;

    const qArr = new Float32Array(nx);
    const gArr = new Float32Array(nx);
    const mArr = new Float32Array(nx);
    const sinPiU = new Float32Array(nx);
    const fadeU = new Float32Array(nx);
    for (let ix = 0; ix < nx; ix++) {
      const u01 = ix / (nx - 1);
      qArr[ix] = catmullRom(C.L1_Q, u01) / 36.0;
      gArr[ix] = catmullRom(C.L1_G, u01) / 36.0;
      mArr[ix] = catmullRom(C.L1_M, u01) / 36.0;
      sinPiU[ix] = Math.sin(u01 * Math.PI);
      fadeU[ix] = smoothstep(0.0, 0.06, u01) * smoothstep(1.0, 0.94, u01);
    }
    const m1Arr = new Float32Array(nz);
    const m2Arr = new Float32Array(nz);
    const m3Arr = new Float32Array(nz);
    const vEnvW1 = new Float32Array(nz);
    const vEnvW2 = new Float32Array(nz);
    const sinPiV = new Float32Array(nz);
    const fadeV = new Float32Array(nz);
    for (let iz = 0; iz < nz; iz++) {
      const v01 = iz / (nz - 1);
      m1Arr[iz] = catmullRom(C.L2_QG, v01);
      m2Arr[iz] = catmullRom(C.L2_QM, v01);
      m3Arr[iz] = catmullRom(C.L2_GM, v01);
      vEnvW1[iz] = smoothstep(0.0, 0.55, v01);
      vEnvW2[iz] = smoothstep(0.45, 1.0, v01);
      sinPiV[iz] = 0.35 + 0.65 * Math.sin(v01 * Math.PI);
      fadeV[iz] = smoothstep(0.0, 0.08, v01) * smoothstep(1.0, 0.92, v01);
    }

    for (let layer = 0; layer < nLayers; layer++) {
      const layerIdx = layer * 1.4 * strataSep;
      const alphaBase = (layer === 0 ? 0.30 : 0.19) * alphaScale;
      const sizeBase = (layer === 0 ? 2.55 : 2.05) * sizeScale;
      for (let iz = 0; iz < nz; iz++) {
        const v01 = iz / (nz - 1);
        const z = (v01 * 2 - 1) * bz;
        const m1 = m1Arr[iz];
        const m2 = m2Arr[iz];
        const m3 = m3Arr[iz];
        const sV = sinPiV[iz];
        const fV = fadeV[iz];
        const w1 = vEnvW1[iz];
        const w2 = vEnvW2[iz];
        for (let ix = 0; ix < nx; ix++) {
          const u01 = ix / (nx - 1);
          const x = (u01 * 2 - 1) * bx;
          let env;
          if (speciesMode === "qwen3") env = qArr[ix] * 1.28 * (0.85 + 0.25 * m1);
          else if (speciesMode === "granite") env = gArr[ix] * 1.18 * (0.85 + 0.25 * m3);
          else if (speciesMode === "mamba") env = mArr[ix] * 0.98 * (0.85 + 0.25 * m2);
          else env = lerp(lerp(mArr[ix] * 0.95, gArr[ix] * 1.12, w1), qArr[ix] * 1.25, w2);

          const ridge1 = Math.sin(u01 * Math.PI * 3.2 + v01 * 4.4 + phase) * (0.14 + 0.16 * m1);
          const ridge2 = Math.cos(u01 * Math.PI * 5.6 - v01 * 3.1 - phase * 0.7) * (0.08 + 0.10 * m2);
          const fold = Math.sin((u01 * 2.2 + v01 * 1.7 + layerIdx * 0.22) * Math.PI) * 0.11 * m3;
          const edgeTaper = sinPiU[ix] * sV;
          const strataShift = (layerIdx - 1.0) * 0.085 * (0.4 + 0.6 * Math.cos(u01 * 5.0 + v01 * 4.0));
          const y = (env * 0.72 + (ridge1 + ridge2 + fold) * edgeTaper + strataShift) * 0.85 - 0.16 + yOffset;

          const col = plasmaColor(u01 * 0.88 + 0.12 * v01, 1.05);
          const crest = clamp((y + 0.45) * 1.35, 0.38, 1.35);
          const edgeFade = fadeU[ix] * fV;
          geo.addPoint(
            x,
            y,
            z,
            col[0] * crest,
            col[1] * crest,
            col[2] * crest,
            alphaBase * edgeFade,
            sizeBase * (0.75 + 0.45 * crest)
          );
        }
      }
    }
  }

  // =========================================================================
  // VIEW 01: 01-undulating-manifold
  // =========================================================================
  STAGE_DEFS["01-undulating-manifold"] = {
    num: "01",
    slug: "01-undulating-manifold",
    chapterId: "chapter-0-hero",
    essayCanvasId: "hero-manifold-canvas",
    plateFile: "plate_0_manifold_thesis.webp",
    chapterTag: "Opening Story · Inside the Middle Layers",
    title: "How Wide an AI's Thinking Opens Up Inside",
    shortTitle: "AI Thinking Landscape",
    takeaway: "When an AI reads a hard question, its thinking opens 5.7× to 9.2× wider in its middle layers before squeezing back down to pick one word at a time.",
    particleLabel: "80,000 glowing dots",
    atlasMetrics: function (b) {
      const sp = b.ch0.w10_1_l1.species;
      return [
        "Middle Opening: " + sp.mamba.expansion_factor + "×–" + sp.granite.expansion_factor + "× wider",
        "Shared 8-Way Core: " + b.ch6.dark_continuum.pr_8d.toFixed(2) + " / 8.00",
      ];
    },
    camera: {
      yaw: -0.34,
      pitch: 0.34,
      dist: 4.35,
      minDist: 1.5,
      maxDist: 12.0,
      fov: 40,
      target: [0.0, -0.06, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.14,
      vignette: 0.10,
      pointScale: 3.9,
      fogNear: 1.5,
      fogFar: 7.2,
      autoSpin: 0.055,
    },
    defaultState: function () {
      return {
        speciesMode: "consensus",
        strataSep: 1.05,
        phaseVel: 0.45,
        beaconBlock: "block_426",
      };
    },
    controls: function () {
      return [
        {
          type: "select",
          key: "speciesMode",
          label: "Choose an AI Model",
          options: [
            { value: "consensus", label: "All 3 AIs Blended Together" },
            { value: "qwen3", label: "Qwen3 (Opens 7.14× Wider)" },
            { value: "granite", label: "Granite (Opens 9.18× Wider)" },
            { value: "mamba", label: "Mamba (Opens 5.66× Wider)" },
          ],
        },
        {
          type: "range",
          key: "strataSep",
          label: "Layer Spacing",
          min: 0,
          max: 2.4,
          step: 0.05,
          format: function (v) { return Number(v).toFixed(2) + "×"; },
        },
        {
          type: "range",
          key: "phaseVel",
          label: "Wave Drift Speed",
          min: 0,
          max: 2.0,
          step: 0.05,
          format: function (v) { return Number(v).toFixed(2) + "×"; },
        },
        {
          type: "select",
          key: "beaconBlock",
          label: "Floating Idea Stars",
          options: [
            { value: "block_426", label: "Idea Group 426: Truth & Safety (333)" },
            { value: "block_150", label: "Idea Group 150: Risk & Choices (194)" },
            { value: "block_232", label: "Idea Group 232: Repeating Cycles (360)" },
            { value: "all_16", label: "All 16 Idea Groups (Sample)" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      const sp = b.ch0.w10_1_l1.species;
      const dc = b.ch6.dark_continuum;
      const blk = C.getSelectedCh0Block(st.beaconBlock || "block_426");
      return [
        { label: "Qwen3 / Granite Opening", value: sp.qwen3.expansion_factor + "× / " + sp.granite.expansion_factor + "× wider", tone: "" },
        { label: "Mamba Middle Width", value: sp.mamba.pr[4].toFixed(1) + " (" + sp.mamba.expansion_factor + "× wider)", tone: "amber" },
        { label: "Shared 8-Way Core Balance", value: dc.pr_8d.toFixed(2) + " / 8.00 (99.9% even)", tone: "magenta" },
        { label: "Recorded Idea Stars", value: blk.n_total + " thoughts (" + (st.beaconBlock === "all_16" ? "16 groups" : "Group " + blk.block_id) + ")", tone: "emerald" },
      ];
    },
    build: function (geo, st, t, isMaximal) {
      const speciesMode = st.speciesMode || "consensus";
      const strataSep = st.strataSep !== undefined ? st.strataSep : 1.0;
      const phaseVel = st.phaseVel !== undefined ? st.phaseVel : 0.45;
      const phase = (t || 0) * phaseVel;
      const bx = 1.65;
      const bz = 1.15;
      const by = -0.66;

      // Delicate isometric base frame
      geo.addRefLine(-bx, by, -bz, bx, by, -bz, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(bx, by, -bz, bx, by, bz, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(bx, by, bz, -bx, by, bz, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(-bx, by, bz, -bx, by, -bz, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(-bx, by, bz, -bx, by + 1.08, bz, 0.58, 0.68, 0.84, 0.30);

      // 80,000 micro-particles (250 x 160 x 2) in maximal mode vs 32,000 (160 x 100 x 2) in essay mode
      buildThesisSurface(geo, {
        nx: isMaximal ? 250 : 160,
        nz: isMaximal ? 160 : 100,
        nLayers: 2,
        bx: bx,
        bz: bz,
        yOffset: -0.12,
        phase: phase,
        speciesMode: speciesMode,
        strataSep: strataSep,
        alphaScale: isMaximal ? 0.50 : 1.0,
        sizeScale: isMaximal ? 0.86 : 1.0,
      });

      // Gossamer iso-contour ribbons (104 in maximal: 60 longitudinal + 44 transverse; 64 in essay)
      const nU = isMaximal ? 60 : 36;
      const segU = isMaximal ? 120 : 110;
      for (let r = 0; r < nU; r++) {
        const v01 = r / (nU - 1);
        const z = (v01 * 2 - 1) * bz;
        const layer = r % 2 === 0 ? 0 : 1.4 * strataSep;
        let px = 0, py = 0, pz = z, pcol = null;
        for (let s = 0; s <= segU; s++) {
          const u01 = s / segU;
          const x = (u01 * 2 - 1) * bx;
          const y = C.evalThesisManifoldY(u01, v01, layer, phase, speciesMode) - 0.12;
          const col = plasmaColor(u01 * 0.88 + 0.12 * v01, 1.08);
          const a = (isMaximal ? 0.18 : 0.24) * smoothstep(0.0, 0.08, v01) * smoothstep(1.0, 0.92, v01);
          if (s > 0) {
            geo.addGlowLineGrad(px, py, pz, pcol[0], pcol[1], pcol[2], a, x, y, z, col[0], col[1], col[2], a);
          }
          px = x; py = y; pz = z; pcol = col;
        }
      }
      const nV = isMaximal ? 44 : 28;
      const segV = isMaximal ? 84 : 72;
      for (let c = 0; c < nV; c++) {
        const u01 = c / (nV - 1);
        const x = (u01 * 2 - 1) * bx;
        const col = plasmaColor(u01, 0.95);
        let px = x, py = 0, pz = 0;
        for (let s = 0; s <= segV; s++) {
          const v01 = s / segV;
          const z = (v01 * 2 - 1) * bz;
          const y = C.evalThesisManifoldY(u01, v01, 0, phase, speciesMode) - 0.12;
          const a = (isMaximal ? 0.11 : 0.14) * smoothstep(0.0, 0.1, u01) * smoothstep(1.0, 0.9, u01);
          if (s > 0) {
            geo.addGlowLine(px, py, pz, x, y, z, col[0], col[1], col[2], a);
          }
          px = x; py = y; pz = z;
        }
      }

      // Real locked z4 star beacons hovering over crests — register EVERY rendered beacon as selectable!
      const blk = C.getSelectedCh0Block(st.beaconBlock || "block_426");
      const pts = blk.pts;
      const step = Math.max(1, Math.floor(pts.length / (isMaximal ? 360 : 165)));
      const poleCols = [COLORS.amber, COLORS.cyan, COLORS.magenta, COLORS.emerald];
      const probes = [];
      for (let i = 0; i < pts.length; i += step) {
        const p = pts[i];
        const pid = p[4] & 3;
        const u01 = clamp(0.5 + p[0] * 1.15, 0.06, 0.94);
        const v01 = clamp(0.5 + p[1] * 1.15, 0.06, 0.94);
        const x = (u01 * 2 - 1) * bx;
        const z = (v01 * 2 - 1) * bz;
        const y = C.evalThesisManifoldY(u01, v01, 0, phase, speciesMode) - 0.10 + Math.abs(p[2]) * 0.18;
        const col = plasmaColor(u01, 1.35);
        geo.addStar(x, y, z, col[0], col[1], col[2], isMaximal ? 3.5 : 3.2, 0.25);
        const norm = Math.hypot(p[0], p[1], p[2], p[3]);
        probes.push({
          id: "z4_" + i,
          x: x,
          y: y,
          z: z,
          label: "Idea Star #" + i + " (Corner " + (pid + 1) + ")",
          subtitle: blk.title + " · Recorded 4D AI Thought",
          badge: "Strength " + norm.toFixed(2),
          color: poleCols[pid],
          group: "Corner " + (pid + 1),
          radiusPx: 20,
          details: [
            { k: "4D Position", v: "[" + p[0].toFixed(3) + ", " + p[1].toFixed(3) + ", " + p[2].toFixed(3) + ", " + p[3].toFixed(3) + "]" },
            { k: "Idea Group / Corner", v: "Group " + (p[5] || blk.block_id || 426) + " · Corner " + (pid + 1) },
            { k: "Thinking Depth", v: Math.round(u01 * 100) + "% through brain" },
            { k: "Signal Strength", v: norm.toFixed(4) },
          ],
        });
      }

      // 9 x 4 depth x shared-direction ridge intersection points
      const sp = B.ch0.w10_1_l1.species;
      for (let di = 0; di < C.CH0_DEPTHS.length; di++) {
        const u01 = C.CH0_DEPTHS[di];
        const x = (u01 * 2 - 1) * bx;
        for (let mi = 0; mi < 8; mi += 2) {
          const v01 = (mi + 0.5) / 8;
          const z = (v01 * 2 - 1) * bz;
          const y = C.evalThesisManifoldY(u01, v01, 0, phase, speciesMode) - 0.12;
          probes.push({
            id: "ridge_" + di + "_" + mi,
            x: x,
            y: y,
            z: z,
            label: "Depth " + Math.round(u01 * 100) + "% · Shared Axis " + (mi + 1),
            subtitle: "Measured Brain Width Across All Three AIs",
            badge: "Width " + sp.qwen3.pr[di].toFixed(1),
            color: COLORS.cyan,
            group: "Landscape Ridge",
            radiusPx: 22,
            details: [
              { k: "Qwen3 Thinking Width", v: sp.qwen3.pr[di].toFixed(1) + " active directions" },
              { k: "Granite Thinking Width", v: sp.granite.pr[di].toFixed(1) + " active directions" },
              { k: "Mamba Thinking Width", v: sp.mamba.pr[di].toFixed(1) + " active directions" },
              { k: "Axis " + (mi + 1) + " AI Agreement", v: Math.round(C.L2_QG[mi] * 100) + "% (Q&G) · " + Math.round(C.L2_QM[mi] * 100) + "% (Q&M)" },
            ],
          });
        }
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      if (!isMaximal) return;
      const sr = HUD.getSafeRect(ctx);
      HUD.title(
        ctx,
        "01 · How Wide an AI's Thinking Opens Up Inside",
        "80,000 glowing dots · Tap or circle stars and ridges to inspect"
      );
      const p0 = glInst.project(-1.58, -0.68, 1.15);
      const pMid = glInst.project(0.0, -0.68, 1.15);
      const p1 = glInst.project(1.58, -0.68, 1.15);
      if (p0.visible) HUD.pill(ctx, p0.x, Math.min(p0.y, sr.bottom - 38), "Start: Reading Input", { align: "center", height: 19, font: "600 10.5px sans-serif" });
      if (pMid.visible) HUD.pill(ctx, pMid.x, Math.min(pMid.y, sr.bottom - 38), "Middle: Thinking Opens Wide", { align: "center", dot: COLORS.magenta, height: 19, font: "700 10.5px sans-serif" });
      if (p1.visible) HUD.pill(ctx, p1.x, Math.min(p1.y, sr.bottom - 38), "End: Choosing One Word", { align: "center", dot: COLORS.cyan, height: 19, font: "600 10.5px sans-serif" });
    },
  };

  // =========================================================================
  // VIEW 02: 02-double-shadow-collapse
  // =========================================================================
  STAGE_DEFS["02-double-shadow-collapse"] = {
    num: "02",
    slug: "02-double-shadow-collapse",
    chapterId: "chapter-0-rig",
    essayCanvasId: "ch0-depth-canvas",
    plateFile: "plate_0_manifold_thesis.webp",
    chapterTag: "Chapter 0 · Flat-Chart Flattening",
    title: "Why Flat Scorecards Hide What Happens Inside",
    shortTitle: "Flat-Chart Trap",
    takeaway: "Drag the Squash slider to watch a rich 3D landscape of AI thinking collapse flat onto a simple line graph where totally different AIs look the same.",
    particleLabel: "67,600 glowing dots",
    atlasMetrics: function (b) {
      const sp = b.ch0.w10_1_l1.species;
      return [
        "Qwen3 Opens: " + sp.qwen3.expansion_factor + "× wider",
        "Granite Opens: " + sp.granite.expansion_factor + "× wider",
      ];
    },
    camera: {
      yaw: -0.34,
      pitch: 0.25,
      dist: 4.55,
      minDist: 1.8,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, 0.02, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.54,
      bloomWide: 0.38,
      exposure: 1.15,
      vignette: 0.12,
      pointScale: 3.5,
      fogNear: 2.2,
      fogFar: 8.0,
      autoSpin: 0.0,
    },
    defaultState: function () {
      return {
        comp: 0.0,
        deg: 38,
        curveSet: "all3",
        rayCurtain: "9",
      };
    },
    controls: function () {
      return [
        {
          type: "range",
          key: "comp",
          label: "Squash 3D to Flat Chart",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) {
            const p = Math.round(v * 100);
            return p === 0 ? "0% (Full 3D)" : p === 100 ? "100% (Flat 2D)" : p + "%";
          },
        },
        {
          type: "range",
          key: "deg",
          label: "Viewing Angle",
          min: 0,
          max: 180,
          step: 1,
          format: function (v) { return Math.round(v) + "°"; },
          onUpdate: function (glInst, val) {
            glInst.targetYaw = -0.58 + (val / 180.0) * 1.15;
          },
        },
        {
          type: "segmented",
          key: "curveSet",
          label: "Flat Chart Lines Shown",
          options: [
            { value: "qm", label: "Qwen / Mamba" },
            { value: "gm", label: "Granite / M" },
            { value: "all3", label: "All 3 AIs" },
          ],
        },
        {
          type: "segmented",
          key: "rayCurtain",
          label: "Vertical Drop Lines",
          options: [
            { value: "9", label: "9 Markers" },
            { value: "45", label: "Dense Curtain" },
            { value: "0", label: "Hidden" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      const sp = b.ch0.w10_1_l1.species;
      const lossPct = Math.round((st.comp || 0) * 100);
      return [
        { label: "Qwen3 Middle Opening", value: sp.qwen3.expansion_factor + "× (" + sp.qwen3.pr_expansion[0].toFixed(1) + " -> " + sp.qwen3.pr_expansion[1].toFixed(1) + ")", tone: "" },
        { label: "Granite Middle Opening", value: sp.granite.expansion_factor + "× (" + sp.granite.pr_expansion[0].toFixed(1) + " -> " + sp.granite.pr_expansion[1].toFixed(1) + ")", tone: "magenta" },
        { label: "Mamba Middle Opening", value: sp.mamba.expansion_factor + "× (" + sp.mamba.pr_expansion[0].toFixed(1) + " -> " + sp.mamba.pr_expansion[1].toFixed(1) + ")", tone: "amber" },
        { label: "Detail Lost by Flattening", value: lossPct + "% (" + (lossPct > 65 ? "Flat-Chart Blind Spot" : "Full 3D Detail Visible") + ")", tone: lossPct > 65 ? "rose" : "emerald" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const comp = st.comp || 0;
      const curveSet = st.curveSet || "qm";
      const rayCurtain = st.rayCurtain !== undefined ? String(st.rayCurtain) : "9";
      const bx = 1.18;
      const bz = 0.82;
      const baseY = -0.84;
      const topY0 = 0.28;
      const topH = 0.66;
      const zPlane = -0.18;

      const frameA = lerp(0.32, 0.09, comp);
      geo.addRefLine(-bx, baseY, -bz, bx, baseY, -bz, 0.62, 0.72, 0.86, frameA);
      geo.addRefLine(bx, baseY, -bz, bx, baseY, bz, 0.62, 0.72, 0.86, frameA);
      geo.addRefLine(bx, baseY, bz, -bx, baseY, bz, 0.62, 0.72, 0.86, frameA);
      geo.addRefLine(-bx, baseY, bz, -bx, baseY, -bz, 0.62, 0.72, 0.86, frameA);
      geo.addRefLine(-bx, baseY, bz, -bx, baseY + 0.92, bz, 0.68, 0.78, 0.92, frameA * 1.25);

      // Upper 2D Crossover Plane
      geo.addRefLine(-bx, topY0, zPlane, bx, topY0, zPlane, 0.75, 0.82, 0.94, 0.45);
      geo.addRefLine(-bx, topY0, zPlane, -bx, topY0 + topH + 0.06, zPlane, 0.75, 0.82, 0.94, 0.45);
      for (let g = 1; g <= 3; g++) {
        const gy = topY0 + (g / 3) * topH;
        geo.addRefLine(-bx, gy, zPlane, bx, gy, zPlane, 0.45, 0.56, 0.72, 0.10);
      }

      function upperCurveY(normArr, u01) {
        return topY0 + 0.06 + clamp(catmullRom(normArr, u01), 0.04, 1.08) * (topH - 0.08);
      }
      const showQ = curveSet === "qm" || curveSet === "all3";
      const showG = curveSet === "gm" || curveSet === "all3";
      const nSub = isMaximal ? 96 : 72;
      let pqx = 0, pqy = 0, pgx = 0, pgy = 0, pmx = 0, pmy = 0;
      for (let i = 0; i <= nSub; i++) {
        const u01 = i / nSub;
        const x = (u01 * 2 - 1) * bx * 0.94;
        const qy = upperCurveY(C.CH0_Q_NORM, u01);
        const gy = upperCurveY(C.CH0_G_NORM, u01);
        const my = upperCurveY(C.CH0_M_NORM, u01);
        if (i > 0) {
          if (showQ) geo.addBoldGlowLine(pqx, pqy, zPlane, x, qy, zPlane, 0.22, 0.76, 1.55, 0.88, 0.006);
          if (showG) geo.addBoldGlowLine(pgx, pgy, zPlane, x, gy, zPlane, 1.28, 0.36, 1.62, 0.84, 0.005);
          geo.addBoldGlowLine(pmx, pmy, zPlane, x, my, zPlane, 1.52, 0.68, 0.14, 0.88, 0.006);
        }
        pqx = x; pqy = qy; pgx = x; pgy = gy; pmx = x; pmy = my;
      }

      // 9 locked depth stations + projection ray curtain
      const sp = B.ch0.w10_1_l1.species;
      const probes = [];
      for (let i = 0; i < C.CH0_DEPTHS.length; i++) {
        const u01 = C.CH0_DEPTHS[i];
        const x = (u01 * 2 - 1) * bx * 0.94;
        const qy = topY0 + 0.06 + clamp(C.CH0_Q_NORM[i], 0.04, 1.08) * (topH - 0.08);
        const gy = topY0 + 0.06 + clamp(C.CH0_G_NORM[i], 0.04, 1.08) * (topH - 0.08);
        const my = topY0 + 0.06 + clamp(C.CH0_M_NORM[i], 0.04, 1.08) * (topH - 0.08);
        if (showQ) geo.addStar(x, qy, zPlane, 0.28, 0.82, 1.65, 5.2, 0.42);
        if (showG) geo.addStar(x, gy, zPlane, 1.35, 0.42, 1.68, 4.8, 0.38);
        geo.addStar(x, my, zPlane, 1.65, 0.72, 0.16, 5.2, 0.42);

        const yMan = C.evalThesisManifoldY(u01, 0.5, 0, 0.4, "consensus") * 0.72 - 0.34;
        const yTarget = lerp(yMan, 0.5 * (qy + my), comp);
        if (rayCurtain === "9" && (isMaximal || i % 2 === 0)) {
          geo.addDashedLine(x, Math.min(qy, my) - 0.03, zPlane, x, yTarget, lerp(0, zPlane, comp), 12, 0.62, 0.76, 0.94, 0.26 + 0.28 * comp, false);
        }

        const loss = (comp * 100).toFixed(0) + "%";
        if (showQ) {
          probes.push({
            id: "upper_q_" + i,
            x: x,
            y: qy,
            z: zPlane,
            label: "Qwen3 Flat Chart (" + Math.round(u01 * 100) + "% depth)",
            subtitle: "Point on the Upper Flat Line Chart",
            badge: "Width " + sp.qwen3.pr[i].toFixed(1),
            color: COLORS.cyan,
            group: "Qwen3 Flat Line",
            radiusPx: 22,
            details: [
              { k: "Qwen3 Thinking Width", v: sp.qwen3.pr[i].toFixed(1) + " active directions" },
              { k: "Granite Thinking Width", v: sp.granite.pr[i].toFixed(1) + " active directions" },
              { k: "Mamba Thinking Width", v: sp.mamba.pr[i].toFixed(1) + " active directions" },
              { k: "Flattening Progress", v: loss + " squashed onto flat chart" },
            ],
          });
        }
        if (showG) {
          probes.push({
            id: "upper_g_" + i,
            x: x,
            y: gy,
            z: zPlane,
            label: "Granite Flat Chart (" + Math.round(u01 * 100) + "% depth)",
            subtitle: "Point on the Upper Flat Line Chart",
            badge: "Width " + sp.granite.pr[i].toFixed(1),
            color: COLORS.magenta,
            group: "Granite Flat Line",
            radiusPx: 20,
            details: [
              { k: "Granite Thinking Width", v: sp.granite.pr[i].toFixed(1) + " active directions" },
              { k: "Qwen3 Thinking Width", v: sp.qwen3.pr[i].toFixed(1) },
              { k: "Mamba Thinking Width", v: sp.mamba.pr[i].toFixed(1) },
              { k: "Flattening Progress", v: loss },
            ],
          });
        }
        probes.push({
          id: "upper_m_" + i,
          x: x,
          y: my,
          z: zPlane,
          label: "Mamba Flat Chart (" + Math.round(u01 * 100) + "% depth)",
          subtitle: "Point on the Upper Flat Line Chart",
          badge: "Width " + sp.mamba.pr[i].toFixed(1),
          color: COLORS.orange,
          group: "Mamba Flat Line",
          radiusPx: 20,
          details: [
            { k: "Mamba Thinking Width", v: sp.mamba.pr[i].toFixed(1) + " active directions" },
            { k: "Qwen3 Thinking Width", v: sp.qwen3.pr[i].toFixed(1) },
            { k: "3D Height Lost", v: ((my - yMan) * comp).toFixed(3) + " units" },
            { k: "Flattening Progress", v: loss },
          ],
        });
        const yUpper = showQ ? qy : gy;
        probes.push({
          id: "crest_z_" + i,
          x: x,
          y: yTarget,
          z: lerp(0, zPlane, comp),
          label: "3D Landscape Peak (" + Math.round(u01 * 100) + "% depth)",
          subtitle: "Rich Internal Shape Beneath the Flat Line",
          badge: "Granite " + sp.granite.pr[i].toFixed(1),
          color: COLORS.amber,
          group: "3D Brain Peak",
          radiusPx: 22,
          details: [
            { k: "Position in Brain", v: Math.round(u01 * 100) + "% from input to output" },
            { k: "Widths (Qwen / Granite / Mamba)", v: sp.qwen3.pr[i].toFixed(1) + " / " + sp.granite.pr[i].toFixed(1) + " / " + sp.mamba.pr[i].toFixed(1) },
            { k: "3D Height Lost", v: ((yUpper - yMan) * comp).toFixed(3) + " units" },
            { k: "Current View", v: comp > 0.65 ? "Squashed onto flat chart" : "Full 3D shape visible" },
          ],
        });
        // Add 4 transverse samples across the lower 3D landscape for dense region selection
        for (let mj = 0; mj < 4; mj++) {
          const v01 = (mj + 0.5) / 4;
          const z3 = lerp((v01 * 2 - 1) * bz, zPlane, comp);
          const y3 = C.evalThesisManifoldY(u01, v01, 0, 0.4, "consensus") * 0.72 - 0.34;
          const yF = lerp(my, qy, v01);
          const yNode = lerp(y3, yF, comp);
          probes.push({
            id: "surf_" + i + "_" + mj,
            x: x,
            y: yNode,
            z: z3,
            label: "3D Surface Spot (" + Math.round(u01 * 100) + "% depth, lane " + (mj + 1) + ")",
            subtitle: "Point on the Lower 3D Brain Landscape",
            badge: "Gap " + Math.abs(yF - y3).toFixed(2),
            color: COLORS.emerald,
            group: "3D Brain Surface",
            radiusPx: 18,
            details: [
              { k: "Brain Depth", v: Math.round(u01 * 100) + "%" },
              { k: "Shared Lane", v: "Axis " + (mj * 2 + 1) + " (" + Math.round(C.L2_QG[mj * 2] * 100) + "% AI match)" },
              { k: "Gap to Flat Chart", v: (yF - y3).toFixed(3) + " units" },
              { k: "Flattening Progress", v: loss },
            ],
          });
        }
      }
      if (rayCurtain === "45") {
        for (let r = 0; r < 45; r++) {
          const u01 = r / 44;
          const x = (u01 * 2 - 1) * bx * 0.94;
          const qy = upperCurveY(C.CH0_Q_NORM, u01);
          const my = upperCurveY(C.CH0_M_NORM, u01);
          const yMan = C.evalThesisManifoldY(u01, 0.5, 0, 0.4, "consensus") * 0.72 - 0.34;
          const yTarget = lerp(yMan, 0.5 * (qy + my), comp);
          geo.addRefLine(x, Math.min(qy, my) - 0.02, zPlane, x, yTarget, lerp(0, zPlane, comp), 0.45, 0.68, 0.94, 0.16 + 0.18 * comp);
        }
      }

      // Lower Undulating 3D Manifold: 260 x 260 = 67,600 vertices in maximal mode vs 160 x 160 = 25,600 in essay
      const nx = isMaximal ? 260 : 160;
      const nz = isMaximal ? 260 : 160;
      const qU = new Float32Array(nx);
      const mU = new Float32Array(nx);
      const gU = new Float32Array(nx);
      const flatQ = new Float32Array(nx);
      const flatM = new Float32Array(nx);
      const sinU = new Float32Array(nx);
      const fadeU = new Float32Array(nx);
      for (let ix = 0; ix < nx; ix++) {
        const u01 = ix / (nx - 1);
        qU[ix] = catmullRom(C.L1_Q, u01) / 36.0;
        gU[ix] = catmullRom(C.L1_G, u01) / 36.0;
        mU[ix] = catmullRom(C.L1_M, u01) / 36.0;
        flatQ[ix] = upperCurveY(C.CH0_Q_NORM, u01);
        flatM[ix] = upperCurveY(C.CH0_M_NORM, u01);
        sinU[ix] = Math.sin(u01 * Math.PI);
        fadeU[ix] = smoothstep(0.0, 0.05, u01) * smoothstep(1.0, 0.95, u01);
      }
      const alphaK = isMaximal ? 0.44 : 1.0;
      const sizeK = isMaximal ? 0.84 : 1.0;
      for (let iz = 0; iz < nz; iz++) {
        const v01 = iz / (nz - 1);
        const z3d = (v01 * 2 - 1) * bz;
        const z = lerp(z3d, zPlane, comp);
        const m1 = catmullRom(C.L2_QG, v01);
        const m2 = catmullRom(C.L2_QM, v01);
        const m3 = catmullRom(C.L2_GM, v01);
        const w1 = smoothstep(0.0, 0.55, v01);
        const w2 = smoothstep(0.45, 1.0, v01);
        const sV = 0.35 + 0.65 * Math.sin(v01 * Math.PI);
        const fV = smoothstep(0.0, 0.06, v01) * smoothstep(1.0, 0.94, v01);
        const layerIdx = (iz % 3) * 0.45;
        for (let ix = 0; ix < nx; ix++) {
          const u01 = ix / (nx - 1);
          const x = (u01 * 2 - 1) * bx * 0.94;
          const env = lerp(lerp(mU[ix] * 0.95, gU[ix] * 1.12, w1), qU[ix] * 1.25, w2);
          const r1 = Math.sin(u01 * Math.PI * 3.2 + v01 * 4.4 + 0.4) * (0.14 + 0.16 * m1);
          const r2 = Math.cos(u01 * Math.PI * 5.6 - v01 * 3.1 - 0.28) * (0.08 + 0.10 * m2);
          const fold = Math.sin((u01 * 2.2 + v01 * 1.7 + layerIdx * 0.22) * Math.PI) * 0.11 * m3;
          const strata = (layerIdx - 1.0) * 0.085 * (0.4 + 0.6 * Math.cos(u01 * 5.0 + v01 * 4.0));
          const y3d = ((env * 0.72 + (r1 + r2 + fold) * sinU[ix] * sV + strata) * 0.85 - 0.16) * 0.72 - 0.34;
          const yFlat = lerp(flatM[ix], flatQ[ix], v01);
          const y = lerp(y3d, yFlat, comp);
          const col = plasmaColor(u01 * 0.9 + 0.1 * v01, 1.06);
          const crest = clamp((y3d + 0.65) * 1.4, 0.45, 1.38);
          const edge = fadeU[ix] * fV;
          geo.addPoint(
            x, y, z,
            col[0] * crest, col[1] * crest, col[2] * crest,
            0.22 * alphaK * edge * lerp(1.0, 0.68, comp),
            lerp(2.15, 1.65, comp) * sizeK * (0.8 + 0.35 * crest)
          );
        }
      }

      // Gossamer Contour Ribbons (72 in maximal: 44 longitudinal + 28 cross; 38 in essay)
      const nRib = isMaximal ? 44 : 24;
      const segR = isMaximal ? 110 : 90;
      for (let r = 0; r < nRib; r++) {
        const v01 = r / (nRib - 1);
        const z3d = (v01 * 2 - 1) * bz;
        let px = 0, py = 0, pz = 0, pc = null;
        for (let s = 0; s <= segR; s++) {
          const u01 = s / segR;
          const x = (u01 * 2 - 1) * bx * 0.94;
          const y3d = C.evalThesisManifoldY(u01, v01, 0, 0.4, "consensus") * 0.72 - 0.34;
          const yFlat = lerp(upperCurveY(C.CH0_M_NORM, u01), upperCurveY(C.CH0_Q_NORM, u01), v01);
          const y = lerp(y3d, yFlat, comp);
          const z = lerp(z3d, zPlane, comp);
          const col = plasmaColor(u01 * 0.9 + 0.1 * v01, 1.08);
          const a = (isMaximal ? 0.16 : 0.22) * smoothstep(0.0, 0.08, v01) * smoothstep(1.0, 0.92, v01);
          if (s > 0) geo.addGlowLineGrad(px, py, pz, pc[0], pc[1], pc[2], a, x, y, z, col[0], col[1], col[2], a);
          px = x; py = y; pz = z; pc = col;
        }
      }
      const nCross = isMaximal ? 28 : 14;
      for (let c = 1; c <= nCross; c++) {
        const u01 = c / (nCross + 1);
        const x = (u01 * 2 - 1) * bx * 0.94;
        const col = plasmaColor(u01, 0.92);
        let px = x, py = 0, pz = 0;
        for (let s = 0; s <= 48; s++) {
          const v01 = s / 48;
          const z3d = (v01 * 2 - 1) * bz;
          const y3d = C.evalThesisManifoldY(u01, v01, 0, 0.4, "consensus") * 0.72 - 0.34;
          const yFlat = lerp(upperCurveY(C.CH0_M_NORM, u01), upperCurveY(C.CH0_Q_NORM, u01), v01);
          const y = lerp(y3d, yFlat, comp);
          const z = lerp(z3d, zPlane, comp);
          if (s > 0) geo.addGlowLine(px, py, pz, x, y, z, col[0], col[1], col[2], isMaximal ? 0.10 : 0.13);
          px = x; py = y; pz = z;
        }
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const spL1 = B.ch0.w10_1_l1.species;
      const sr = HUD.getSafeRect(ctx);
      HUD.title(
        ctx,
        isMaximal ? "02 · Why Flat Scorecards Hide What Happens Inside" : "3D Brain Landscape vs. Flat Chart",
        st.comp > 0.65
          ? "Squashed flat onto a 2D chart"
          : isMaximal
          ? "67,600 glowing dots · Tap any station to compare"
          : "Full 3D thinking landscape",
        { reserveTopRight: isMaximal ? 175 : 108 }
      );
      const topY = isMaximal ? sr.top + 12 : sr.top + 38;
      HUD.pill(ctx, sr.right - 2, topY, "Qwen3 " + spL1.qwen3.expansion_factor + "×", { align: "right", dot: COLORS.cyan, height: 19, font: "600 10.5px sans-serif" });
      HUD.pill(ctx, sr.right - 2, topY + 22, "Mamba " + spL1.mamba.expansion_factor + "×", { align: "right", dot: COLORS.orange, height: 19, font: "600 10.5px sans-serif" });
      if (isMaximal && (st.curveSet === "all3" || st.curveSet === "gm")) {
        HUD.pill(ctx, sr.right - 2, topY + 44, "Granite " + spL1.granite.expansion_factor + "×", { align: "right", dot: COLORS.magenta, height: 19, font: "600 10.5px sans-serif" });
      }
      const p0 = glInst.project(-0.98, -0.88, 0.80);
      const pMid = glInst.project(0.0, -0.88, 0.80);
      const p1 = glInst.project(0.98, -0.88, 0.80);
      const maxTickY = sr.bottom - 36;
      if (p0.visible) HUD.pill(ctx, p0.x, Math.min(p0.y, maxTickY), "Input", { align: "center", height: 18, font: "600 10px sans-serif", bg: "rgba(5,7,13,0.78)" });
      if (pMid.visible) HUD.pill(ctx, pMid.x, Math.min(pMid.y, maxTickY), "Middle", { align: "center", height: 18, font: "600 10px sans-serif", bg: "rgba(5,7,13,0.78)" });
      if (p1.visible) HUD.pill(ctx, p1.x, Math.min(p1.y, maxTickY), "Output", { align: "center", height: 18, font: "600 10px sans-serif", bg: "rgba(5,7,13,0.78)" });
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to spin");
    },
  };

  // =========================================================================
  // VIEW 03: 03-grassmannian-4d-cloud
  // =========================================================================
  function computeBlockPoleSepPx(glInst, pts, degXW, degYZ, comp) {
    const r1 = (degXW * Math.PI) / 180.0;
    const r2 = (degYZ * Math.PI) / 180.0;
    const ca = Math.cos(r1), sa = Math.sin(r1);
    const c2 = Math.cos(r2), s2 = Math.sin(r2);
    const scale3d = 1.85;
    const acc = [
      { x: 0, y: 0, z: 0, n: 0 },
      { x: 0, y: 0, z: 0, n: 0 },
      { x: 0, y: 0, z: 0, n: 0 },
      { x: 0, y: 0, z: 0, n: 0 },
    ];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const pid = p[4] & 3;
      const rx = p[0] * ca - p[3] * sa;
      const rw = p[0] * sa + p[3] * ca;
      const ry = p[1] * c2 - p[2] * s2;
      const rz = p[1] * s2 + p[2] * c2;
      const px = (rx + 0.28 * rw) * scale3d;
      const py = (ry * (1.0 - 0.94 * comp)) * scale3d + px * 0.21 * comp;
      const pz = (rz * (1.0 - 0.94 * comp)) * scale3d;
      acc[pid].x += px; acc[pid].y += py; acc[pid].z += pz; acc[pid].n += 1;
    }
    const c2d = [];
    for (let pid = 0; pid < 4; pid++) {
      if (acc[pid].n > 0) {
        c2d.push(glInst.project(acc[pid].x / acc[pid].n, acc[pid].y / acc[pid].n, acc[pid].z / acc[pid].n));
      }
    }
    let s = 0, n = 0;
    for (let i = 0; i < c2d.length; i++) {
      for (let j = i + 1; j < c2d.length; j++) {
        s += Math.hypot(c2d[i].x - c2d[j].x, c2d[i].y - c2d[j].y);
        n += 1;
      }
    }
    return n ? s / n : 0;
  }

  STAGE_DEFS["03-grassmannian-4d-cloud"] = {
    num: "03",
    slug: "03-grassmannian-4d-cloud",
    chapterId: "chapter-0-rig",
    essayCanvasId: "ch0-cloud-canvas",
    plateFile: "plate_0_manifold_thesis.webp",
    chapterTag: "Chapter 0 · 3,849 Recorded AI Thoughts",
    title: "4-Corner Idea Cloud: Truth, Safety & Choices",
    shortTitle: "4-Corner Idea Cloud",
    takeaway: "Four separate groups of ideas sit cleanly apart in 3D and 4D space—until squashing them onto a flat line crashes them right on top of each other.",
    particleLabel: "68,000 glowing dots",
    computeBlockPoleSepPx: computeBlockPoleSepPx,
    atlasMetrics: function (b) {
      return [
        b.ch0.n_z4_vectors_total.toLocaleString() + " Recorded Thoughts",
        b.ch0.n_blocks_total + " Separate Idea Groups",
      ];
    },
    camera: {
      yaw: 0.46,
      pitch: 0.28,
      dist: 3.72,
      minDist: 1.5,
      maxDist: 8.5,
      fov: 38,
      target: [0.0, 0.0, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.26,
      bloomKnee: 0.24,
      bloomTight: 0.52,
      bloomWide: 0.36,
      exposure: 1.14,
      vignette: 0.12,
      pointScale: 3.9,
      fogNear: 1.8,
      fogFar: 7.4,
      autoSpin: 0.04,
    },
    defaultState: function () {
      return {
        blockKey: "block_426",
        deg: 38,
        degYZ: 25,
        comp: 0.0,
        poleIsolate: "all",
      };
    },
    controls: function (b) {
      const opts = [
        { value: "block_426", label: "Idea Group 426: Truth & Safety (333)" },
        { value: "all_16", label: "All 16 Idea Groups Combined (3,849)" },
      ];
      for (const bk of b.ch0.block_order) {
        if (bk === "block_426") continue;
        const blk = b.ch0.blocks[bk];
        opts.push({ value: bk, label: blk.title + " (" + blk.n_total + ")" });
      }
      return [
        { type: "select", key: "blockKey", label: "Choose an Idea Group", options: opts },
        {
          type: "range",
          key: "deg",
          label: "Spin 4D Angle A",
          min: 0,
          max: 360,
          step: 1,
          format: function (v) { return Math.round(v) + "°"; },
        },
        {
          type: "range",
          key: "degYZ",
          label: "Spin 4D Angle B",
          min: 0,
          max: 360,
          step: 1,
          format: function (v) { return Math.round(v) + "°"; },
        },
        {
          type: "range",
          key: "comp",
          label: "Squash Onto Flat Line",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) { return Math.round(v * 100) + "%"; },
        },
        {
          type: "segmented",
          key: "poleIsolate",
          label: "Focus One Corner",
          options: [
            { value: "all", label: "All 4" },
            { value: "0", label: "C1" },
            { value: "1", label: "C2" },
            { value: "2", label: "C3" },
            { value: "3", label: "C4" },
          ],
        },
      ];
    },
    metrics: function (b, st, glInst) {
      const bk = st.blockKey || "block_426";
      const blk = C.getSelectedCh0Block(bk);
      const degXW = st.deg !== undefined ? st.deg : 38;
      const degYZ = st.degYZ !== undefined ? st.degYZ : degXW * 0.65;
      const comp = st.comp || 0;
      let meanSep = 0;
      if (glInst) {
        if (bk === "all_16" && b.ch0.block_order) {
          let sum = 0;
          for (const k of b.ch0.block_order) {
            sum += computeBlockPoleSepPx(glInst, b.ch0.blocks[k].pts, degXW, degYZ, comp);
          }
          meanSep = sum / Math.max(1, b.ch0.block_order.length);
        } else {
          meanSep = computeBlockPoleSepPx(glInst, blk.pts, degXW, degYZ, comp);
        }
      }
      return [
        { label: "Recorded AI Thoughts", value: blk.n_total.toLocaleString() + " main · " + blk.n_val + " check", tone: "" },
        { label: "4D Viewing Angles", value: "A=" + Math.round(degXW) + "° · B=" + Math.round(degYZ) + "°", tone: "magenta" },
        { label: "Gap Between Corners", value: meanSep.toFixed(1) + " px (" + (comp > 0.7 ? "Crashing Together" : "Cleanly Apart") + ")", tone: comp > 0.7 ? "rose" : "emerald" },
        { label: "Group Shape", value: bk === "all_16" ? "64 Corners / 16 Groups" : (blk.shape || "4-Way Idea Cloud"), tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const blk = st.blk || C.getSelectedCh0Block(st.blockKey || "block_426");
      st.blk = blk;
      st.isAll16 = st.isAll16 !== undefined ? st.isAll16 : st.blockKey === "all_16";
      const degXW = st.deg !== undefined ? st.deg : 38;
      const degYZ = st.degYZ !== undefined ? st.degYZ : degXW * 0.65;
      const rad = (degXW * Math.PI) / 180.0;
      const rad2 = (degYZ * Math.PI) / 180.0;
      const ca = Math.cos(rad), sa = Math.sin(rad);
      const c2 = Math.cos(rad2), s2 = Math.sin(rad2);
      const comp = st.comp || 0;
      const poleIso = st.poleIsolate !== undefined ? String(st.poleIsolate) : "all";
      const pts = blk.pts;
      const rng = mulberry32(426150 + pts.length);

      // S^3 equatorial orbital wireframe rings
      const rRing = 1.16;
      const ringA = lerp(0.24, 0.08, comp);
      geo.addCircle3D(0, 0, 0, [1, 0, 0], [0, 0, 1], rRing, 72, 0.48, 0.62, 0.84, ringA, false);
      geo.addCircle3D(0, 0, 0, [1, 0, 0], [0, 1, 0], rRing, 72, 0.48, 0.62, 0.84, ringA * 0.75, false);
      geo.addCircle3D(0, 0, 0, [0, 1, 0], [0, 0, 1], rRing, 72, 0.48, 0.62, 0.84, ringA * 0.6, false);
      if (isMaximal) {
        geo.addCircle3D(0, 0, 0, [0.707, 0.707, 0], [0, 0, 1], rRing * 1.04, 72, 0.36, 0.54, 0.78, ringA * 0.45, false);
      }

      if (comp > 0.08) {
        geo.addBoldGlowLine(-1.25, -0.26, 0, 1.25, 0.26, 0, 1.48, 0.78, 0.18, 0.22 + 0.72 * comp, 0.006);
      }

      const projected = new Array(pts.length);
      const poleAcc = [
        { x: 0, y: 0, z: 0, n: 0 },
        { x: 0, y: 0, z: 0, n: 0 },
        { x: 0, y: 0, z: 0, n: 0 },
        { x: 0, y: 0, z: 0, n: 0 },
      ];
      const scale3d = 1.85;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        const x0 = p[0], y0 = p[1], z0 = p[2], w0 = p[3];
        const pid = p[4] & 3;
        const rx = x0 * ca - w0 * sa;
        const rw = x0 * sa + w0 * ca;
        const ry = y0 * c2 - z0 * s2;
        const rz = y0 * s2 + z0 * c2;
        const px = (rx + 0.28 * rw) * scale3d;
        const py = (ry * (1.0 - 0.94 * comp)) * scale3d + px * 0.21 * comp;
        const pz = (rz * (1.0 - 0.94 * comp)) * scale3d;
        projected[i] = [px, py, pz, pid];
        poleAcc[pid].x += px;
        poleAcc[pid].y += py;
        poleAcc[pid].z += pz;
        poleAcc[pid].n += 1;
      }

      const poleCent = poleAcc.map(function (a) {
        return a.n > 0 ? [a.x / a.n, a.y / a.n, a.z / a.n] : [0, 0, 0];
      });
      st.poleCent3D = poleCent;
      st.poleCounts = poleAcc.map(function (a) { return a.n; });

      // 1. Real z4 data vectors
      for (let i = 0; i < projected.length; i++) {
        const pr = projected[i];
        const pid = pr[3];
        const dimmed = poleIso !== "all" && String(pid) !== poleIso;
        const col = POLE_HDR[pid];
        const mult = dimmed ? 0.28 : 1.15;
        geo.addPoint(
          pr[0], pr[1], pr[2],
          col[0] * mult, col[1] * mult, col[2] * mult,
          dimmed ? 0.14 : 0.72,
          (pts.length > 800 ? 2.5 : 4.0) * (dimmed ? 0.7 : 1.0)
        );
      }

      // 2. Dense SO(4) Givens Geodesic Fiber-Shell Field (68,000 in maximal vs 17,500 in essay)
      const targetFibers = isMaximal ? 68000 : 17500;
      const perPt = Math.max(isMaximal ? 18 : 4, Math.min(isMaximal ? 340 : 54, Math.floor(targetFibers / Math.max(1, projected.length))));
      const alphaFiber = isMaximal ? 0.105 : 0.19;
      const lineStride = Math.max(1, Math.floor(projected.length / (isMaximal ? 280 : 180)));
      for (let i = 0; i < projected.length; i++) {
        const pr = projected[i];
        const pid = pr[3];
        const dimmed = poleIso !== "all" && String(pid) !== poleIso;
        const col = POLE_HDR[pid];
        const cent = poleCent[pid];
        const j = (i + 13) % projected.length;
        const nb = projected[j][3] === pid ? projected[j] : cent;
        const archLift = (0.14 + 0.16 * rng()) * (1.0 - 0.88 * comp);

        if (!dimmed && i % lineStride === 0) {
          let lx = pr[0], ly = pr[1], lz = pr[2];
          for (let s = 1; s <= 10; s++) {
            const u = s / 10;
            const bow = Math.sin(u * Math.PI) * archLift;
            const nx = lerp(pr[0], nb[0], u) * (1 + bow * 0.45);
            const ny = lerp(pr[1], nb[1], u) + bow * (pid % 2 === 0 ? 1 : -1) * 0.65;
            const nz = lerp(pr[2], nb[2], u) * (1 + bow * 0.45);
            geo.addGlowLine(lx, ly, lz, nx, ny, nz, col[0], col[1], col[2], isMaximal ? 0.13 : 0.16);
            lx = nx; ly = ny; lz = nz;
          }
        }

        const nLoop = dimmed ? Math.max(2, Math.floor(perPt * 0.25)) : (poleIso !== "all" ? perPt * 3 : perPt);
        const aPt = dimmed ? alphaFiber * 0.16 : alphaFiber;
        const cK = dimmed ? 0.4 : 1.0;
        for (let k = 0; k < nLoop; k++) {
          const u = (k + rng()) / nLoop;
          const bow = Math.sin(u * Math.PI) * archLift;
          const jx = (rng() - 0.5) * 0.08 * (1 - 0.85 * comp);
          const jy = (rng() - 0.5) * 0.08 * (1 - 0.90 * comp);
          const jz = (rng() - 0.5) * 0.08 * (1 - 0.90 * comp);
          const fx = lerp(pr[0], nb[0], u) * (1 + bow * 0.4) + jx;
          const fy = lerp(pr[1], nb[1], u) + bow * (pid % 2 === 0 ? 1 : -1) * 0.55 + jy;
          const fz = lerp(pr[2], nb[2], u) * (1 + bow * 0.4) + jz;
          geo.addPoint(fx, fy, fz, col[0] * cK, col[1] * cK, col[2] * cK, aPt, (1.7 + rng() * 1.2) * (isMaximal ? 0.88 : 1.0));
        }
      }

      // 3. Glowing corner centers & full-density selectable 3D thought dots
      const pCols = [COLORS.amber, COLORS.cyan, COLORS.magenta, COLORS.emerald];
      const pNames = ["Corner 1 (Gold)", "Corner 2 (Blue)", "Corner 3 (Pink)", "Corner 4 (Green)"];
      const probes = [];
      for (let pid = 0; pid < 4; pid++) {
        if (poleAcc[pid].n > 0) {
          const c = poleCent[pid];
          const col = POLE_HDR[pid];
          const dimmed = poleIso !== "all" && String(pid) !== poleIso;
          geo.addStar(c[0], c[1], c[2], col[0] * (dimmed ? 0.4 : 1.25), col[1] * (dimmed ? 0.4 : 1.25), col[2] * (dimmed ? 0.4 : 1.25), dimmed ? 3.5 : 6.4, dimmed ? 0.15 : 0.45);
          if (!dimmed) {
            probes.push({
              id: "pole_" + pid,
              x: c[0],
              y: c[1],
              z: c[2],
              label: pNames[pid] + " Center",
              subtitle: blk.title + " · Cluster Heart",
              badge: poleAcc[pid].n + " dots",
              color: pCols[pid],
              group: "Corner " + (pid + 1) + " Center",
              radiusPx: 24,
              details: [
                { k: "Thoughts in Corner", v: String(poleAcc[pid].n) + " of " + blk.n_total },
                { k: "3D Center Spot", v: "(" + c[0].toFixed(2) + ", " + c[1].toFixed(2) + ", " + c[2].toFixed(2) + ")" },
                { k: "4D Viewing Angles", v: "A=" + Math.round(degXW) + "° · B=" + Math.round(degYZ) + "°" },
                { k: "Squashed to Flat", v: Math.round(comp * 100) + "%" },
              ],
            });
          }
        }
      }
      // Register ALL thoughts for single groups (194-360 dots) and a dense 420-dot sample for all_16 (3,849 dots)
      const vecStride = pts.length > 500 ? Math.max(1, Math.floor(pts.length / 420)) : 1;
      for (let i = 0; i < pts.length; i += vecStride) {
        const p = pts[i];
        const pr = projected[i];
        const pid = pr[3];
        if (poleIso !== "all" && String(pid) !== poleIso) continue;
        const norm = Math.hypot(p[0], p[1], p[2], p[3]);
        probes.push({
          id: "pt_" + i,
          x: pr[0],
          y: pr[1],
          z: pr[2],
          label: "Recorded Thought #" + i + " (Corner " + (pid + 1) + ")",
          subtitle: "Idea Group " + (p[5] || blk.block_id || 426) + " · 4D Idea Dot",
          badge: "Strength " + norm.toFixed(2),
          color: pCols[pid],
          group: "Corner " + (pid + 1),
          radiusPx: 18,
          details: [
            { k: "4D Position", v: "[" + p[0].toFixed(3) + ", " + p[1].toFixed(3) + ", " + p[2].toFixed(3) + ", " + p[3].toFixed(3) + "]" },
            { k: "Idea Group", v: "Group " + (p[5] || blk.block_id || 426) },
            { k: "Idea Corner", v: "Corner " + (pid + 1) },
            { k: "Signal Strength", v: norm.toFixed(4) },
          ],
        });
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const blk = st.blk;
      HUD.title(
        ctx,
        (isMaximal ? "03 · " : "") + blk.title + " (" + blk.n_total + " dots)",
        st.comp > 0.7
          ? "Squashed flat — all 4 idea corners overlap!"
          : st.isAll16
          ? "16 idea groups · 64 corners clearly apart"
          : "4 separate idea corners in 3D/4D space",
        { reserveTopRight: isMaximal ? 20 : 108 }
      );
      const pCols = [COLORS.amber, COLORS.cyan, COLORS.magenta, COLORS.emerald];
      if (st.poleCent3D && st.comp < 0.78 && !st.isAll16) {
        const placed = [];
        for (let pid = 0; pid < 4; pid++) {
          if (!st.poleCounts[pid]) continue;
          if (st.poleIsolate && st.poleIsolate !== "all" && String(pid) !== String(st.poleIsolate)) continue;
          const c = st.poleCent3D[pid];
          const pt = glInst.project(c[0], c[1], c[2]);
          if (pt.visible) {
            let py = pt.y - 12;
            for (const prev of placed) {
              if (Math.abs(pt.x - prev[0]) < 38 && Math.abs(py - prev[1]) < 21) py = prev[1] - 22;
            }
            placed.push([pt.x, py]);
            HUD.pill(ctx, pt.x, py, "Corner " + (pid + 1), {
              align: "center",
              dot: pCols[pid],
              height: 19,
              font: "700 10.5px sans-serif",
              bg: "rgba(5,7,13,0.82)",
            });
          }
        }
      }
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to spin");
    },
  };

  // =========================================================================
  // VIEW 04: 04-mri-eval-gyro-gantry
  // =========================================================================
  STAGE_DEFS["04-mri-eval-gyro-gantry"] = {
    num: "04",
    slug: "04-mri-eval-gyro-gantry",
    chapterId: "chapter-1-mri-eval",
    essayCanvasId: "ch1-gantry-canvas",
    plateFile: "plate_1_mri_eval_tomography.webp",
    chapterTag: "Chapter 1 · 30-Second AI Brain Scan",
    title: "The 30-Second AI Brain Scanner (6 Quick Checkups)",
    shortTitle: "6-Checkup Brain Scan",
    takeaway: "Six spinning scanner rings compare two AI brains in under 30 seconds—spotting hidden damage even when both models have the exact same file size and tie on a flat chart.",
    particleLabel: "70,000 glowing dots",
    atlasMetrics: function (b) {
      const b1 = b.ch1.track_b1;
      return [
        "Same File Size: " + b1.iso_byte_parity_bytes.exact_byte_delta + " bytes apart",
        "Puzzle Prediction: " + (b1.predictive_correlations.mri_composite_health_index.vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% match",
      ];
    },
    camera: {
      yaw: 0.38,
      pitch: 0.38,
      dist: 4.15,
      minDist: 1.7,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, 0.04, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.15,
      vignette: 0.12,
      pointScale: 3.7,
      fogNear: 2.0,
      fogFar: 7.8,
      autoSpin: 0.06,
    },
    defaultState: function () {
      return {
        pulseSel: "4",
        duelKey: "iso_2p5",
        customA: "iso-2p5-so4-midtrunk",
        customB: "iso-2p5-naive-norotor",
        cutaway: 0.0,
      };
    },
    controls: function () {
      const regOpts = C.LIVE_M4_REGIMES.map(function (r) {
        return { value: r.id, label: r.label };
      });
      return [
        {
          type: "segmented",
          key: "pulseSel",
          label: "Choose a Brain Checkup",
          cols: 4,
          options: [
            { value: "0", label: "1. Width" },
            { value: "1", label: "2. Clarity" },
            { value: "2", label: "3. Spikes" },
            { value: "3", label: "4. Order" },
            { value: "4", label: "5. Math" },
            { value: "5", label: "6. Memory" },
            { value: "all", label: "All 6" },
          ],
        },
        {
          type: "select",
          key: "duelKey",
          label: "Choose a Head-to-Head Matchup",
          options: [
            { value: "iso_2p5", label: "Same File Size: Smart Shrink vs. Careless Shrink" },
            { value: "kv_4bit", label: "Shrunk Memory: Spike-Balanced vs. Unbalanced" },
            { value: "cross_sub", label: "Two Brain Designs: Qwen3 vs. Granite Hybrid" },
            { value: "clamp_sub", label: "Short-Memory Squeeze: Qwen3 vs. Granite Hybrid" },
            { value: "track_a", label: "Saved Lab Matchups (Weights, Memory & Designs)" },
            { value: "custom", label: "Pick Your Own AI A vs. AI B" },
          ],
        },
        {
          type: "select",
          key: "customA",
          label: "Custom AI A (Outer Blue Ring)",
          options: regOpts,
          onChangeState: function (st) { st.duelKey = "custom"; },
        },
        {
          type: "select",
          key: "customB",
          label: "Custom AI B (Inner Gold Core)",
          options: regOpts,
          onChangeState: function (st) { st.duelKey = "custom"; },
        },
        {
          type: "range",
          key: "cutaway",
          label: "Slice Open Outer Ring",
          min: 0,
          max: 0.75,
          step: 0.01,
          format: function (v) { return Math.round(v * 100) + "%"; },
        },
      ];
    },
    metrics: function (_b, st) {
      const spec = C.getDuelSpec(st.duelKey || "iso_2p5", st.customA, st.customB);
      return spec.metrics;
    },
    build: function (geo, st, _t, isMaximal) {
      const spec = st.vecA ? st : C.getDuelSpec(st.duelKey || "iso_2p5", st.customA, st.customB);
      const vecA = st.vecA || C.tomoNormVec(spec.tomoA);
      const vecB = st.vecB || C.tomoNormVec(spec.tomoB);
      const labelA = st.labelA || spec.labelA;
      const labelB = st.labelB || spec.labelB;
      const tomoA = st.tomoA || spec.tomoA;
      const tomoB = st.tomoB || spec.tomoB;
      st.labelA = labelA;
      st.labelB = labelB;
      const pulseSel = st.pulseSel !== undefined ? String(st.pulseSel) : String(st.pulseIdx !== undefined ? st.pulseIdx : 4);
      const allSync = pulseSel === "all";
      const pIdx = allSync ? 4 : parseInt(pulseSel, 10) || 0;
      st.pulseIdx = pIdx;
      const cutFrac = clamp(st.cutaway || 0, 0, 0.75);
      const cutSpan = cutFrac * Math.PI * 2;
      const rng = mulberry32(10101 + pIdx * 17);

      // 1. Outer Sapphire-Cyan Torus sculpted by Model A's 6 pulses (46,000 pts in maximal)
      const R_out = 0.86;
      const uAvail = Math.max(0.25, 1.0 - cutFrac);
      const nU = isMaximal ? Math.round(230 / Math.sqrt(uAvail)) : 140;
      const nV = isMaximal ? Math.round(200 * Math.sqrt(uAvail)) : 96;
      const aScale = isMaximal ? 0.50 : 1.0;
      const uStart = cutSpan * 0.5;
      const uEnd = Math.PI * 2 - cutSpan * 0.5;
      for (let iu = 0; iu < nU; iu++) {
        const u = lerp(uStart, uEnd, iu / Math.max(1, nU - 1));
        const modA = C.evalCyclic6(vecA, u);
        const rTube = 0.16 + 0.15 * modA;
        const cu = Math.cos(u), su = Math.sin(u);
        for (let iv = 0; iv < nV; iv++) {
          const v = (iv / nV) * Math.PI * 2;
          const cv = Math.cos(v), sv = Math.sin(v);
          const rr = R_out + rTube * cv;
          const x = rr * cu;
          const y = rTube * sv - 0.12;
          const z = rr * su;
          const rim = 0.55 + 0.65 * Math.abs(sv);
          geo.addPoint(x, y, z, 0.16 * rim, 0.86 * rim, 1.48 * rim, 0.16 * aScale, (1.85 + 0.7 * modA) * (isMaximal ? 0.86 : 1.0));
        }
      }
      // Wireframe rings (64 in maximal: 40 poloidal + 24 toroidal; 36 in essay)
      const nPol = isMaximal ? 40 : 24;
      for (let iu = 0; iu < nPol; iu++) {
        const u = lerp(uStart, uEnd, iu / Math.max(1, nPol - (cutFrac > 0.01 ? 1 : 0)));
        const modA = C.evalCyclic6(vecA, u);
        const rTube = 0.16 + 0.15 * modA;
        const cu = Math.cos(u), su = Math.sin(u);
        const isActiveSlice = allSync
          ? iu % 6 === 0
          : Math.abs(((u - (pIdx * Math.PI) / 3 + Math.PI * 3) % (Math.PI * 2)) - Math.PI) > Math.PI - 0.28;
        let px = 0, py = 0, pz = 0;
        for (let iv = 0; iv <= 32; iv++) {
          const v = (iv / 32) * Math.PI * 2;
          const rr = R_out + rTube * Math.cos(v);
          const x = rr * cu, y = rTube * Math.sin(v) - 0.12, z = rr * su;
          if (iv > 0) {
            if (isActiveSlice) geo.addBoldGlowLine(px, py, pz, x, y, z, 0.35, 1.25, 1.8, 0.78, 0.005);
            else geo.addGlowLine(px, py, pz, x, y, z, 0.18, 0.82, 1.38, isMaximal ? 0.18 : 0.24);
          }
          px = x; py = y; pz = z;
        }
      }
      const nTor = isMaximal ? 24 : 12;
      for (let iv = 0; iv < nTor; iv++) {
        const v = (iv / nTor) * Math.PI * 2;
        const cv = Math.cos(v), sv = Math.sin(v);
        let px = 0, py = 0, pz = 0;
        for (let iu = 0; iu <= 96; iu++) {
          const u = lerp(uStart, uEnd, iu / 96);
          const rTube = 0.16 + 0.15 * C.evalCyclic6(vecA, u);
          const rr = R_out + rTube * cv;
          const x = rr * Math.cos(u), y = rTube * sv - 0.12, z = rr * Math.sin(u);
          if (iu > 0) geo.addGlowLine(px, py, pz, x, y, z, 0.16, 0.78, 1.32, isMaximal ? 0.16 : 0.22);
          px = x; py = y; pz = z;
        }
      }

      // 2. Inner Solar-Amber Core Manifold sculpted by Model B (24,000 pts in maximal vs 8,400 in essay)
      const R_in = 0.44;
      const nInner = isMaximal ? 24000 : 8400;
      for (let i = 0; i < nInner; i++) {
        const u = rng() * Math.PI * 2;
        const v = rng() * Math.PI * 2;
        const modB = C.evalCyclic6(vecB, u);
        const rT = 0.12 + 0.16 * modB;
        const rr = R_in + rT * Math.cos(v);
        const x0 = rr * Math.cos(u), y0 = rT * Math.sin(v), z0 = rr * Math.sin(u);
        const x = x0;
        const y = y0 * 0.78 - z0 * 0.62 - 0.10;
        const z = y0 * 0.62 + z0 * 0.78;
        const mixM = 0.5 + 0.5 * Math.sin(u * 2 + v);
        geo.addPoint(
          x, y, z,
          lerp(1.52, 1.18, mixM * 0.35),
          lerp(0.66, 0.32, mixM * 0.45),
          lerp(0.10, 0.42, mixM * 0.3),
          0.23 * (isMaximal ? 0.52 : 1.0),
          (2.0 + rng() * 1.1) * (isMaximal ? 0.86 : 1.0)
        );
      }
      for (let iu = 0; iu < (isMaximal ? 24 : 16); iu++) {
        const u = (iu / (isMaximal ? 24 : 16)) * Math.PI * 2;
        const rT = 0.12 + 0.16 * C.evalCyclic6(vecB, u);
        let px = 0, py = 0, pz = 0;
        for (let iv = 0; iv <= 28; iv++) {
          const v = (iv / 28) * Math.PI * 2;
          const rr = R_in + rT * Math.cos(v);
          const x0 = rr * Math.cos(u), y0 = rT * Math.sin(v), z0 = rr * Math.sin(u);
          const x = x0, y = y0 * 0.78 - z0 * 0.62 - 0.10, z = y0 * 0.62 + z0 * 0.78;
          if (iv > 0) geo.addGlowLine(px, py, pz, x, y, z, 1.48, 0.62, 0.12, 0.24);
          px = x; py = y; pz = z;
        }
      }

      // 3. Six Tilted SO(3) Gyroscopic Scanner Gimbals + Station Probes
      const gimbalTilts = [
        [0.05, 0.0],
        [0.68, 0.52],
        [-0.68, 1.05],
        [1.18, 1.57],
        [1.18, -0.52],
        [-1.15, -1.05],
      ];
      st.pulseMarkers3D = [];
      const probes = [];
      const pulseReadout = function (t, g) {
        if (!t) return "N/A";
        if (g === 0) return "Health " + (t.pulse1.trunk_health_score * 100).toFixed(1) + "% (width " + t.pulse1.pr_mid.toFixed(1) + ")";
        if (g === 1) return "Clarity +" + (t.pulse2.quotient_opening * 100).toFixed(1) + "% (leak " + (t.pulse2.gate6_max_nonlinear_r2 * 100).toFixed(1) + "%)";
        if (g === 2) return "Clue boost " + t.pulse3.unique_vs_clone_leverage_ratio.toFixed(2) + "× (error -" + t.pulse3.simulated_quant_mse_reduction_pct.toFixed(1) + "%)";
        if (g === 3) return "Step-order score " + t.pulse4.z_swap.toFixed(2);
        if (g === 4) return "Broken-step alarm +" + t.pulse5.step_corruption_nll_sensitivity.toFixed(2);
        return "Hard-puzzle error " + t.pulse6.bpb_s2_high_holonomy.toFixed(2) + " · memory " + t.pulse6.delta_nll_long_ctx.toFixed(2);
      };
      for (let g = 0; g < 6; g++) {
        const tilt = gimbalTilts[g][0];
        const az = gimbalTilts[g][1];
        const ct = Math.cos(tilt), stt = Math.sin(tilt);
        const ca = Math.cos(az), sa = Math.sin(az);
        const uVec = [ca, 0, sa];
        const vVec = [-sa * ct, stt, ca * ct];
        const radG = 1.12 + (g % 2) * 0.08;
        const active = allSync || g === pIdx;
        const rC = active ? 1.55 : 0.92;
        const gC = active ? 0.45 : 0.30;
        const bC = active ? 1.75 : 1.38;
        geo.addCircle3D(0, -0.12, 0, uVec, vVec, radG, 96, rC, gC, bC, active ? 0.88 : 0.34, true, active ? 0.008 : 0);

        const pa = (g * Math.PI) / 3;
        const mx = Math.cos(pa) * (R_out + 0.38);
        const my = -0.12 + (g % 2 === 0 ? 0.16 : -0.16);
        const mz = Math.sin(pa) * (R_out + 0.38);
        st.pulseMarkers3D.push([mx, my, mz]);
        if (active) geo.addStar(mx, my, mz, 1.65, 0.86, 0.25, 7.2, 0.52);
        else geo.addStar(mx, my, mz, 0.45, 0.85, 1.4, 3.8, 0.26);

        probes.push({
          id: "pulse_" + g,
          x: mx,
          y: my,
          z: mz,
          label: "Checkup " + (g + 1) + " · " + PULSES[g].short.replace(/^\d+\.\s*/, ""),
          subtitle: PULSES[g].title,
          badge: "A " + (vecA[g] * 100).toFixed(0) + "% vs B " + (vecB[g] * 100).toFixed(0) + "%",
          color: active ? COLORS.amber : COLORS.magenta,
          group: "Scanner Checkup",
          radiusPx: 26,
          details: [
            { k: "AI A Result", v: pulseReadout(tomoA, g) },
            { k: "AI B Result", v: pulseReadout(tomoB, g) },
            { k: "Overall Brain Score (A / B)", v: tomoA && tomoB ? (tomoA.composite.overall_health_index * 100).toFixed(1) + "% vs " + (tomoB.composite.overall_health_index * 100).toFixed(1) + "%" : "N/A" },
            { k: "Laptop Memory / Time", v: tomoA ? tomoA.telemetry.peak_metal_gib.toFixed(2) + " GB · " + tomoA.telemetry.active_scan_elapsed_s.toFixed(1) + " sec" : "N/A" },
          ],
        });
      }

      // Dense selectable stations along Outer AI A Ring (24) and Inner AI B Core (18)
      for (let ti = 0; ti < 24; ti++) {
        const u = lerp(uStart, uEnd, ti / 23);
        const modA = C.evalCyclic6(vecA, u);
        const rTube = 0.16 + 0.15 * modA;
        const rr = R_out + rTube;
        const nearestP = Math.round(((u / (Math.PI * 2)) * 6) % 6) % 6;
        probes.push({
          id: "torusA_" + ti,
          x: rr * Math.cos(u),
          y: -0.12 + rTube * 0.25,
          z: rr * Math.sin(u),
          label: "AI A Outer Ring Spot #" + (ti + 1),
          subtitle: labelA + " · Outer Blue Scan Shell",
          badge: "Strength " + (modA * 100).toFixed(0) + "%",
          color: COLORS.cyan,
          group: "AI A Outer Ring",
          radiusPx: 18,
          details: [
            { k: "Checkup Strength", v: (modA * 100).toFixed(1) + "%" },
            { k: "Nearest Checkup", v: PULSES[nearestP].short },
            { k: "Ring Thickness", v: rTube.toFixed(3) },
            { k: "AI A Overall Score", v: tomoA ? (tomoA.composite.overall_health_index * 100).toFixed(1) + "%" : "N/A" },
          ],
        });
      }
      for (let bi = 0; bi < 18; bi++) {
        const u = (bi / 18) * Math.PI * 2;
        const modB = C.evalCyclic6(vecB, u);
        const rT = 0.12 + 0.16 * modB;
        const rr = R_in + rT;
        const x0 = rr * Math.cos(u), y0 = rT * 0.2, z0 = rr * Math.sin(u);
        const nearestP = Math.round(((u / (Math.PI * 2)) * 6) % 6) % 6;
        probes.push({
          id: "coreB_" + bi,
          x: x0,
          y: y0 * 0.78 - z0 * 0.62 - 0.10,
          z: y0 * 0.62 + z0 * 0.78,
          label: "AI B Inner Core Spot #" + (bi + 1),
          subtitle: labelB + " · Inner Gold Scan Core",
          badge: "Strength " + (modB * 100).toFixed(0) + "%",
          color: COLORS.orange,
          group: "AI B Inner Core",
          radiusPx: 18,
          details: [
            { k: "Checkup Strength", v: (modB * 100).toFixed(1) + "%" },
            { k: "Nearest Checkup", v: PULSES[nearestP].short },
            { k: "Core Thickness", v: rT.toFixed(3) },
            { k: "AI B Overall Score", v: tomoB ? (tomoB.composite.overall_health_index * 100).toFixed(1) + "%" : "N/A" },
          ],
        });
      }

      // 4. Floating Tilted "2D BENCHMARK SHADOW" Grid
      const sx = -1.02, sy = 0.86, sz = -0.35, sw = 0.46, sh = 0.32;
      const uG = [0.88, 0.08, 0.46];
      const vG = [-0.08, 0.98, 0.16];
      function gridPt(a, b) {
        return [
          sx + uG[0] * a * sw + vG[0] * b * sh,
          sy + uG[1] * a * sw + vG[1] * b * sh,
          sz + uG[2] * a * sw + vG[2] * b * sh,
        ];
      }
      geo.addGlassQuad(gridPt(-1, -1), gridPt(1, -1), gridPt(1, 1), gridPt(-1, 1), 0.18, 0.34, 0.56, 0.22);
      for (let i = -3; i <= 3; i++) {
        const f = i / 3;
        const a0 = gridPt(f, -1), a1 = gridPt(f, 1);
        const b0 = gridPt(-1, f), b1 = gridPt(1, f);
        geo.addRefLine(a0[0], a0[1], a0[2], a1[0], a1[1], a1[2], 0.56, 0.68, 0.84, i === 0 ? 0.42 : 0.2);
        geo.addRefLine(b0[0], b0[1], b0[2], b1[0], b1[1], b1[2], 0.56, 0.68, 0.84, i === 0 ? 0.42 : 0.2);
      }
      let pA = null, pB = null;
      for (let i = 0; i <= 24; i++) {
        const t = -1 + (2 * i) / 24;
        const qA = gridPt(t, -0.38 * Math.tanh(t * 1.9));
        const qB = gridPt(t, -0.68 * Math.tanh(t * 1.6));
        if (pA) {
          geo.addBoldGlowLine(pA[0], pA[1], pA[2], qA[0], qA[1], qA[2], 0.22, 0.85, 1.55, 0.82, 0.004);
          geo.addBoldGlowLine(pB[0], pB[1], pB[2], qB[0], qB[1], qB[2], 1.55, 0.68, 0.14, 0.82, 0.004);
        }
        pA = qA; pB = qB;
      }
      const crossPt = gridPt(0, 0);
      geo.addStar(crossPt[0], crossPt[1], crossPt[2], 1.6, 1.25, 0.72, 5.6, 0.48);
      const actM = st.pulseMarkers3D[pIdx];
      geo.addDashedLine(crossPt[0], crossPt[1], crossPt[2], actM[0], actM[1], actM[2], 18, 0.85, 0.9, 1.0, 0.45, true);
      geo.addDashedLine(crossPt[0], crossPt[1], crossPt[2], -0.45, -0.15, 0.35, 14, 0.65, 0.75, 0.9, 0.26, false);
      st.shadowAnchor = gridPt(1.05, 0.65);

      probes.push({
        id: "shadow_2d",
        x: crossPt[0],
        y: crossPt[1],
        z: crossPt[2],
        label: "Flat-Chart Crossover Trap",
        subtitle: "Where Everyday Filler-Word Scores Get Fooled Backward",
        badge: "Fake Flat Tie",
        color: COLORS.amber,
        group: "Flat Chart Shadow",
        details: [
          { k: "AI A Filler-Word Error", v: tomoA ? tomoA.pulse6.bpb_s0_boilerplate.toFixed(3) + " (lower=better)" : "N/A" },
          { k: "AI B Filler-Word Error", v: tomoB ? tomoB.pulse6.bpb_s0_boilerplate.toFixed(3) + " (lower=better)" : "N/A" },
          { k: "AI A Hard-Puzzle Error", v: tomoA ? tomoA.pulse6.bpb_s2_high_holonomy.toFixed(3) + " (lower=better)" : "N/A" },
          { k: "AI B Hard-Puzzle Error", v: tomoB ? tomoB.pulse6.bpb_s2_high_holonomy.toFixed(3) + " (lower=better)" : "N/A" },
        ],
      });
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const safeW = sr.right - sr.left;
      HUD.pill(ctx, sr.left + 2, sr.top + 11, st.labelA, { dot: COLORS.cyan, height: 20, font: "700 10.5px sans-serif", maxW: safeW - (isMaximal ? 120 : 124) });
      HUD.pill(ctx, sr.left + 2, sr.top + 34, st.labelB, { dot: COLORS.orange, height: 20, font: "600 10.5px sans-serif", maxW: safeW - (isMaximal ? 120 : 124) });
      if (st.shadowAnchor) {
        const sp = glInst.project(st.shadowAnchor[0], st.shadowAnchor[1], st.shadowAnchor[2]);
        if (sp.visible) {
          HUD.pill(ctx, sp.x, Math.max(sp.y, isMaximal ? sr.top + 12 : sr.top + 42), "Flat Chart Trap", { height: 19, font: "700 10px sans-serif", color: COLORS.amber, border: "rgba(251,191,36,0.38)" });
        }
      }
      if (isMaximal && st.pulseMarkers3D) {
        for (let g = 0; g < 6; g++) {
          const m = st.pulseMarkers3D[g];
          const pt = glInst.project(m[0], m[1] + 0.14, m[2]);
          if (pt.visible) {
            const act = st.pulseSel === "all" || g === st.pulseIdx;
            HUD.pill(ctx, pt.x, pt.y, PULSES[g].short, {
              align: "center",
              dot: act ? COLORS.amber : COLORS.magenta,
              height: 18,
              padX: 5,
              font: (act ? "700" : "600") + " 9.8px sans-serif",
              bg: "rgba(5,7,13,0.82)",
            });
          }
        }
      }
      const p = PULSES[st.pulseIdx];
      HUD.pill(
        ctx,
        sr.left + 2,
        sr.bottom - 11,
        st.pulseSel === "all" ? "All 6 Brain Checkups Running Together" : "Checkup " + p.short,
        { color: COLORS.amber, height: 20, font: "700 10.5px sans-serif", maxW: safeW - 72 }
      );
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to spin");
    },
  };

  // =========================================================================
  // VIEW 05: 05-spectral-pulse-landscape
  // =========================================================================
  STAGE_DEFS["05-spectral-pulse-landscape"] = {
    num: "05",
    slug: "05-spectral-pulse-landscape",
    chapterId: "chapter-1-mri-eval",
    essayCanvasId: "ch1-compare-canvas",
    plateFile: "plate_1_mri_eval_tomography.webp",
    chapterTag: "Chapter 1 · Predicting Real Problem-Solving",
    title: "How Well Brain Scans Predict Real Problem-Solving",
    shortTitle: "Score Predictor Pillars",
    takeaway: "Across 6 AI setups, the 30-second brain scan predicts real scores on 36 brand-new puzzles with a 99.1% match—while everyday word-guessing scores fall short at 64.3%.",
    particleLabel: "64,000 glowing dots",
    atlasMetrics: function (b) {
      const pc = b.ch1.track_b1.predictive_correlations;
      return [
        "Brain Scan Match: " + (pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "%",
        "Filler-Word Match: " + (pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% (weak)",
      ];
    },
    camera: {
      yaw: -0.24,
      pitch: 0.32,
      dist: 4.18,
      minDist: 1.7,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, 0.04, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.54,
      bloomWide: 0.38,
      exposure: 1.15,
      vignette: 0.12,
      pointScale: 3.7,
      fogNear: 2.0,
      fogFar: 7.8,
      autoSpin: 0.0,
    },
    defaultState: function () {
      return {
        duelKey: "iso_2p5",
        pulseIdx: 4,
        scaleMode: "linear",
      };
    },
    controls: function () {
      return [
        {
          type: "select",
          key: "duelKey",
          label: "Choose a Comparison",
          options: [
            { value: "iso_2p5", label: "Same File Size: Smart Shrink vs. Careless Shrink" },
            { value: "kv_4bit", label: "Shrunk Memory: Spike-Balanced vs. Unbalanced" },
            { value: "cross_sub", label: "Two Brain Designs: Qwen3 vs. Granite Hybrid" },
            { value: "clamp_sub", label: "Short-Memory Squeeze: Qwen3 vs. Granite Hybrid" },
            { value: "track_a", label: "Saved Lab Matchups (Weights, Memory & Designs)" },
            { value: "matrix_6", label: "All 6 AI Setups × All 6 Checkups (Full 3D Grid)" },
          ],
        },
        {
          type: "segmented",
          key: "pulseIdx",
          label: "Highlight Checkup",
          cols: 3,
          options: [
            { value: "0", label: "1. Width" },
            { value: "1", label: "2. Clarity" },
            { value: "2", label: "3. Spikes" },
            { value: "3", label: "4. Order" },
            { value: "4", label: "5. Math" },
            { value: "5", label: "6. Memory" },
          ],
        },
        {
          type: "segmented",
          key: "scaleMode",
          label: "Pillar Height Scale",
          options: [
            { value: "linear", label: "Standard Height" },
            { value: "sqrt", label: "Boost Small Bars" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      if (st.duelKey === "matrix_6") {
        const pc = b.ch1.track_b1.predictive_correlations;
        return [
          { label: "Overall Brain Scan Match", value: (pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% (highly reliable)", tone: "" },
          { label: "Checkup 5 Broken-Step Match", value: (pc.pulse5_step_corruption_sensitivity.vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% (reliable)", tone: "emerald" },
          { label: "Checkup 6 Hard-Puzzle Match", value: (pc.pulse6_bpb_s2_high_holonomy_neg.vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% (reliable)", tone: "magenta" },
          { label: "Filler-Word Score Match", value: (pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_r * 100).toFixed(1) + "% (unreliable)", tone: "rose" },
        ];
      }
      return C.getDuelSpec(st.duelKey || "iso_2p5").metrics;
    },
    build: function (geo, st, _t, isMaximal) {
      const pIdx = parseInt(st.pulseIdx !== undefined ? st.pulseIdx : 4, 10) || 0;
      st.pulseIdx = pIdx;
      const duelKey = st.duelKey || "iso_2p5";
      const scaleMode = st.scaleMode || "linear";
      const rng = mulberry32(31415 + pIdx * 29);

      const floorY = -0.68;
      const xSpan = 1.28;
      const zSpan = 0.78;
      const probes = [];

      // Perspective dark-glass floor grid
      for (let i = 0; i <= 8; i++) {
        const x = lerp(-xSpan, xSpan, i / 8);
        geo.addRefLine(x, floorY, -zSpan, x, floorY, zSpan, 0.44, 0.56, 0.74, 0.22);
      }
      for (let j = 0; j <= 5; j++) {
        const z = lerp(-zSpan, zSpan, j / 5);
        geo.addRefLine(-xSpan, floorY, z, xSpan, floorY, z, 0.44, 0.56, 0.74, 0.22);
      }

      // Elevated Rear N=36 Holdout Correlation Ribbon in maximal mode
      if (isMaximal) {
        const pc = B.ch1.track_b1.predictive_correlations;
        const corrNodes = [
          { label: "Overall Brain Scan", r: Math.abs(pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_r), p: pc.mri_composite_health_index.vs_holdout_choice_acc.pearson_p, col: [0.22, 0.96, 1.65], hex: COLORS.cyan },
          { label: "Broken-Step Checkup", r: Math.abs(pc.pulse5_step_corruption_sensitivity.vs_holdout_choice_acc.pearson_r), p: pc.pulse5_step_corruption_sensitivity.vs_holdout_choice_acc.pearson_p, col: [0.24, 1.38, 0.92], hex: COLORS.emerald },
          { label: "Hard-Puzzle Checkup", r: Math.abs(pc.pulse6_bpb_s2_high_holonomy_neg.vs_holdout_choice_acc.pearson_r), p: pc.pulse6_bpb_s2_high_holonomy_neg.vs_holdout_choice_acc.pearson_p, col: [1.35, 0.42, 1.65], hex: COLORS.magenta },
          { label: "All-Word Guessing", r: Math.abs(pc["1d_bpb_all_neg"].vs_holdout_choice_acc.pearson_r), p: pc["1d_bpb_all_neg"].vs_holdout_choice_acc.pearson_p, col: [1.55, 0.82, 0.16], hex: COLORS.amber },
          { label: "Filler-Word Guessing", r: Math.abs(pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_r), p: pc["1d_bpb_s0_boilerplate_neg"].vs_holdout_choice_acc.pearson_p, col: [1.58, 0.34, 0.52], hex: COLORS.rose },
        ];
        const zCorr = -0.78;
        const yCorr0 = 0.24;
        const hCorr = 0.68;
        geo.addRefLine(-xSpan * 0.92, yCorr0, zCorr, xSpan * 0.92, yCorr0, zCorr, 0.55, 0.68, 0.85, 0.30);
        let px = 0, py = 0, pcol = null;
        for (let s = 0; s <= 90; s++) {
          const u = s / 90;
          const x = lerp(-xSpan * 0.88, xSpan * 0.88, u);
          const rVal = clamp(catmullRom(corrNodes.map(function (c) { return c.r; }), u), 0.1, 1.0);
          const y = yCorr0 + rVal * hCorr;
          const c = plasmaColor(1.0 - u * 0.88, 1.12);
          if (s > 0) geo.addBoldGlowLine(px, py, zCorr, x, y, zCorr, c[0], c[1], c[2], 0.72, 0.004);
          for (let k = 0; k < 40; k++) {
            const fy = rng();
            geo.addPoint(x, lerp(yCorr0, y, fy), zCorr, c[0], c[1], c[2], 0.06 * fy, 1.5);
          }
          px = x; py = y; pcol = c;
          void pcol;
        }
        corrNodes.forEach(function (cn, ci) {
          const x = lerp(-xSpan * 0.88, xSpan * 0.88, ci / (corrNodes.length - 1));
          const y = yCorr0 + cn.r * hCorr;
          geo.addStar(x, y, zCorr, cn.col[0], cn.col[1], cn.col[2], 5.6, 0.44);
          probes.push({
            id: "corr_" + ci,
            x: x,
            y: y,
            z: zCorr,
            label: cn.label + " (36 New Puzzles)",
            subtitle: "How Accurately This Score Predicts Real Answers",
            badge: (cn.r * 100).toFixed(1) + "% match",
            color: cn.hex,
            group: "Score Predictor",
            details: [
              { k: "Prediction Match", v: (cn.r * 100).toFixed(1) + "%" },
              { k: "Reliability Check", v: cn.p < 0.05 ? "Highly reliable (not luck)" : "Unreliable (could be chance)" },
              { k: "AI Setups Tested", v: "6 real laptop AI setups" },
              { k: "Test Puzzles", v: "36 brand-new multi-step puzzles" },
            ],
          });
        });
      }

      if (isMaximal && duelKey === "matrix_6") {
        // All-6-Regime x 6-Pulse 3D Spectral Matrix Surface (~64,000 pts)
        const b1 = B.ch1.track_b1;
        const regOrder = b1.regime_order;
        const mat = regOrder.map(function (rk) { return C.tomoNormVec(b1.tomograms[rk]); });
        const nx = 260;
        const nz = 240;
        for (let iz = 0; iz < nz; iz++) {
          const v01 = iz / (nz - 1);
          const z = lerp(0.56, -0.52, v01);
          const rF = v01 * (regOrder.length - 1);
          const r0 = Math.min(regOrder.length - 2, Math.floor(rF));
          const rt = rF - r0;
          for (let ix = 0; ix < nx; ix++) {
            const u01 = ix / (nx - 1);
            const x = lerp(-xSpan * 0.92, xSpan * 0.92, u01);
            const val0 = catmullRom(mat[r0], u01);
            const val1 = catmullRom(mat[r0 + 1], u01);
            const val = clamp(lerp(val0, val1, rt), 0.04, 1.05);
            const y = floorY + (scaleMode === "sqrt" ? Math.sqrt(val) : val) * 1.15;
            const col = plasmaColor(clamp(val, 0, 1), 1.06);
            geo.addPoint(x, y, z, col[0], col[1], col[2], 0.12, 1.65 + 0.8 * val);
          }
        }
        // Regime ridges + star beacons at every (regime, pulse) coordinate
        for (let ri = 0; ri < regOrder.length; ri++) {
          const rk = regOrder[ri];
          const tomo = b1.tomograms[rk];
          const ho = b1.holdout[rk];
          const z = lerp(0.56, -0.52, ri / (regOrder.length - 1));
          let px = 0, py = 0;
          for (let s = 0; s <= 72; s++) {
            const u = s / 72;
            const x = lerp(-xSpan * 0.92, xSpan * 0.92, u);
            const v = clamp(catmullRom(mat[ri], u), 0.04, 1.05);
            const y = floorY + (scaleMode === "sqrt" ? Math.sqrt(v) : v) * 1.15;
            const c = plasmaColor(clamp(v, 0, 1), 1.15);
            if (s > 0) geo.addGlowLine(px, py, z, x, y, z, c[0], c[1], c[2], 0.42);
            px = x; py = y;
          }
          for (let pi = 0; pi < 6; pi++) {
            const x = lerp(-xSpan * 0.92, xSpan * 0.92, pi / 5);
            const v = mat[ri][pi];
            const y = floorY + (scaleMode === "sqrt" ? Math.sqrt(v) : v) * 1.15;
            const c = plasmaColor(clamp(v, 0, 1), 1.35);
            geo.addStar(x, y, z, c[0], c[1], c[2], pi === pIdx ? 6.0 : 4.0, 0.36);
            const friendlyReg = (C.LIVE_M4_BY_ID[rk] && C.LIVE_M4_BY_ID[rk].label) || rk;
            probes.push({
              id: "mat_" + ri + "_" + pi,
              x: x,
              y: y,
              z: z,
              label: friendlyReg + " · " + PULSES[pi].short,
              subtitle: "Measured Laptop Brain-Scan Score",
              badge: (v * 100).toFixed(0) + "%",
              color: pi === pIdx ? COLORS.amber : COLORS.cyan,
              group: friendlyReg,
              radiusPx: 22,
              details: [
                { k: "Checkup Score", v: (v * 100).toFixed(1) + "%" },
                { k: "Overall Brain Score", v: (tomo.composite.overall_health_index * 100).toFixed(1) + "%" },
                { k: "New Puzzle Accuracy", v: C.fmtPct(ho.choice_accuracy, 1) },
                { k: "Laptop Memory / Time", v: tomo.telemetry.peak_metal_gib.toFixed(2) + " GB · " + tomo.telemetry.active_scan_elapsed_s.toFixed(1) + " sec" },
              ],
            });
          }
        }
        st.pillarAnchors = null;
        st.probes = probes;
        return;
      }

      const spec = st.cmpBars ? st : C.getDuelSpec(duelKey);
      const bars = st.cmpBars || spec.cmpBars;
      const vecA = st.vecA || C.tomoNormVec(spec.tomoA);
      const vecB = st.vecB || C.tomoNormVec(spec.tomoB);

      // Back-rail 6-pulse continuous spectral wave horizon
      const zBack = -0.52;
      let paX = 0, paY = 0, pbX = 0, pbY = 0;
      const backSegs = isMaximal ? 120 : 90;
      const backCurtainPts = isMaximal ? 34 : 10;
      for (let i = 0; i <= backSegs; i++) {
        const u = i / backSegs;
        const x = lerp(-xSpan * 0.94, xSpan * 0.94, u);
        const hA = catmullRom(vecA, u) * 0.92;
        const hB = catmullRom(vecB, u) * 0.92;
        const yA = floorY + hA;
        const yB = floorY + hB;
        if (i > 0) {
          geo.addBoldGlowLine(paX, paY, zBack + 0.04, x, yA, zBack + 0.04, 0.22, 0.85, 1.55, 0.65, 0.004);
          geo.addBoldGlowLine(pbX, pbY, zBack - 0.06, x, yB, zBack - 0.06, 1.50, 0.64, 0.14, 0.58, 0.004);
        }
        for (let k = 0; k < backCurtainPts; k++) {
          const f = (k + rng()) / backCurtainPts;
          geo.addPoint(x, lerp(floorY, yA, f), zBack + 0.04, 0.18, 0.78, 1.38, (isMaximal ? 0.048 : 0.09) * f, 1.7);
          geo.addPoint(x, lerp(floorY, yB, f), zBack - 0.06, 1.42, 0.56, 0.14, (isMaximal ? 0.044 : 0.08) * f, 1.7);
        }
        paX = x; paY = yA; pbX = x; pbY = yB;
      }
      for (let pi = 0; pi < 6; pi++) {
        const x = lerp(-xSpan * 0.94, xSpan * 0.94, pi / 5);
        const yA = floorY + vecA[pi] * 0.92;
        const yB = floorY + vecB[pi] * 0.92;
        if (isMaximal) {
          geo.addStar(x, yA, zBack + 0.04, 0.28, 0.92, 1.65, pi === pIdx ? 6.0 : 3.8, 0.36);
          geo.addStar(x, yB, zBack - 0.06, 1.55, 0.72, 0.16, pi === pIdx ? 5.4 : 3.4, 0.32);
        }
        probes.push({
          id: "railA_p_" + pi,
          x: x,
          y: yA,
          z: zBack + 0.04,
          label: "AI A · " + PULSES[pi].short,
          subtitle: "6-Checkup Comparison Wave",
          badge: "A " + (vecA[pi] * 100).toFixed(0) + "%",
          color: COLORS.cyan,
          group: "AI A Wave",
          radiusPx: 22,
          details: [
            { k: "AI A Score", v: (vecA[pi] * 100).toFixed(1) + "%" },
            { k: "AI B Score", v: (vecB[pi] * 100).toFixed(1) + "%" },
            { k: "Difference (A - B)", v: ((vecA[pi] - vecB[pi]) * 100).toFixed(1) + " pts" },
            { k: "Checkup Description", v: PULSES[pi].title },
          ],
        });
        probes.push({
          id: "railB_p_" + pi,
          x: x,
          y: yB,
          z: zBack - 0.06,
          label: "AI B · " + PULSES[pi].short,
          subtitle: "6-Checkup Comparison Wave",
          badge: "B " + (vecB[pi] * 100).toFixed(0) + "%",
          color: COLORS.orange,
          group: "AI B Wave",
          radiusPx: 20,
          details: [
            { k: "AI B Score", v: (vecB[pi] * 100).toFixed(1) + "%" },
            { k: "AI A Score", v: (vecA[pi] * 100).toFixed(1) + "%" },
            { k: "Difference (B - A)", v: ((vecB[pi] - vecA[pi]) * 100).toFixed(1) + " pts" },
            { k: "Checkup Description", v: PULSES[pi].title },
          ],
        });
      }

      // 4 Twin Volumetric Spectral Pillars (~52,800 pts in maximal vs 13,600 in essay)
      st.pillarAnchors = [];
      const pillarW = 0.17;
      const pillarD = 0.16;
      const maxH = 1.24;
      const ptsPerPillar = isMaximal ? 6600 : 1700;

      function addVolumetricPillar(cx, cz, height, rgb, isFront) {
        const h = Math.max(0.06, height);
        const x0 = cx - pillarW * 0.5, x1 = cx + pillarW * 0.5;
        const z0 = cz - pillarD * 0.5, z1 = cz + pillarD * 0.5;
        const y0 = floorY, y1 = floorY + h;
        const gA = isFront ? 0.24 : 0.19;
        geo.addGlassQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], rgb[0], rgb[1], rgb[2], gA);
        geo.addGlassQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], rgb[0], rgb[1], rgb[2], gA);
        geo.addGlassQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], rgb[0], rgb[1], rgb[2], gA);
        geo.addGlassQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], rgb[0] * 1.2, rgb[1] * 1.2, rgb[2] * 1.2, gA * 1.3);
        const corners = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
        for (let k = 0; k < 4; k++) {
          const cA = corners[k], cB = corners[(k + 1) % 4];
          geo.addGlowLine(cA[0], y0, cA[1], cA[0], y1, cA[1], rgb[0], rgb[1], rgb[2], 0.58);
          geo.addBoldGlowLine(cA[0], y1, cA[1], cB[0], y1, cB[1], rgb[0] * 1.2, rgb[1] * 1.2, rgb[2] * 1.2, 0.82, 0.004);
        }
        const nSteps = Math.max(3, Math.floor(h * 14));
        for (let s = 1; s < nSteps; s++) {
          const yy = lerp(y0, y1, s / nSteps);
          const a = 0.16 + 0.25 * (s / nSteps);
          for (let k = 0; k < 4; k++) {
            const cA = corners[k], cB = corners[(k + 1) % 4];
            geo.addGlowLine(cA[0], yy, cA[1], cB[0], yy, cB[1], rgb[0], rgb[1], rgb[2], a);
          }
        }
        const aP = isMaximal ? 0.45 : 1.0;
        for (let i = 0; i < ptsPerPillar; i++) {
          const fx = lerp(x0, x1, rng());
          const fz = lerp(z0, z1, rng());
          const fyFrac = Math.pow(rng(), 0.72);
          const fy = lerp(y0, y1, fyFrac);
          const boost = 0.65 + 0.75 * fyFrac;
          geo.addPoint(fx, fy, fz, rgb[0] * boost, rgb[1] * boost, rgb[2] * boost, (0.18 + 0.22 * fyFrac) * aP, (1.8 + 1.4 * fyFrac) * (isMaximal ? 0.86 : 1.0));
        }
        geo.addStar(cx, y1 + 0.02, cz, rgb[0] * 1.3, rgb[1] * 1.3, rgb[2] * 1.3, 4.8, 0.36);
      }

      const rgbA = [0.18, 0.88, 1.52];
      const rgbB = [1.50, 0.64, 0.14];
      for (let i = 0; i < bars.length; i++) {
        const item = bars[i];
        const cx = lerp(-0.88, 0.88, i / Math.max(1, bars.length - 1));
        const rawA = clamp(Math.max(0, item.a) / item.max, 0.04, 1.0);
        const rawB = clamp(Math.max(0, item.b) / item.max, 0.04, 1.0);
        const hA = (scaleMode === "sqrt" ? Math.sqrt(rawA) : rawA) * maxH;
        const hB = (scaleMode === "sqrt" ? Math.sqrt(rawB) : rawB) * maxH;
        addVolumetricPillar(cx - 0.10, 0.24, hA, rgbA, true);
        addVolumetricPillar(cx + 0.10, -0.06, hB, rgbB, false);
        st.pillarAnchors.push({ x: cx, yTop: floorY + Math.max(hA, hB) + 0.15, yBase: floorY - 0.05, item: item });

        const delta = item.a - item.b;
        probes.push({
          id: "towerA_" + i,
          x: cx - 0.10,
          y: floorY + hA + 0.03,
          z: 0.24,
          label: item.k + " · AI A",
          subtitle: spec.labelA || "AI A Score Pillar",
          badge: item.a.toFixed(2) + item.unit,
          color: COLORS.cyan,
          group: "AI A Pillar",
          radiusPx: 24,
          details: [
            { k: "AI A Score", v: item.a.toFixed(2) + item.unit },
            { k: "AI B Score", v: item.b.toFixed(2) + item.unit },
            { k: "Gap (A - B)", v: (delta >= 0 ? "+" : "") + delta.toFixed(2) + item.unit },
            { k: "Height Scale", v: scaleMode === "sqrt" ? "Boosted small bars" : "Standard height" },
          ],
        });
        probes.push({
          id: "towerB_" + i,
          x: cx + 0.10,
          y: floorY + hB + 0.03,
          z: -0.06,
          label: item.k + " · AI B",
          subtitle: spec.labelB || "AI B Score Pillar",
          badge: item.b.toFixed(2) + item.unit,
          color: COLORS.orange,
          group: "AI B Pillar",
          radiusPx: 24,
          details: [
            { k: "AI B Score", v: item.b.toFixed(2) + item.unit },
            { k: "AI A Score", v: item.a.toFixed(2) + item.unit },
            { k: "Gap (B - A)", v: (-delta >= 0 ? "+" : "") + (-delta).toFixed(2) + item.unit },
            { k: "Comparison", v: spec.labelA + " vs. " + spec.labelB },
          ],
        });
        // Add mid-column spots so circling across pillar bodies selects them cleanly
        for (const frac of [0.35, 0.70]) {
          probes.push({
            id: "towerA_" + i + "_s" + Math.round(frac * 10),
            x: cx - 0.10,
            y: floorY + hA * frac,
            z: 0.24,
            label: item.k + " · AI A (" + Math.round(frac * 100) + "% up)",
            subtitle: spec.labelA || "AI A Score Pillar",
            badge: (item.a * frac).toFixed(2) + item.unit,
            color: COLORS.cyan,
            group: "AI A Pillar",
            radiusPx: 18,
            details: [
              { k: "AI A Full Score", v: item.a.toFixed(2) + item.unit },
              { k: "AI B Full Score", v: item.b.toFixed(2) + item.unit },
              { k: "Pillar Height", v: Math.round(frac * 100) + "% from base" },
              { k: "Comparison", v: spec.labelA },
            ],
          });
          probes.push({
            id: "towerB_" + i + "_s" + Math.round(frac * 10),
            x: cx + 0.10,
            y: floorY + hB * frac,
            z: -0.06,
            label: item.k + " · AI B (" + Math.round(frac * 100) + "% up)",
            subtitle: spec.labelB || "AI B Score Pillar",
            badge: (item.b * frac).toFixed(2) + item.unit,
            color: COLORS.orange,
            group: "AI B Pillar",
            radiusPx: 18,
            details: [
              { k: "AI B Full Score", v: item.b.toFixed(2) + item.unit },
              { k: "AI A Full Score", v: item.a.toFixed(2) + item.unit },
              { k: "Pillar Height", v: Math.round(frac * 100) + "% from base" },
              { k: "Comparison", v: spec.labelB },
            ],
          });
        }
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const safeW = sr.right - sr.left;
      HUD.title(
        ctx,
        st.duelKey === "matrix_6"
          ? "05 · All 6 AI Setups × All 6 Brain Checkups"
          : (isMaximal ? "05 · " : "") + "Checkup " + PULSES[st.pulseIdx].short + " · Side-by-Side Scores",
        isMaximal && st.duelKey === "matrix_6" ? "6 AI setups · Back ribbon: 99.1% brain-scan match vs 64.3% word-guessing" : null,
        { reserveTopRight: isMaximal ? 200 : 122 }
      );
      if (isMaximal) {
        const cLeft = glInst.project(-1.12, 0.96, -0.78);
        if (cLeft.visible) {
          HUD.pill(ctx, cLeft.x, Math.max(sr.top + 42, cLeft.y - 14), "36-Puzzle Prediction Accuracy · 99.1% vs 64.3%", {
            align: "left", dot: COLORS.emerald, height: 19, font: "600 10.2px sans-serif", bg: "rgba(5,7,13,0.82)",
          });
        }
      }
      if (st.pillarAnchors) {
        const slotW = (safeW - 8) / st.pillarAnchors.length;
        for (let i = 0; i < st.pillarAnchors.length; i++) {
          const an = st.pillarAnchors[i];
          const topP = glInst.project(an.x, an.yTop, 0.12);
          const cxHud = isMaximal && topP.visible ? topP.x : (sr.left + 4 + (i + 0.5) * slotW);
          const shortLbl = an.item.k
            .split("(")[0]
            .replace("Filler-Word Error", "Filler Err")
            .replace("Hard-Puzzle Error", "Hard Err")
            .replace("Broken-Step Catch", "Math Check")
            .replace("Long-Clue Memory Kept", "Memory")
            .replace("Long-Clue Memory", "Long Clue")
            .replace("Real Puzzle Score", "Puzzles")
            .replace("New Puzzle Accuracy", "Accuracy")
            .replace("Overall Brain Score", "Brain Score")
            .replace("Middle Width Health", "Mid Width")
            .replace("Step-Order Score", "Step Order")
            .replace("Clue-Protection Ratio", "Clue Boost")
            .replace("3-Bit Math Gain", "Math Gain")
            .replace("16K Memory Drift", "Mem Drift")
            .replace("Memory Spike Peak", "Mem Spike")
            .trim();
          const yVal = clamp(topP.visible ? topP.y - 8 : sr.top + 88, sr.top + 52, sr.bottom - 82);
          HUD.pill(ctx, cxHud, yVal, an.item.a.toFixed(2) + an.item.unit, {
            align: "center", dot: COLORS.cyan, height: 19, padX: 5, font: "700 10px sans-serif",
            border: "rgba(56,189,248,0.4)", maxW: slotW - 4,
          });
          HUD.pill(ctx, cxHud, yVal + 21, an.item.b.toFixed(2) + an.item.unit, {
            align: "center", dot: COLORS.orange, height: 19, padX: 5, font: "600 10px sans-serif",
            color: "#e2e8f0", border: "rgba(255,122,24,0.38)", maxW: slotW - 4,
          });
          HUD.pill(ctx, cxHud, sr.bottom - 12, shortLbl, {
            align: "center", height: 19, padX: 5, font: "600 9.8px sans-serif", color: "#cbd5e1", maxW: slotW - 4,
          });
        }
      }
    },
  };

  // =========================================================================
  // VIEW 06: 06-shortcut-angiography-crystals
  // =========================================================================
  STAGE_DEFS["06-shortcut-angiography-crystals"] = {
    num: "06",
    slug: "06-shortcut-angiography-crystals",
    chapterId: "chapter-2-angiography",
    essayCanvasId: "ch2-angiography-gl",
    plateFile: "plate_2_shortcut_angiography.webp",
    chapterTag: "Chapter 2 · Spotting Lucky Guesses & Fluff",
    title: "Real Thinking vs. Lucky Guesses & Smooth-Talking Fluff",
    shortTitle: "Real Thinking vs. Fluff",
    takeaway: "Over a third (35.7%) of 'correct' answers hid broken math steps, and corporate buzzwords fooled basic graders 95.3% of the time—until we strip away surface shortcuts.",
    particleLabel: "72,000 glowing dots",
    atlasMetrics: function (b) {
      return [
        "Hidden Broken Math: " + b.ch2.gate_s0.arithmetic_poisoned + "/" + b.ch2.gate_s0.positive_total + " (35.7%)",
        "Real Clean Accuracy: " + C.fmtPct(b.ch2.parkinsons_placebo.v11_optima_engineering_wr, 1),
      ];
    },
    camera: {
      yaw: 0.0,
      pitch: 0.10,
      dist: 5.38,
      minDist: 1.6,
      maxDist: 14.5,
      fov: 38,
      target: [0.0, -0.02, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.22,
      bloomKnee: 0.20,
      bloomTight: 0.58,
      bloomWide: 0.42,
      exposure: 1.18,
      vignette: 0.12,
      pointScale: 4.0,
      fogNear: 2.2,
      fogFar: 11.5,
      autoSpin: 0.0,
    },
    defaultState: function () {
      return {
        stage: 0,
        quench: 0.0,
        pulse5Regime: "default",
        fresnelAlpha: 0.65,
      };
    },
    controls: function (b) {
      const p5Opts = [{ value: "default", label: "4-Step Fluff Cleanup Demo" }];
      for (const row of b.ch2.live_pulse5_bars) {
        p5Opts.push({ value: row.key, label: row.label + " (alarm +" + row.step_sens.toFixed(2) + ")" });
      }
      return [
        {
          type: "segmented",
          key: "stage",
          label: "4-Step Fluff Cleanup",
          cols: 2,
          options: [
            { value: "0", label: "0: Raw Scores" },
            { value: "1", label: "1: Check Math" },
            { value: "2", label: "2: Fair Length" },
            { value: "3", label: "3: Strip Fluff" },
          ],
          onChangeState: function (st, val) {
            const idx = parseInt(val, 10) || 0;
            st.stage = idx;
            st.quench = [0.0, 0.38, 0.72, 1.0][idx];
          },
        },
        {
          type: "range",
          key: "quench",
          label: "Fade Out Surface Shortcuts",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) { return Math.round(v * 100) + "%"; },
          onChangeState: function (st, val) {
            st.stage = val < 0.2 ? 0 : val < 0.55 ? 1 : val < 0.88 ? 2 : 3;
          },
        },
        {
          type: "select",
          key: "pulse5Regime",
          label: "Test a Real AI Setup",
          options: p5Opts,
        },
        {
          type: "range",
          key: "fresnelAlpha",
          label: "Glass Shell Glow",
          min: 0.1,
          max: 1.0,
          step: 0.02,
          format: function (v) { return Math.round(v * 100) + "%"; },
        },
      ];
    },
    metrics: function (b, st) {
      const c2 = b.ch2;
      const regKey = st.pulse5Regime || "default";
      const reg = c2.live_pulse5_bars.find(function (r) { return r.key === regKey; });
      if (reg) {
        return [
          { label: "Selected AI Setup", value: reg.label, tone: "" },
          { label: "Broken-Step Alarm", value: "+" + reg.step_sens.toFixed(2) + " (higher = sharper)", tone: reg.step_sens > 0.4 ? "emerald" : "rose" },
          { label: "Real Thinking vs. Fluff", value: C.fmtPct(reg.struct_share, 0) + " real / " + C.fmtPct(reg.varnish_share, 0) + " fluff", tone: "amber" },
          { label: "Deep vs. Surface Activity", value: reg.mid_vs_shal.toFixed(2) + "× deeper inside", tone: "magenta" },
        ];
      }
      return [
        { label: "Hidden Broken Math", value: c2.gate_s0.arithmetic_poisoned + "/70 (" + c2.gate_s0.poisoned_pct.toFixed(1) + "% broken)", tone: "rose" },
        { label: "Smooth-Talk Trick", value: C.fmtPct(c2.parkinsons_placebo.v1_unconditional_wr, 1) + " -> " + C.fmtPct(c2.parkinsons_placebo.v11_varnish_free_wr, 1) + " (fair)", tone: "emerald" },
        { label: "Real Engineering Puzzles", value: C.fmtPct(c2.parkinsons_placebo.v11_optima_engineering_wr, 1) + " solved cleanly", tone: "" },
        { label: "Live Nudging Trial", value: "Stopped Early (Honest Failure)", tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const stage = parseInt(st.stage || 0, 10) || 0;
      const quench = st.quench !== undefined ? st.quench : [0.0, 0.38, 0.72, 0.96][stage];
      const fresnelMult = st.fresnelAlpha !== undefined ? st.fresnelAlpha / 0.65 : 1.0;
      const regKey = st.pulse5Regime || "default";
      const reg = regKey !== "default"
        ? B.ch2.live_pulse5_bars.find(function (r) { return r.key === regKey; })
        : null;
      const leftPower = reg ? clamp(0.35 + reg.step_sens * 0.85, 0.38, 1.18) : 1.0;
      const shortcutEnergy = reg
        ? clamp(1.0 - reg.step_sens / 0.92, 0.08, 1.0) * (1.0 - quench * 0.85)
        : clamp(1.0 - quench * 0.96, 0.04, 1.0);
      const rng = mulberry32(202602 + stage * 97);

      const lx = -1.16;
      const rx = 1.16;
      const icoR = 0.88;

      // Central calibrated divider axis
      geo.addRefLine(0, -1.02, 0, 0, 1.02, 0, 0.58, 0.68, 0.82, 0.28);
      geo.addRefLine(-0.18, 0, 0, 0.18, 0, 0, 0.58, 0.68, 0.82, 0.28);
      geo.addRefLine(-0.10, 0.82, 0, 0.10, 0.82, 0, 0.58, 0.68, 0.82, 0.24);
      geo.addRefLine(-0.10, -0.82, 0, 0.10, -0.82, 0, 0.58, 0.68, 0.82, 0.24);

      // LEFT CRYSTAL: True Internal Manifold Circulation
      geo.addIcosahedron(lx, 0, 0, icoR, [0.42, 0.72, 0.96, 0.20 * fresnelMult], [0.68, 0.86, 1.0, 0.48 * Math.min(1.3, fresnelMult)], 0.24, 0.22);
      geo.addBoldGlowLine(lx, icoR + 0.34, 0, lx, icoR, 0, 0.45 * leftPower, 1.05 * leftPower, 1.75 * leftPower, 0.82, 0.005);
      geo.addStar(lx, -icoR - 0.06, 0, 0.72 * leftPower, 1.25 * leftPower, 1.85 * leftPower, 7.5, 0.55);

      const coils = isMaximal
        ? [
            { y: 0.30, R: 0.24, r: 0.065, n: 13500, label: "Upper Thinking Ring (Layers 12–16)" },
            { y: 0.00, R: 0.42, r: 0.115, n: 29000, label: "Deep Middle Core (Layers 18–24)" },
            { y: -0.30, R: 0.24, r: 0.065, n: 13500, label: "Lower Output Ring (Layers 26–32)" },
          ]
        : [
            { y: 0.30, R: 0.24, r: 0.065, n: 2600, label: "Upper Ring" },
            { y: 0.00, R: 0.42, r: 0.115, n: 6300, label: "Middle Core" },
            { y: -0.30, R: 0.24, r: 0.065, n: 2600, label: "Lower Ring" },
          ];
      const coilAlpha = isMaximal ? 0.095 : 0.22;
      for (const c of coils) {
        for (let i = 0; i < c.n; i++) {
          const u = rng() * Math.PI * 2;
          const v = rng() * Math.PI * 2;
          const rr = c.R + c.r * Math.cos(v);
          const x = lx + rr * Math.cos(u);
          const y = c.y + c.r * Math.sin(v);
          const z = rr * Math.sin(u);
          const m = 0.5 + 0.5 * Math.sin(u * 2.0 + c.y * 4.0);
          geo.addPoint(
            x, y, z,
            lerp(0.18, 1.05, m) * leftPower,
            lerp(0.92, 0.36, m) * leftPower,
            lerp(1.58, 1.55, m) * leftPower,
            coilAlpha,
            (1.75 + rng() * 1.05) * (isMaximal ? 0.85 : 1.0)
          );
        }
        for (let s = 0; s < (isMaximal ? 22 : 14); s++) {
          const u = (s / (isMaximal ? 22 : 14)) * Math.PI * 2;
          const cu = Math.cos(u), su = Math.sin(u);
          let px = 0, py = 0, pz = 0;
          for (let iv = 0; iv <= 18; iv++) {
            const v = (iv / 18) * Math.PI * 2;
            const rr = c.R + c.r * Math.cos(v);
            const x = lx + rr * cu, y = c.y + c.r * Math.sin(v), z = rr * su;
            if (iv > 0) geo.addGlowLine(px, py, pz, x, y, z, 0.35 * leftPower, 0.85 * leftPower, 1.48 * leftPower, isMaximal ? 0.16 : 0.20);
            px = x; py = y; pz = z;
          }
        }
      }
      // Swirling helical filaments (16 in maximal vs 6 in essay)
      const nHelix = isMaximal ? 16 : 6;
      for (let h = 0; h < nHelix; h++) {
        const phi0 = (h / nHelix) * Math.PI * 2;
        const isViolet = h % 2 === 1;
        const cr = (isViolet ? 1.12 : 0.22) * leftPower;
        const cg = (isViolet ? 0.38 : 0.94) * leftPower;
        const cb = 1.65 * leftPower;
        let px = 0, py = 0, pz = 0;
        for (let s = 0; s <= 72; s++) {
          const u = s / 72;
          const y = lerp(icoR, -icoR, u);
          const env = Math.sin(u * Math.PI);
          const rad = 0.02 + Math.pow(env, 0.72) * 0.44;
          const ang = phi0 + u * Math.PI * 3.4;
          const x = lx + Math.cos(ang) * rad;
          const z = Math.sin(ang) * rad;
          if (s > 0) geo.addBoldGlowLine(px, py, pz, x, y, z, cr, cg, cb, isMaximal ? 0.38 : 0.56, 0.004);
          geo.addPoint(x, y, z, cr * 1.15, cg * 1.15, cb * 1.15, isMaximal ? 0.22 : 0.34, 2.2);
          px = x; py = y; pz = z;
        }
      }

      // RIGHT CRYSTAL: Dark Hollow Interior + Exterior Amber Shortcut Lightning
      const rEdgeA = lerp(0.28, 0.42, shortcutEnergy) * Math.min(1.3, fresnelMult);
      geo.addIcosahedron(rx, 0, 0, icoR, [0.24, 0.30, 0.40, 0.14 * fresnelMult], [0.56, 0.64, 0.74, rEdgeA], 0.06, -0.22);
      for (const c of coils) {
        for (let s = 0; s < 14; s++) {
          const u = (s / 14) * Math.PI * 2;
          const cu = Math.cos(u), su = Math.sin(u);
          let px = 0, py = 0, pz = 0;
          for (let iv = 0; iv <= 16; iv++) {
            const v = (iv / 16) * Math.PI * 2;
            const rr = c.R + c.r * Math.cos(v);
            const x = rx + rr * cu, y = c.y + c.r * Math.sin(v), z = rr * su;
            if (iv > 0) geo.addRefLine(px, py, pz, x, y, z, 0.42, 0.48, 0.58, 0.16);
            px = x; py = y; pz = z;
          }
        }
        geo.addCircle3D(rx, c.y, 0, [1, 0, 0], [0, 0, 1], c.R + c.r, 48, 0.42, 0.48, 0.58, 0.18, false);
        geo.addCircle3D(rx, c.y, 0, [1, 0, 0], [0, 0, 1], c.R - c.r, 48, 0.42, 0.48, 0.58, 0.14, false);
      }
      // Subtle cold ash ghost dust on hollow right interior in maximal mode (keeps density > 70k even when quenched!)
      if (isMaximal) {
        const nGhost = Math.round(lerp(13500, 4500, shortcutEnergy));
        for (let i = 0; i < nGhost; i++) {
          const u = rng() * Math.PI * 2;
          const v = rng() * Math.PI * 2;
          const rr = 0.42 + 0.115 * Math.cos(v);
          geo.addPoint(rx + rr * Math.cos(u), 0.115 * Math.sin(v), rr * Math.sin(u), 0.34, 0.42, 0.56, 0.045, 1.45);
        }
      }

      geo.addRefLine(rx, icoR + 0.34, 0, rx, icoR, 0, 0.65, 0.72, 0.85, 0.35);
      const boltPts = [[rx, icoR, 0]];
      if (shortcutEnergy > 0.02) {
        const nSegs = isMaximal ? 84 : 56;
        let px = rx, py = icoR, pz = 0;
        for (let s = 1; s <= nSegs; s++) {
          const u = s / nSegs;
          const y = lerp(icoR, -icoR, u);
          const shellR = Math.sin(u * Math.PI) * icoR * 0.94;
          const az = 0.28 + Math.sin(u * Math.PI * 2.1) * 0.42;
          const jitter = Math.sin(u * Math.PI) * 0.14 * (0.55 + 0.45 * shortcutEnergy);
          const x = rx + Math.cos(az) * shellR + (rng() - 0.5) * jitter;
          const z = Math.sin(az) * shellR + (rng() - 0.5) * jitter + 0.16 * Math.sin(u * Math.PI);
          boltPts.push([x, y, z]);
          const e = shortcutEnergy;
          if (e > 0.12) {
            geo.addBoldGlowLine(px, py, pz, x, y, z, 1.85 * e, 0.96 * e, 0.28 * e, 0.96 * e, 0.005 * e);
            geo.addGlowLine(px, py, pz, x, y, z, 1.95 * e, 1.45 * e, 0.85 * e, 0.88 * e);
          } else {
            geo.addGlowLine(px, py, pz, x, y, z, 0.95, 0.45, 0.18, 0.18);
          }
          const nSparks = Math.floor((isMaximal ? 130 : 26) * e);
          for (let k = 0; k < nSparks; k++) {
            const sp = 0.018 + 0.028 * e;
            geo.addPoint(
              lerp(px, x, rng()) + (rng() - 0.5) * sp,
              lerp(py, y, rng()) + (rng() - 0.5) * sp,
              lerp(pz, z, rng()) + (rng() - 0.5) * sp,
              1.68 * e, 0.78 * e, 0.16 * e,
              (isMaximal ? 0.12 : 0.24) * e,
              1.3 + rng() * 1.3 * e
            );
          }
          px = x; py = y; pz = z;
        }
        if (shortcutEnergy > 0.35) {
          const nForks = isMaximal ? 9 : 5;
          for (let b = 0; b < nForks; b++) {
            const idx = Math.min(boltPts.length - 1, Math.floor(((b + 1) / (nForks + 1)) * boltPts.length));
            let fx = boltPts[idx][0], fy = boltPts[idx][1], fz = boltPts[idx][2];
            for (let k = 0; k < 7; k++) {
              const nx = fx + (rng() - 0.35) * 0.14;
              const ny = fy - 0.065 - rng() * 0.055;
              const nz = fz + (rng() - 0.5) * 0.12;
              geo.addGlowLine(fx, fy, fz, nx, ny, nz, 1.55 * shortcutEnergy, 0.72 * shortcutEnergy, 0.16 * shortcutEnergy, 0.65 * shortcutEnergy);
              fx = nx; fy = ny; fz = nz;
            }
          }
        }
        geo.addStar(rx, -icoR - 0.06, 0, 1.65 * shortcutEnergy, 0.92 * shortcutEnergy, 0.36 * shortcutEnergy, 6.8 * Math.max(0.35, shortcutEnergy), 0.48 * shortcutEnergy);
      }

      const c2 = B.ch2;
      const probes = [
        {
          id: "left_core",
          x: lx, y: 0, z: 0.45,
          label: "Deep Real-Thinking Core",
          subtitle: "Active Middle Layers Solving Problems Honestly",
          badge: "80.5% real accuracy",
          color: COLORS.cyan,
          group: "Real Thinking Core",
          details: [
            { k: "Clean Engineering Puzzles", v: C.fmtPct(c2.parkinsons_placebo.v11_optima_engineering_wr, 1) },
            { k: "Software / Power Grid", v: C.fmtPct(c2.parkinsons_placebo.v11_optima_software_wr, 1) + " / " + C.fmtPct(c2.parkinsons_placebo.v11_optima_powergrid_wr, 1) },
            { k: "Granite Broken-Step Alarm", v: "+" + c2.live_pulse5_bars[0].step_sens.toFixed(2) },
            { k: "Sound Step-by-Step Math", v: "45 / 70 (" + c2.gate_s0.clean_sound_pct.toFixed(1) + "%)" },
          ],
        },
        {
          id: "left_apex",
          x: lx, y: icoR, z: 0,
          label: "Deep-Thought Entry Point",
          subtitle: "Where Questions Engage Full Internal Reasoning",
          badge: reg ? "Alarm +" + reg.step_sens.toFixed(2) : "Healthy",
          color: COLORS.magenta,
          group: "Real Thinking Core",
          details: [
            { k: "Deep vs. Surface Activity", v: reg ? reg.mid_vs_shal.toFixed(2) + "×" : "2.1×–3.8× deeper" },
            { k: "Halfway Problem Check", v: C.fmtPct(c2.gate5_scaling.platonic_p50_optima_wr, 1) },
            { k: "Finished-Pair Accuracy", v: C.fmtPct(c2.gate5_scaling.platonic_p50_both_completed_wr, 1) },
            { k: "Simple Word-Matching", v: C.fmtPct(c2.gate5_scaling.tfidf_within_optima_wr, 1) + " (coin flip)" },
          ],
        },
        {
          id: "right_hollow",
          x: rx, y: 0, z: 0,
          label: "Hollow Shortcut Interior",
          subtitle: "Empty Inside — Skips Real Step-by-Step Work",
          badge: "35.7% broken math",
          color: COLORS.rose,
          group: "Hollow Shortcut",
          details: [
            { k: "Hidden Broken Math", v: c2.gate_s0.arithmetic_poisoned + " / " + c2.gate_s0.positive_total + " (35.7%)" },
            { k: "Careless Shrink Alarm", v: "+" + c2.live_pulse5_bars[6].step_sens.toFixed(2) + " (barely reacts)" },
            { k: "Live Nudging Trial", v: "Stopped early (10.0% vs 16.7% simple rule)" },
            { k: "Fluff Faded Away", v: Math.round(quench * 100) + "%" },
          ],
        },
      ];
      if (boltPts.length > 10) {
        const midBolt = boltPts[Math.floor(boltPts.length * 0.45)];
        probes.push({
          id: "right_arc",
          x: midBolt[0], y: midBolt[1], z: midBolt[2],
          label: "Surface Shortcut Lightning",
          subtitle: "Smooth Corporate Buzzwords & Rambling Length Tricks",
          badge: "95.3% -> 56.3%",
          color: COLORS.amber,
          group: "Surface Shortcut",
          details: [
            { k: "Buzzword Trick (Raw)", v: C.fmtPct(c2.parkinsons_placebo.v1_unconditional_wr, 1) + " fooled" },
            { k: "After Stripping Style", v: C.fmtPct(c2.parkinsons_placebo.v11_varnish_free_wr, 1) + " (chance level)" },
            { k: "Rambling Length Trick", v: C.fmtPct(c2.gate5_scaling.raw_allpairs_wr, 1) + " -> " + C.fmtPct(c2.gate5_scaling.brownian_leace_wr, 1) },
            { k: "Shortcut Glow Left", v: Math.round(shortcutEnergy * 100) + "%" },
          ],
        });
        // Sample 16 spots along the exterior shortcut lightning path
        const bStep = Math.max(1, Math.floor(boltPts.length / 16));
        for (let bi = 2; bi < boltPts.length - 1; bi += bStep) {
          const bp = boltPts[bi];
          const frac = bi / Math.max(1, boltPts.length - 1);
          probes.push({
            id: "bolt_" + bi,
            x: bp[0], y: bp[1], z: bp[2],
            label: "Shortcut Lightning Spot #" + bi,
            subtitle: "Skims Around the Outside Instead of Thinking Deeply",
            badge: "Glow " + Math.round(shortcutEnergy * 100) + "%",
            color: COLORS.amber,
            group: "Surface Shortcut",
            radiusPx: 18,
            details: [
              { k: "Distance Down Shell", v: (frac * 100).toFixed(0) + "% top to bottom" },
              { k: "Shortcut Strength", v: (shortcutEnergy * 100).toFixed(1) + "%" },
              { k: "Cleanup Progress", v: (quench * 100).toFixed(0) + "% (Step " + stage + ")" },
              { k: "Buzzword Bias Left", v: C.fmtPct(lerp(c2.parkinsons_placebo.v1_unconditional_wr, c2.parkinsons_placebo.v11_varnish_free_wr, quench), 1) },
            ],
          });
        }
      }
      // 24 dense internal thinking nodes across the 3 left-crystal rings
      coils.forEach(function (c, ci) {
        const nNodes = ci === 1 ? 12 : 6;
        for (let ni = 0; ni < nNodes; ni++) {
          const ang = (ni / nNodes) * Math.PI * 2;
          const x = lx + (c.R + c.r * 0.5) * Math.cos(ang);
          const y = c.y;
          const z = (c.R + c.r * 0.5) * Math.sin(ang);
          probes.push({
            id: "coil_" + ci + "_" + ni,
            x: x, y: y, z: z,
            label: c.label + " · Spot #" + (ni + 1),
            subtitle: "Deep Internal Reasoning Activity",
            badge: "Strength " + (leftPower * 100).toFixed(0) + "%",
            color: ci === 1 ? COLORS.cyan : COLORS.magenta,
            group: "Real Thinking Core",
            radiusPx: 18,
            details: [
              { k: "Brain Layer Band", v: c.label },
              { k: "Ring Radius", v: c.R.toFixed(2) },
              { k: "Clean Engineering Accuracy", v: C.fmtPct(c2.parkinsons_placebo.v11_optima_engineering_wr, 1) },
              { k: "Halfway Warning Accuracy", v: C.fmtPct(c2.gate5_scaling.platonic_p50_both_completed_wr, 1) },
            ],
          });
        }
      });
      // 7 real AI broken-step checkup stations along the center divider
      c2.live_pulse5_bars.forEach(function (bar, bi) {
        const py = lerp(0.72, -0.72, bi / Math.max(1, c2.live_pulse5_bars.length - 1));
        const bCol = bar.step_sens > 0.5 ? COLORS.cyan : bar.step_sens > 0.2 ? COLORS.amber : COLORS.rose;
        geo.addStar(0, py, 0, bar.step_sens > 0.5 ? 0.35 : 1.5, bar.step_sens > 0.5 ? 1.1 : 0.55, bar.step_sens > 0.5 ? 1.7 : 0.28, 3.8, 0.32);
        probes.push({
          id: "p5reg_" + bar.key,
          x: 0, y: py, z: 0,
          label: "Broken-Step Test · " + bar.label,
          subtitle: "How Strongly This AI Notices a Corrupted Math Step",
          badge: "Alarm +" + bar.step_sens.toFixed(2),
          color: bCol,
          group: "AI Broken-Step Test",
          radiusPx: 20,
          details: [
            { k: "Broken-Step Alarm", v: "+" + bar.step_sens.toFixed(3) },
            { k: "Real Thinking / Fluff", v: C.fmtPct(bar.struct_share, 0) + " / " + C.fmtPct(bar.varnish_share, 0) },
            { k: "Deep vs. Surface Ratio", v: bar.mid_vs_shal.toFixed(2) + "×" },
            { k: "Smooth-Talk Shift", v: bar.varnish_shift.toFixed(3) },
          ],
        });
      });
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const midX = (sr.left + sr.right) * 0.5;
      const stage = parseInt(st.stage || 0, 10) || 0;
      const stageLabels = [
        "Step 0 · Raw Scores (Surface Shortcuts Active)",
        "Step 1 · Math Checked (-35.7% Lucky Guesses Caught)",
        "Step 2 · Length Balanced (Rambling Bias Removed)",
        "Step 3 · Fancy Wording Stripped (Shortcut Gone!)",
      ];
      HUD.pill(ctx, isMaximal ? midX : sr.left + 2, sr.top + 12, (isMaximal ? "06 · " : "") + stageLabels[stage], {
        align: isMaximal ? "center" : "left",
        font: "700 11.2px sans-serif",
        border: stage === 3 ? "rgba(52,211,153,0.45)" : "rgba(251,191,36,0.4)",
        color: stage === 3 ? COLORS.emerald : COLORS.amber,
        height: 22,
        maxW: (sr.right - sr.left) - (isMaximal ? 20 : 114),
      });
      const pL = glInst.project(-1.16, -0.96, 0);
      const pR = glInst.project(1.16, -0.96, 0);
      HUD.pill(ctx, pL.visible ? pL.x : sr.left + (sr.right - sr.left) * 0.26, sr.bottom - 14, "REAL THINKING · 80.5% ACCURACY", {
        align: "center", dot: COLORS.cyan, height: 21, font: "700 10.6px sans-serif", maxW: (sr.right - sr.left) * 0.46,
      });
      const rightTxt =
        stage === 0 ? "SURFACE SHORTCUT · 95.3% FOOLED" :
        stage === 1 ? "SURFACE SHORTCUT · 35.7% BROKEN MATH" :
        stage === 2 ? "SURFACE SHORTCUT · 42.6% FAIR" :
        "SURFACE SHORTCUT · EXTINGUISHED";
      HUD.pill(ctx, pR.visible ? pR.x : sr.left + (sr.right - sr.left) * 0.74, sr.bottom - 14, rightTxt, {
        align: "center", dot: stage === 3 ? COLORS.emerald : COLORS.orange, height: 21, font: "700 10.6px sans-serif", maxW: (sr.right - sr.left) * 0.46,
      });
    },
  };
})();
