/* High-Dimensional Brain Imaging: Parameterized WebGL2 Stage Builders (Views 07 - 12)
 * Shared by compact essay stages (density: "essay") and Maximal Theater (density: "maximal", 60k-85k pts + 3D probes).
 */
(function () {
  "use strict";

  const C = window.__OBSERVATORY_CORE__;
  if (!C) return;

  const B = C.B;
  const COLORS = C.COLORS;
  const clamp = C.clamp;
  const lerp = C.lerp;
  const smoothstep = C.smoothstep;
  const mulberry32 = C.mulberry32;
  const catmullRom = C.catmullRom;
  const plasmaColor = C.plasmaColor;
  const HUD = C.HUD;

  const STAGE_DEFS = (window.__OBSERVATORY_STAGES__ = window.__OBSERVATORY_STAGES__ || {});

  // Deterministic 4D Isotropic Gaussian sample for Gate #1 essay mode (18,000 pts)
  const GATE1_SAMPLES_ESSAY = (function () {
    const N = 18000;
    const rng = mulberry32(4400128);
    const out = new Float32Array(N * 4);
    function randn() {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(Math.PI * 2 * u2);
    }
    for (let i = 0; i < N; i++) {
      const a = randn(), b = randn(), c = randn(), d = randn();
      const r4 = Math.sqrt(a * a + b * b + c * c + d * d);
      const theta = Math.atan2(b, a);
      const phi = Math.atan2(c, Math.hypot(a, b));
      const scale = r4 * 0.29;
      let px = Math.cos(phi) * Math.cos(theta) * scale;
      let py = Math.sin(phi) * scale * 0.62;
      let pz = Math.cos(phi) * Math.sin(theta) * scale;
      if (pz > 0.14 && Math.abs(px) < pz * 0.72 && Math.abs(py) < 0.45) {
        pz = -pz * 0.85;
      }
      out[i * 4] = px;
      out[i * 4 + 1] = py;
      out[i * 4 + 2] = pz;
      out[i * 4 + 3] = r4;
    }
    return out;
  })();

  // Cached unit directions on S^2 for fast maximal Gate #1 d-dimensional soap-bubble sampling
  const GATE1_UNIT_DIRS = (function () {
    const N = 64000;
    const rng = mulberry32(8800426);
    const out = new Float32Array(N * 4); // ux, uy, uz, u01_quantile
    for (let i = 0; i < N; i++) {
      const th = rng() * Math.PI * 2;
      const z = rng() * 2 - 1;
      const rxy = Math.sqrt(Math.max(0, 1 - z * z));
      out[i * 4] = rxy * Math.cos(th);
      out[i * 4 + 1] = z * 0.64;
      out[i * 4 + 2] = rxy * Math.sin(th);
      out[i * 4 + 3] = Math.max(1e-5, Math.min(0.9999, rng()));
    }
    return out;
  })();

  // =========================================================================
  // VIEW 07: 07-so4-hopf-geodesic-bridge
  // =========================================================================
  STAGE_DEFS["07-so4-hopf-geodesic-bridge"] = {
    num: "07",
    slug: "07-so4-hopf-geodesic-bridge",
    chapterId: "chapter-3-platonic",
    essayCanvasId: "ch3-geodesic-canvas",
    plateFile: "plate_3_platonic_tensor_bridge.webp",
    chapterTag: "Chapter 3 · Shared Map Across AIs",
    title: "Taking the Safe Curved Bridge Between Ideas",
    shortTitle: "Curved Idea Bridge",
    takeaway: "A straight shortcut between two ideas dives right through an empty dead zone, while a curved path along the outer ring cuts off-track drift by 32.2% to 70.6%.",
    particleLabel: "74,000 glowing dots",
    atlasMetrics: function (b) {
      return [
        "Risk & Choice Drift Cut: -" + b.ch3.geodesic_suites.suite2_tree.midpoint_d_off_reduction_pct.toFixed(1) + "%",
        "Zero-Training Transfer: " + C.fmtPct(b.ch3.platonic_law.zeroshot_q2g_wr, 2),
      ];
    },
    camera: {
      yaw: 0.22,
      pitch: 0.36,
      dist: 4.15,
      minDist: 1.6,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, 0.0, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.16,
      vignette: 0.12,
      pointScale: 3.7,
      fogNear: 2.0,
      fogFar: 7.8,
      autoSpin: 0.045,
    },
    defaultState: function () {
      return {
        tVal: 0.50,
        autoSweep: false,
        suiteKey: "suite1_truth",
        nFibers: 64,
        phaseTwist: 0,
      };
    },
    controls: function () {
      return [
        {
          type: "range",
          key: "tVal",
          label: "Step Along the Path",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) { return Math.round(Number(v) * 100) + "%"; },
        },
        {
          type: "toggle",
          key: "autoSweep",
          label: "Move Along Path Automatically",
          onText: "Moving Along Path",
          offText: "Animate Path Travel",
        },
        {
          type: "segmented",
          key: "suiteKey",
          label: "Tested Idea Bridge",
          options: [
            { value: "suite1_truth", label: "Truth & Safety (-32.2%)" },
            { value: "suite2_tree", label: "Risk & Choices (-70.6%)" },
          ],
        },
        {
          type: "range",
          key: "nFibers",
          label: "Curved Guide Ribbons",
          min: 16,
          max: 80,
          step: 4,
          format: function (v) { return String(Math.round(v)); },
        },
        {
          type: "range",
          key: "phaseTwist",
          label: "Twist the Outer Ring",
          min: 0,
          max: 360,
          step: 5,
          format: function (v) { return Math.round(v) + "°"; },
        },
      ];
    },
    metrics: function (b, st) {
      const suite = b.ch3.geodesic_suites[st.suiteKey || "suite1_truth"];
      const tVal = st.tVal !== undefined ? st.tVal : 0.5;
      const gT = C.interpSweep(suite.geodesic, tVal);
      const cT = C.interpSweep(suite.chord, tVal);
      const pl = b.ch3.platonic_law;
      return [
        { label: "Curved Path Drift (" + Math.round(tVal * 100) + "%)", value: gT.d_off.toFixed(4) + " (" + gT.nll_ratio.toFixed(3) + "x cost)", tone: "" },
        { label: "Straight Shortcut Drift", value: cT.d_off.toFixed(4) + " (" + cT.nll_ratio.toFixed(3) + "x cost)", tone: "rose" },
        { label: "Halfway Drift Reduction", value: "-" + suite.midpoint_d_off_reduction_pct.toFixed(1) + "% (" + suite.angle_deg.toFixed(1) + "° turn)", tone: "emerald" },
        { label: "Zero-Training Qwen3 -> Granite", value: C.fmtPct(pl.zeroshot_q2g_wr, 2) + " (461x smaller)", tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const suite = st.suite || B.ch3.geodesic_suites[st.suiteKey || "suite1_truth"];
      st.suite = suite;
      const tVal = st.tVal !== undefined ? st.tVal : 0.5;
      st.geoAtT = st.geoAtT || C.interpSweep(suite.geodesic, tVal);
      st.chdAtT = st.chdAtT || C.interpSweep(suite.chord, tVal);
      const nFibers = isMaximal ? clamp(Math.round(st.nFibers || 64), 16, 80) : 28;
      const twistRad = ((st.phaseTwist || 0) * Math.PI) / 180.0;

      // Exact Pole A LEFT (-x) and Pole B RIGHT (+x) geometry preserved!
      const spanRad = (suite.angle_deg * Math.PI) / 180.0;
      const a0 = Math.PI + spanRad * 0.5;
      const a1 = Math.PI - spanRad * 0.5;
      const R = 0.94;
      const rTube = 0.26;
      const rng = mulberry32(30426 + suite.block_id);

      // 1. Stereographic SO(4) Clifford Torus (72,000 pts in maximal vs 20,000 in essay)
      const nTorus = isMaximal ? 72000 : 20000;
      const aTorus = isMaximal ? 0.075 : 0.16;
      const sScale = isMaximal ? 0.85 : 1.0;
      for (let i = 0; i < nTorus; i++) {
        const u = rng() * Math.PI * 2;
        const v = rng() * Math.PI * 2;
        const vTwist = v + u + twistRad;
        const rr = R + rTube * Math.cos(vTwist);
        const x = rr * Math.cos(u);
        const y = rTube * Math.sin(vTwist);
        const z = rr * Math.sin(u);
        const cMix = clamp((x + R + rTube) / (2 * (R + rTube)), 0, 1);
        const col = plasmaColor(cMix, 1.02);
        const densityBoost = 0.55 + 0.55 * Math.abs(Math.sin(vTwist));
        geo.addPoint(x, y, z, col[0] * densityBoost, col[1] * densityBoost, col[2] * densityBoost, aTorus, (1.75 + rng() * 1.15) * sScale);
      }

      // 2. Helical Hopf Fibration Streamlines
      const segF = isMaximal ? 84 : 72;
      for (let h = 0; h < nFibers; h++) {
        const v0 = (h / nFibers) * Math.PI * 2 + twistRad;
        let px = 0, py = 0, pz = 0, pcol = null;
        for (let s = 0; s <= segF; s++) {
          const u = (s / segF) * Math.PI * 2;
          const vt = v0 + u * 2.0;
          const rr = R + rTube * Math.cos(vt);
          const x = rr * Math.cos(u);
          const y = rTube * Math.sin(vt);
          const z = rr * Math.sin(u);
          const cMix = clamp((x + R + rTube) / (2 * (R + rTube)), 0, 1);
          const col = plasmaColor(cMix, 0.92);
          if (s > 0) {
            geo.addGlowLineGrad(px, py, pz, pcol[0], pcol[1], pcol[2], isMaximal ? 0.12 : 0.18, x, y, z, col[0], col[1], col[2], isMaximal ? 0.12 : 0.18);
          }
          px = x; py = y; pz = z; pcol = col;
        }
      }

      // 3. Central Origin Void Warning Core
      geo.addCircle3D(0, 0, 0, [1, 0, 0], [0, 0, 1], 0.44, 48, 1.25, 0.25, 0.42, 0.34, true);
      const nVoid = isMaximal ? 2200 : 450;
      for (let i = 0; i < nVoid; i++) {
        const th = rng() * Math.PI * 2;
        const ph = (rng() - 0.5) * Math.PI;
        const rr = 0.06 + rng() * 0.28;
        geo.addPoint(
          Math.cos(ph) * Math.cos(th) * rr,
          Math.sin(ph) * rr * 0.7,
          Math.cos(ph) * Math.sin(th) * rr,
          1.35, 0.22, 0.42, isMaximal ? 0.10 : 0.18, 2.2
        );
      }

      // 4. Pole A (Left Amber) & Pole B (Right Cyan)
      function shellPoint(ang) {
        const frac = (ang - a0) / (a1 - a0 || 1e-6);
        return [Math.sin(ang) * R, 0.26 * Math.sin(frac * Math.PI), -Math.cos(ang) * R];
      }
      const pA = [Math.sin(a0) * R, 0, -Math.cos(a0) * R];
      const pB = [Math.sin(a1) * R, 0, -Math.cos(a1) * R];
      st.pA = pA;
      st.pB = pB;
      geo.addIcosahedron(pA[0], pA[1], pA[2], 0.20, [1.4, 0.65, 0.15, 0.18], [1.6, 0.82, 0.24, 0.72], 0.45, 0.3);
      geo.addIcosahedron(pB[0], pB[1], pB[2], 0.20, [0.18, 0.85, 1.45, 0.18], [0.25, 0.96, 1.65, 0.72], 0.45, -0.3);

      // 5. Incandescent Sapphire-Cyan SO(4) Geodesic Ribbon
      let gxP = pA[0], gyP = pA[1], gzP = pA[2];
      for (let s = 1; s <= 64; s++) {
        const u = s / 64;
        const ang = lerp(a0, a1, u);
        const pt = shellPoint(ang);
        geo.addBoldGlowLine(gxP, gyP, gzP, pt[0], pt[1], pt[2], 0.26, 1.08, 1.78, 0.92, 0.008);
        geo.addPoint(pt[0], pt[1], pt[2], 0.35, 1.15, 1.85, 0.42, 2.8);
        gxP = pt[0]; gyP = pt[1]; gzP = pt[2];
      }

      // 6. Dashed Crimson 1D Euclidean Chord cutting straight through Origin Void
      geo.addDashedLine(pA[0], pA[1], pA[2], pB[0], pB[1], pB[2], 24, 1.62, 0.28, 0.48, 0.88, true);

      // 7. Live Wave-Packet Probe at t vs Crimson Chord Node
      const angT = lerp(a0, a1, tVal);
      const gAt = shellPoint(angT);
      const lAt = [lerp(pA[0], pB[0], tVal), lerp(pA[1], pB[1], tVal), lerp(pA[2], pB[2], tVal)];
      st.gAt = gAt;
      st.lAt = lAt;
      geo.addIcosahedron(gAt[0], gAt[1], gAt[2], 0.12, [0.35, 1.1, 1.8, 0.35], [0.6, 1.35, 2.0, 0.9], 0.72, tVal * 4.0);
      geo.addStar(gAt[0], gAt[1], gAt[2], 0.55, 1.35, 2.0, 8.2, 0.58);
      geo.addStar(lAt[0], lAt[1], lAt[2], 1.78, 0.32, 0.52, 7.6, 0.55);

      const probes = [
        {
          id: "wave_packet",
          x: gAt[0], y: gAt[1], z: gAt[2],
          label: "Curved Bridge Traveler (" + Math.round(tVal * 100) + "%)",
          subtitle: suite.title + " · Stays on the Safe Outer Ring",
          badge: "drift " + st.geoAtT.d_off.toFixed(4),
          color: COLORS.cyan,
          group: "Safe Curved Path",
          details: [
            { k: "Off-Track Drift", v: st.geoAtT.d_off.toFixed(4) },
            { k: "Straight Shortcut Drift", v: st.chdAtT.d_off.toFixed(4) },
            { k: "Language Mistake Cost", v: st.geoAtT.nll_ratio.toFixed(4) + "x" },
            { k: "Halfway Drift Cut", v: "-" + suite.midpoint_d_off_reduction_pct.toFixed(2) + "%" },
          ],
        },
        {
          id: "chord_node",
          x: lAt[0], y: lAt[1], z: lAt[2],
          label: "Straight Shortcut Marker (" + Math.round(tVal * 100) + "%)",
          subtitle: "Direct Line Cutting Through the Empty Middle",
          badge: "drift " + st.chdAtT.d_off.toFixed(4),
          color: COLORS.rose,
          group: "Straight Shortcut",
          details: [
            { k: "Shortcut Drift", v: st.chdAtT.d_off.toFixed(4) },
            { k: "Language Mistake Cost", v: st.chdAtT.nll_ratio.toFixed(4) + "x" },
            { k: "Curved Path Advantage", v: (st.chdAtT.d_off - st.geoAtT.d_off).toFixed(4) + " less drift" },
            { k: "Turn Angle", v: suite.angle_deg.toFixed(2) + "°" },
          ],
        },
        {
          id: "pole_a",
          x: pA[0], y: pA[1], z: pA[2],
          label: "Start Idea (0%)",
          subtitle: "Group " + suite.block_id + " Starting Position",
          badge: "Start",
          color: COLORS.amber,
          group: "Idea Endpoint",
          details: [
            { k: "Idea Group", v: "Group " + suite.block_id },
            { k: "Turn Angle to End", v: suite.angle_deg.toFixed(2) + "°" },
            { k: "Start Drift", v: suite.geodesic[0].d_off.toFixed(4) },
            { k: "Multi-Way Groups Found", v: B.ch3.multidim_blocks.eligible + " / " + B.ch3.multidim_blocks.total + " groups" },
          ],
        },
        {
          id: "pole_b",
          x: pB[0], y: pB[1], z: pB[2],
          label: "End Idea (100%)",
          subtitle: "Group " + suite.block_id + " Target Position",
          badge: "End",
          color: COLORS.cyan,
          group: "Idea Endpoint",
          details: [
            { k: "Idea Group", v: "Group " + suite.block_id },
            { k: "End Drift", v: suite.geodesic[suite.geodesic.length - 1].d_off.toFixed(4) },
            { k: "Zero-Training Transfer", v: C.fmtPct(B.ch3.platonic_law.zeroshot_q2g_wr, 2) },
            { k: "Background Fog Cleared", v: B.ch3.carrier_fog.raw_carrier_cosine.toFixed(3) + " -> " + B.ch3.carrier_fog.quotient_pairwise_cosine.toFixed(3) },
          ],
        },
        {
          id: "origin_void",
          x: 0, y: 0, z: 0,
          label: "Empty Dead Zone",
          subtitle: "Hollow Center Where Straight Shortcuts Lose Coherence",
          badge: "Halfway Hazard",
          color: COLORS.rose,
          group: "Empty Dead Zone",
          details: [
            { k: "Halfway Shortcut Drift", v: suite.midpoint_d_off_chord.toFixed(4) },
            { k: "Halfway Curved Drift", v: suite.midpoint_d_off_geodesic.toFixed(4) },
            { k: "Drift Cut via Curve", v: "-" + suite.midpoint_d_off_reduction_pct.toFixed(2) + "%" },
            { k: "Shared Rule Size", v: B.ch3.platonic_law.compression_ratio_x + "x smaller (10 numbers)" },
          ],
        },
      ];
      // All locked sweep checkpoints along BOTH the curved bridge and the straight shortcut
      suite.geodesic.forEach(function (row, idx) {
        if (idx === 0 || idx === suite.geodesic.length - 1) return;
        const pt = shellPoint(lerp(a0, a1, row.t));
        const chRow = suite.chord[idx] || C.interpSweep(suite.chord, row.t);
        if (isMaximal) geo.addStar(pt[0], pt[1], pt[2], 0.32, 0.96, 1.65, 3.6, 0.28);
        probes.push({
          id: "sweep_geo_" + idx,
          x: pt[0], y: pt[1], z: pt[2],
          label: "Curved Bridge Stop (" + Math.round(row.t * 100) + "%)",
          subtitle: "Measured Test Stop Along the Safe Outer Ring",
          badge: "drift " + row.d_off.toFixed(3),
          color: COLORS.emerald,
          group: "Safe Curved Path",
          radiusPx: 20,
          details: [
            { k: "Curved Path Drift", v: row.d_off.toFixed(4) },
            { k: "Straight Shortcut Drift", v: chRow.d_off.toFixed(4) },
            { k: "Curved Mistake Cost", v: row.nll_ratio.toFixed(4) + "x" },
            { k: "Shortcut Mistake Cost", v: chRow.nll_ratio.toFixed(4) + "x" },
          ],
        });
        const cpt = [lerp(pA[0], pB[0], row.t), lerp(pA[1], pB[1], row.t), lerp(pA[2], pB[2], row.t)];
        probes.push({
          id: "sweep_chd_" + idx,
          x: cpt[0], y: cpt[1], z: cpt[2],
          label: "Straight Shortcut Stop (" + Math.round(row.t * 100) + "%)",
          subtitle: "Direct Line Drifting Off the Idea Ring",
          badge: "drift " + chRow.d_off.toFixed(3),
          color: COLORS.rose,
          group: "Straight Shortcut",
          radiusPx: 18,
          details: [
            { k: "Straight Shortcut Drift", v: chRow.d_off.toFixed(4) },
            { k: "Curved Path Drift", v: row.d_off.toFixed(4) },
            { k: "Extra Off-Track Drift", v: "+" + (chRow.d_off - row.d_off).toFixed(4) },
            { k: "Shortcut Mistake Cost", v: chRow.nll_ratio.toFixed(4) + "x" },
          ],
        });
      });
      // 24 Outer Ring Ribbon stations
      for (let hi = 0; hi < 24; hi++) {
        const u = (hi / 24) * Math.PI * 2;
        const vt = u * 2.0 + twistRad;
        const rr = R + rTube * Math.cos(vt);
        probes.push({
          id: "hopf_shell_" + hi,
          x: rr * Math.cos(u),
          y: rTube * Math.sin(vt),
          z: rr * Math.sin(u),
          label: "Outer Ring Ribbon #" + (hi + 1),
          subtitle: "Sample Point on the Curved Idea Ring",
          badge: Math.round((u * 180) / Math.PI) + "°",
          color: COLORS.magenta,
          group: "Outer Idea Ring",
          radiusPx: 16,
          details: [
            { k: "Angle Around Ring", v: ((u * 180) / Math.PI).toFixed(1) + "°" },
            { k: "Ring Radius", v: rr.toFixed(3) },
            { k: "Ring Twist", v: Math.round(st.phaseTwist || 0) + "°" },
            { k: "Idea Group", v: "Group " + suite.block_id },
          ],
        });
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      HUD.title(ctx, (isMaximal ? "07 · " : "") + st.suite.title, null, { reserveTopRight: isMaximal ? 16 : 108 });
      HUD.pill(ctx, sr.left + 2, sr.bottom - 36, "Curved bridge drift (" + Math.round(st.tVal * 100) + "%) = " + st.geoAtT.d_off.toFixed(4), {
        dot: COLORS.cyan, height: 20, font: "700 11px sans-serif",
      });
      HUD.pill(ctx, sr.left + 2, sr.bottom - 12, "Straight shortcut drift (" + Math.round(st.tVal * 100) + "%) = " + st.chdAtT.d_off.toFixed(4), {
        dot: COLORS.rose, height: 20, font: "700 11px sans-serif",
      });
      const oP = glInst.project(0, -0.05, 0);
      if (oP.visible) {
        HUD.pill(ctx, oP.x, oP.y, "Empty Dead Zone", {
          align: "center", color: COLORS.rose, border: "rgba(251,113,133,0.42)", height: 19, font: "700 10.5px sans-serif",
        });
      }
      if (st.pA) {
        const aP = glInst.project(st.pA[0], st.pA[1] + 0.28, st.pA[2]);
        if (aP.visible) HUD.pill(ctx, aP.x, aP.y, "Start Idea", { align: "center", dot: COLORS.amber, height: 19, font: "600 10.5px sans-serif" });
      }
      if (st.pB) {
        const bP = glInst.project(st.pB[0], st.pB[1] + 0.28, st.pB[2]);
        if (bP.visible) HUD.pill(ctx, bP.x, bP.y, "End Idea", { align: "center", dot: COLORS.cyan, height: 19, font: "600 10.5px sans-serif" });
      }
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to rotate");
    },
  };

  // =========================================================================
  // VIEW 08: 08-gate1-hollow-donut-null
  // =========================================================================
  STAGE_DEFS["08-gate1-hollow-donut-null"] = {
    num: "08",
    slug: "08-gate1-hollow-donut-null",
    chapterId: "chapter-3-platonic",
    essayCanvasId: "ch3-gate1-canvas",
    plateFile: "plate_3_platonic_tensor_bridge.webp",
    chapterTag: "Chapter 3 · Reality Check #1",
    title: "The Fake Donut Trick: How Random Noise Fools Tests",
    shortTitle: "The Fake Donut Trick",
    takeaway: "Keeping only the loudest dots carves a fake hollow donut out of plain random noise — turning 120 false alarms in a gene AI back into 0 out of 128.",
    particleLabel: "68,000 glowing dots",
    atlasMetrics: function (b) {
      const g1 = b.ch3.gate1_clifford;
      return [
        "False Alarms Caught: " + g1.cellgemma_naive_fdr05 + "/128 -> " + g1.cellgemma_cond_fdr05 + "/128",
        "Real Unfiltered Ring: +" + b.ch6.torus_and_bpe_trap.tier1_qgm_z.toFixed(2) + " signal",
      ];
    },
    camera: {
      yaw: 0.28,
      pitch: 0.42,
      dist: 4.18,
      minDist: 1.7,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, 0.0, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.16,
      vignette: 0.12,
      pointScale: 3.7,
      fogNear: 2.0,
      fogFar: 7.8,
      autoSpin: 0.04,
    },
    defaultState: function () {
      return {
        topK: 14,
        cutDeg: 74,
        dimD: 4,
        showGhost: "1",
      };
    },
    controls: function () {
      return [
        {
          type: "range",
          key: "topK",
          label: "Keep Only Loudest Dots",
          min: 3,
          max: 100,
          step: 1,
          format: function (v) {
            const p = Math.round(v);
            return p === 100 ? "100% (All dots)" : "Top " + p + "% (" + Math.max(1, Math.round((p / 100) * 128)) + "/128)";
          },
        },
        {
          type: "range",
          key: "cutDeg",
          label: "3D Slice-Open Angle",
          min: 0,
          max: 150,
          step: 2,
          format: function (v) { return Math.round(v) + "°"; },
        },
        {
          type: "segmented",
          key: "dimD",
          label: "Number of Space Directions",
          cols: 5,
          options: [
            { value: "2", label: "2D" },
            { value: "3", label: "3D" },
            { value: "4", label: "4D*" },
            { value: "8", label: "8D" },
            { value: "16", label: "16D" },
          ],
        },
        {
          type: "segmented",
          key: "showGhost",
          label: "Thrown-Away Center Dots",
          options: [
            { value: "1", label: "Show Faded Dots" },
            { value: "0", label: "Hide Center" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      const topK = st.topK !== undefined ? st.topK : 14;
      const d = parseInt(st.dimD || 4, 10) || 4;
      const rCut = C.chiQuantile(topK / 100.0, d);
      const rMode = Math.sqrt(Math.max(0, d - 1));
      const g1 = b.ch3.gate1_clifford;
      return [
        { label: "Hole Radius Carved (" + d + "D)", value: rCut.toFixed(3) + " (Top " + Math.round(topK) + "%)", tone: topK < 25 ? "rose" : "" },
        { label: "Natural Bubble Peak", value: rMode.toFixed(3) + " (" + d + " directions)", tone: "amber" },
        { label: "CellGemma Gene AI Check", value: g1.cellgemma_naive_fdr05 + "/128 -> " + g1.cellgemma_cond_fdr05 + "/128 clean", tone: "emerald" },
        { label: "Qwen3 Language AI Check", value: g1.qwen_naive_fdr05 + "/128 -> " + g1.qwen_cond_fdr05 + "/128 clean", tone: "magenta" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const topK = st.topK !== undefined ? st.topK : 100;
      const d = isMaximal ? parseInt(st.dimD || 4, 10) || 4 : 4;
      const rCut = st.rCut !== undefined && !isMaximal ? st.rCut : C.chiQuantile(topK / 100.0, d);
      st.rCut = rCut;
      st.dimD = d;
      const isTrap = topK < 25;
      const cutDeg = isMaximal ? (st.cutDeg !== undefined ? st.cutDeg : 74) : 70;
      const showGhost = st.showGhost === undefined ? true : String(st.showGhost) !== "0";

      // Calibrated radial scale so d=4 matches exact 0.29 visual scale and higher d concentrates into a thin shell
      const rVisScale = 0.29 * (2.0 / Math.sqrt(d));
      const rMode = Math.sqrt(Math.max(0, d - 1));

      // Equatorial reference rings
      for (const rad of [0.42, 0.84, 1.26]) {
        geo.addCircle3D(0, -0.08, 0, [1, 0, 0], [0, 0, 1], rad, 72, 0.46, 0.58, 0.76, 0.20, false);
      }
      geo.addRefLine(-1.32, -0.08, 0, 1.32, -0.08, 0, 0.48, 0.60, 0.78, 0.22);
      geo.addRefLine(0, -0.08, -1.32, 0, -0.08, 1.32, 0.48, 0.60, 0.78, 0.22);

      // Glowing amber cutoff ring r_cut physically carving out the fake origin void!
      if (rCut > 0.05) {
        const rVis = clamp(rCut * rVisScale, 0.08, 1.48);
        geo.addCircle3D(0, -0.08, 0, [1, 0, 0], [0, 0, 1], rVis, 84, 1.65, 0.82, 0.18, 0.92, true, 0.006);
        geo.addCircle3D(0, -0.08, 0, [1, 0, 0], [0, 1, 0], rVis * 0.95, 64, 1.55, 0.68, 0.16, 0.44, true);
      }

      if (!isMaximal) {
        // Essay mode: exact 18,000-particle 4D Gaussian cloud
        const N = GATE1_SAMPLES_ESSAY.length / 4;
        for (let i = 0; i < N; i++) {
          const x = GATE1_SAMPLES_ESSAY[i * 4];
          const y = GATE1_SAMPLES_ESSAY[i * 4 + 1] - 0.08;
          const z = GATE1_SAMPLES_ESSAY[i * 4 + 2];
          const r4 = GATE1_SAMPLES_ESSAY[i * 4 + 3];
          if (r4 < rCut) {
            if (i % 3 === 0) geo.addPoint(x, y, z, 0.28, 0.34, 0.48, 0.032, 1.45);
          } else {
            const tCol = clamp((r4 - 0.8) / 3.0, 0, 1);
            if (isTrap) {
              geo.addPoint(x, y, z, lerp(1.55, 1.72, tCol), lerp(0.28, 0.76, tCol), lerp(0.52, 0.18, tCol), topK < 10 ? 0.42 : 0.28, topK < 10 ? 2.75 : 2.15);
            } else {
              const col = plasmaColor(1.0 - tCol * 0.65, 0.96);
              geo.addPoint(x, y, z, col[0], col[1], col[2], 0.15, 1.85);
            }
          }
        }
      } else {
        // Maximal mode: 64,000 importance-stratified chi_d particles so shell stays ultra-crisp at ANY Top-K!
        const qKeep = topK / 100.0;
        const cutTan = Math.tan((cutDeg * 0.5 * Math.PI) / 180.0);
        // Precompute small quantile LUT (512 bins) for O(1) chi_d inverse CDF!
        const lutRet = new Float32Array(513);
        const lutGhost = new Float32Array(513);
        for (let k = 0; k <= 512; k++) {
          const f = k / 512;
          // Retained shell: survival probability in [0.0004, qKeep]
          const survR = lerp(qKeep, 0.0004, f);
          lutRet[k] = C.chiQuantile(survR, d);
          // Extinguished inner core: survival probability in [qKeep, 0.9996]
          const survG = lerp(0.9996, qKeep, f);
          lutGhost[k] = C.chiQuantile(survG, d);
        }
        const nTotal = 64000;
        const nGhost = showGhost && topK < 99 ? Math.round(nTotal * clamp((1 - qKeep) * 0.38, 0.08, 0.36)) : 0;
        const nRet = nTotal - nGhost;
        const rRange = Math.max(1.2, Math.sqrt(d) * 1.45);

        for (let i = 0; i < nTotal; i++) {
          const ux = GATE1_UNIT_DIRS[i * 4];
          const uy = GATE1_UNIT_DIRS[i * 4 + 1];
          const uz = GATE1_UNIT_DIRS[i * 4 + 2];
          const uq = GATE1_UNIT_DIRS[i * 4 + 3];
          const idx = Math.min(511, (uq * 512) | 0);
          const isGhostPt = i >= nRet;
          const rVal = isGhostPt ? lutGhost[idx] : lutRet[idx];
          const sc = rVal * rVisScale;
          let px = ux * sc;
          const py = uy * sc - 0.08;
          let pz = uz * sc;
          if (cutDeg > 2 && pz > 0.08 && Math.abs(px) < pz * cutTan && Math.abs(py + 0.08) < 0.56) {
            pz = -pz * 0.85;
          }
          if (isGhostPt) {
            geo.addPoint(px, py, pz, 0.32, 0.40, 0.56, 0.030, 1.35);
          } else {
            const tCol = clamp((rVal - rMode * 0.5) / rRange, 0, 1);
            if (isTrap) {
              geo.addPoint(
                px, py, pz,
                lerp(1.55, 1.72, tCol), lerp(0.28, 0.78, tCol), lerp(0.50, 0.18, tCol),
                0.115, 1.75
              );
            } else {
              const col = plasmaColor(1.0 - tCol * 0.65, 0.96);
              geo.addPoint(px, py, pz, col[0], col[1], col[2], 0.085, 1.65);
            }
          }
        }
      }

      // Elevated 3D chi_d Radial PDF Ridge behind the cutaway cloud
      const zR = -1.08;
      const yBase = 0.28;
      const hMax = 0.74;
      const rMax = Math.max(4.6, Math.sqrt(d) * 2.1 + 1.4);
      let pdfPeak = 0.01;
      for (let i = 1; i <= 96; i++) {
        const pv = C.chiPDF((i / 96) * rMax, d);
        if (pv > pdfPeak) pdfPeak = pv;
      }
      geo.addRefLine(-1.12, yBase, zR, 1.12, yBase, zR, 0.62, 0.74, 0.88, 0.38);
      geo.addRefLine(-1.12, yBase, zR, -1.12, yBase + hMax, zR, 0.62, 0.74, 0.88, 0.38);
      let px = 0, py = 0;
      const rngP = mulberry32(80008 + d * 19);
      for (let i = 0; i <= 120; i++) {
        const r = (i / 120) * rMax;
        const pdf = C.chiPDF(r, d);
        const x = lerp(-1.12, 1.12, r / rMax);
        const y = yBase + (pdf / pdfPeak) * hMax;
        const kept = r >= rCut;
        if (i > 0) {
          if (kept) geo.addBoldGlowLine(px, py, zR, x, y, zR, isTrap ? 1.62 : 0.24, isTrap ? 0.38 : 0.88, isTrap ? 0.54 : 1.56, 0.86, 0.005);
          else geo.addRefLine(px, py, zR, x, y, zR, 0.52, 0.60, 0.74, 0.34);
        }
        if (kept && i % 2 === 0) {
          geo.addGlowLine(x, yBase, zR, x, y, zR, isTrap ? 1.48 : 0.20, isTrap ? 0.30 : 0.78, isTrap ? 0.48 : 1.42, 0.22);
        }
        if (isMaximal) {
          for (let k = 0; k < 34; k++) {
            const fy = rngP();
            geo.addPoint(
              x, lerp(yBase, y, fy), zR,
              kept ? (isTrap ? 1.55 : 0.24) : 0.42,
              kept ? (isTrap ? 0.38 : 0.86) : 0.50,
              kept ? (isTrap ? 0.52 : 1.52) : 0.64,
              kept ? 0.08 * fy : 0.025 * fy,
              1.5
            );
          }
        }
        px = x; py = y;
      }
      if (rCut > 0.05) {
        const xCut = lerp(-1.12, 1.12, Math.min(1, rCut / rMax));
        geo.addBoldGlowLine(xCut, yBase, zR, xCut, yBase + hMax, zR, 1.65, 0.82, 0.18, 0.92, 0.005);
      }

      const xMode = lerp(-1.12, 1.12, Math.min(1, rMode / rMax));
      const rVisCut = clamp(rCut * rVisScale, 0.12, 1.44);
      const g1 = B.ch3.gate1_clifford;
      const g1Probes = [
        {
          id: "rcut_ring",
          x: rVisCut, y: -0.08, z: 0,
          label: "Cutoff Ring (hole radius " + rCut.toFixed(2) + ")",
          subtitle: "Filter Keeping Only the Loudest " + Math.round(topK) + "% of Dots",
          badge: "Top " + (topK).toFixed(0) + "%",
          color: COLORS.amber,
          group: "Cutoff Ring",
          details: [
            { k: "Carved Hole Radius", v: rCut.toFixed(4) },
            { k: "Space Directions", v: d + "D" + (d === 4 ? " (Main Tested Case)" : " (Soap-Bubble Shell)") },
            { k: "Center Dots Dropped", v: (100 - topK).toFixed(0) + "% of random cloud" },
            { k: "Outcome", v: isTrap ? "FAKE HOLLOW DONUT ILLUSION" : "Unfiltered (No Fake Hole)" },
          ],
        },
        {
          id: "chi_mode",
          x: xMode, y: yBase + hMax, z: zR,
          label: "Natural Cloud Peak (radius " + rMode.toFixed(2) + ")",
          subtitle: "Where Pure Random Clouds Naturally Bunch Up in " + d + "D",
          badge: "Peak " + pdfPeak.toFixed(3),
          color: COLORS.cyan,
          group: "Distance Curve",
          details: [
            { k: "Peak Distance", v: rMode.toFixed(4) },
            { k: "Peak Crowd Height", v: pdfPeak.toFixed(4) },
            { k: "Relative Shell Thickness", v: (1 / Math.sqrt(d)).toFixed(3) },
            { k: "What This Shows", v: "Dropping quiet center dots fakes a donut hole" },
          ],
        },
        {
          id: "cellgemma_audit",
          x: 0, y: -0.08, z: 0,
          label: "Carved Fake Hole · Gene AI Audit",
          subtitle: "128 Groups Re-Checked Against Fair Random Noise",
          badge: "120/128 -> 0/128",
          color: COLORS.rose,
          group: "Fake Empty Hole",
          details: [
            { k: "Gene AI Naive Alarms", v: g1.cellgemma_naive_fdr05 + " / 128 false donuts" },
            { k: "Gene AI Fair Re-Check", v: g1.cellgemma_cond_fdr05 + " / 128 clean" },
            { k: "Qwen3 Naive -> Fair", v: g1.qwen_naive_fdr05 + "/128 -> " + g1.qwen_cond_fdr05 + "/128" },
            { k: "Real Unfiltered Ring", v: "+" + B.ch6.torus_and_bpe_trap.tier1_qgm_z.toFixed(3) + " signal (0% dropped)" },
          ],
        },
      ];
      // Dense selectable kept-shell points (24), dropped inner-core points (12), & curve stations (16)
      const qKeepP = topK / 100.0;
      const cutTanP = Math.tan((cutDeg * 0.5 * Math.PI) / 180.0);
      for (let si = 0; si < 24; si++) {
        const idx = si * 197 + 11;
        const ux = GATE1_UNIT_DIRS[idx * 4], uy = GATE1_UNIT_DIRS[idx * 4 + 1], uz = GATE1_UNIT_DIRS[idx * 4 + 2];
        const survR = lerp(qKeepP, 0.002, (si + 0.5) / 24);
        const rVal = C.chiQuantile(survR, d);
        const sc = rVal * rVisScale;
        let pxS = ux * sc, pyS = uy * sc - 0.08, pzS = uz * sc;
        if (cutDeg > 2 && pzS > 0.08 && Math.abs(pxS) < pzS * cutTanP && Math.abs(pyS + 0.08) < 0.56) pzS = -pzS * 0.85;
        g1Probes.push({
          id: "shell_pt_" + si,
          x: pxS, y: pyS, z: pzS,
          label: "Kept Outer Dot #" + (si + 1) + " (dist " + rVal.toFixed(2) + ")",
          subtitle: "Loudest " + Math.round(topK) + "% Random Dot Kept by Filter",
          badge: "dist " + rVal.toFixed(2),
          color: isTrap ? COLORS.rose : COLORS.cyan,
          group: "Kept Outer Ring",
          radiusPx: 18,
          details: [
            { k: "Distance From Center", v: rVal.toFixed(4) },
            { k: "Above Cutoff By", v: "+" + Math.max(0, rVal - rCut).toFixed(4) },
            { k: "Outer Tail Share", v: (survR * 100).toFixed(2) + "%" },
            { k: "Space Directions", v: d + "D" },
          ],
        });
      }
      if (topK < 99) {
        for (let gi = 0; gi < 12; gi++) {
          const idx = gi * 313 + 7000;
          const ux = GATE1_UNIT_DIRS[idx * 4], uy = GATE1_UNIT_DIRS[idx * 4 + 1], uz = GATE1_UNIT_DIRS[idx * 4 + 2];
          const survG = lerp(0.98, qKeepP, (gi + 0.5) / 12);
          const rVal = C.chiQuantile(survG, d);
          const sc = rVal * rVisScale;
          let pxG = ux * sc, pyG = uy * sc - 0.08, pzG = uz * sc;
          if (cutDeg > 2 && pzG > 0.08 && Math.abs(pxG) < pzG * cutTanP && Math.abs(pyG + 0.08) < 0.56) pzG = -pzG * 0.85;
          g1Probes.push({
            id: "ghost_pt_" + gi,
            x: pxG, y: pyG, z: pzG,
            label: "Dropped Center Dot #" + (gi + 1) + " (dist " + rVal.toFixed(2) + ")",
            subtitle: "Quiet Random Dot Thrown Away (Creates Fake Hole)",
            badge: "Dropped",
            color: COLORS.muted,
            group: "Dropped Center",
            radiusPx: 18,
            details: [
              { k: "Distance From Center", v: rVal.toFixed(4) },
              { k: "Below Cutoff By", v: "-" + Math.max(0, rCut - rVal).toFixed(4) },
              { k: "Outer Tail Share", v: (survG * 100).toFixed(1) + "%" },
              { k: "Status", v: "Thrown away by Top-" + Math.round(topK) + "% filter" },
            ],
          });
        }
      }
      for (let pi = 1; pi <= 16; pi++) {
        const r = (pi / 16) * rMax;
        const pdf = C.chiPDF(r, d);
        const kept = r >= rCut;
        g1Probes.push({
          id: "pdf_pt_" + pi,
          x: lerp(-1.12, 1.12, r / rMax),
          y: yBase + (pdf / pdfPeak) * hMax,
          z: zR,
          label: "Distance Curve Stop (" + r.toFixed(2) + ")",
          subtitle: kept ? "Kept Outer Tail (Above Cutoff)" : "Dropped Center Region (Below Cutoff)",
          badge: "crowd " + pdf.toFixed(3),
          color: kept ? (isTrap ? COLORS.rose : COLORS.cyan) : COLORS.amber,
          group: "Distance Curve",
          radiusPx: 16,
          details: [
            { k: "Distance From Center", v: r.toFixed(3) },
            { k: "Crowd Density", v: pdf.toFixed(4) },
            { k: "Filter Region", v: kept ? "Kept (outer shell)" : "Dropped (carved hole)" },
            { k: "Natural Bubble Peak", v: rMode.toFixed(3) },
          ],
        });
      }
      st.probes = g1Probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const d = st.dimD || 4;
      HUD.title(
        ctx,
        (isMaximal ? "08 · " : "") + "The Fake Donut Trick (" + d + "D Random Cloud)",
        st.topK < 15 ? "120/128 false alarms -> 0/128 clean" : "Drag the slider down to carve a fake donut hole",
        { reserveTopRight: isMaximal ? 140 : 122 }
      );
      if (st.rCut > 0.05) {
        HUD.pill(ctx, sr.right - 2, isMaximal ? sr.top + 12 : sr.top + 38, "Hole radius " + st.rCut.toFixed(2), {
          align: "right", color: COLORS.amber, border: "rgba(251,191,36,0.45)", height: 21, font: "700 10.8px sans-serif",
        });
      }
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to rotate");
    },
  };

  // =========================================================================
  // VIEW 09: 09-uncollapsed-sideband-chamber
  // =========================================================================
  STAGE_DEFS["09-uncollapsed-sideband-chamber"] = {
    num: "09",
    slug: "09-uncollapsed-sideband-chamber",
    chapterId: "chapter-4-sideband",
    essayCanvasId: "ch4-sideband-canvas",
    plateFile: "plate_4_live_manifold_sideband.webp",
    chapterTag: "Chapter 4 · Mind vs. Mouth & Safety Steering",
    title: "Reading the AI's Mind Before It Speaks",
    shortTitle: "Mind Before Mouth",
    takeaway: "Watching the AI's inner signals catches real thinking at Layer 20 (0.6894 vs 0.1278 at output), stops bad tries halfway, and stabilizes 93.3% of simulated crises.",
    particleLabel: "74,000 glowing dots",
    atlasMetrics: function (b) {
      return [
        "Inner Mind vs Output Mouth: " + b.ch4.mind_vs_mouth.epi_l20_agreement + " vs " + b.ch4.mind_vs_mouth.body_l33_agreement,
        "Smart Safety Steering: " + C.fmtPct(b.ch4.rk4_tournament.policies[0].stab_rate, 1),
      ];
    },
    camera: {
      yaw: 0.12,
      pitch: 0.27,
      dist: 4.88,
      minDist: 1.6,
      maxDist: 12.0,
      fov: 38,
      target: [0.0, -0.04, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.16,
      vignette: 0.12,
      pointScale: 3.8,
      fogNear: 2.4,
      fogFar: 10.5,
      autoSpin: 0.0,
    },
    defaultState: function () {
      return {
        mode: "depth",
        p: 0.56,
        autoPlay: false,
        trackIsolate: "all",
        sliceOpacity: 0.65,
      };
    },
    controls: function (_b, st) {
      const m = (st && st.mode) || "depth";
      const trackOpts =
        m === "depth"
          ? [
              { value: "all", label: "All 3 Depth Ridges" },
              { value: "mind", label: "Middle: Layer 20 Inner Mind" },
              { value: "kink", label: "Back: Sharp Decision Turn (0.92)" },
              { value: "mouth", label: "Front: Layer 33 Output Mouth" },
            ]
          : m === "horizon"
          ? [
              { value: "all", label: "All 4 Strategies + Swirl" },
              { value: "P5_Platonic_Bivector_Kink_Guard", label: "Brain-Shape Guard (Best)" },
              { value: "P2_Confidence_Entropy_LogProb_Guard", label: "Confidence Score Guard" },
              { value: "P3_Surface_Length_Repetition_Guard", label: "Word-Length Guard" },
              { value: "P0_Unpruned_Baseline", label: "No Early Stopping" },
            ]
          : [
              { value: "all", label: "Compare Smart vs. Blind Rule" },
              { value: "p5", label: "Context-Aware Steering (93.3% Safe)" },
              { value: "p3", label: "One-Size-Fits-All Rule (63.3% Backfire)" },
            ];
      return [
        {
          type: "segmented",
          key: "mode",
          label: "What to Inspect Inside",
          cols: 3,
          options: [
            { value: "depth", label: "Mind vs Mouth" },
            { value: "horizon", label: "Stop Early" },
            { value: "rk4", label: "Crisis Steering" },
          ],
          onChangeState: function (s) { s.trackIsolate = "all"; },
        },
        {
          type: "range",
          key: "p",
          label: "Progress Along Answer",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) { return Math.round(v * 100) + "%"; },
        },
        {
          type: "toggle",
          key: "autoPlay",
          label: "Animate Scanner Slice",
          onText: "Scanning Live",
          offText: "Play Scanner Sweep",
        },
        {
          type: "select",
          key: "trackIsolate",
          label: "Highlight One Track",
          options: trackOpts,
        },
        {
          type: "range",
          key: "sliceOpacity",
          label: "Scanner Glass Brightness",
          min: 0,
          max: 1,
          step: 0.05,
          format: function (v) { return Math.round(v * 100) + "%"; },
        },
      ];
    },
    metrics: function (b, st) {
      const p = st.p !== undefined ? st.p : 0.56;
      const mode = st.mode || "depth";
      const activeBlock = Math.min(17, Math.floor(p * 18));
      const reserve = Math.max(0.02, 1.0 - p * 0.96);
      if (mode === "depth") {
        const mm = b.ch4.mind_vs_mouth;
        const kn = b.ch4.kink;
        const li = Math.min(mm.n_layers - 1, Math.round(p * (mm.n_layers - 1)));
        const ki = Math.min(kn.x_grid.length - 1, Math.round(p * (kn.x_grid.length - 1)));
        return [
          { label: "Layer Scanned (0–35)", value: "Layer " + li + " (Mind " + mm.epi_agreement_by_layer[li].toFixed(4) + ")", tone: "" },
          { label: "Output Mouth Signal", value: "Layer 33 peak " + mm.body_l33_agreement + " (now " + mm.body_agreement_by_layer[li].toFixed(4) + ")", tone: "amber" },
          { label: "Sharp Decision Bend", value: kn.kappa[ki].toFixed(4) + " (" + kn.peak_ratio + "x @ " + kn.x_star + ")", tone: "magenta" },
          { label: "Answer Step", value: "#" + (activeBlock + 1) + " of 18", tone: "emerald" },
        ];
      }
      if (mode === "horizon") {
        const hz = b.ch4.search_horizon;
        const ti = Math.min(3, Math.floor(p * 3.99));
        const p5 = hz.policies.P5_Platonic_Bivector_Kink_Guard[ti];
        const p0 = hz.policies.P0_Unpruned_Baseline[ti];
        return [
          { label: "Check-In Point", value: Math.round(p5.tau * 100) + "% through answer", tone: "" },
          { label: "Brain-Shape Guard Accuracy", value: C.fmtPct(p5.top1_solve), tone: "emerald" },
          { label: "Work Saved by Stopping Early", value: p5.tokens_saved_pct.toFixed(1) + "%", tone: "amber" },
          { label: "No Early Stopping", value: C.fmtPct(p0.top1_solve), tone: "rose" },
        ];
      }
      const rk = b.ch4.rk4_tournament;
      const p5 = rk.policies[0];
      const p3 = rk.policies[3];
      return [
        { label: "Safety Cushion Left", value: Math.round(reserve * 100) + "%" + (reserve < 0.25 ? " (Danger Cliff)" : " (Safe)"), tone: reserve < 0.25 ? "rose" : "emerald" },
        { label: "Context-Aware Steering", value: C.fmtPct(p5.stab_rate) + " safe / " + C.fmtPct(p5.backfire_rate) + " backfire", tone: "" },
        { label: "One-Size-Fits-All Rule", value: C.fmtPct(p3.stab_rate) + " safe / " + C.fmtPct(p3.backfire_rate) + " backfire", tone: "rose" },
        { label: "Unseen Crisis Accuracy", value: (p5.auroc * 100).toFixed(1) + "% (" + rk.n_unseen + " unseen)", tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const p = st.p !== undefined ? st.p : 0.56;
      const mode = st.mode || "depth";
      const trackIso = st.trackIsolate || "all";
      const sliceOp = st.sliceOpacity !== undefined ? st.sliceOpacity : 0.65;
      st.activeBlock = Math.min(17, Math.floor(p * 18));
      st.reserve = Math.max(0.02, 1.0 - p * 0.96);

      const xMin = -1.62, xMax = 1.62;
      const zMin = -0.62, zMax = 0.62;
      const floorY = -0.78, deckY = -0.14;
      const rng = mulberry32(40404 + (mode === "depth" ? 1 : mode === "horizon" ? 2 : 3) * 131);

      // 1. Isometric Glass Chamber Frame
      geo.addRefLine(xMin, floorY, zMax, xMax, floorY, zMax, 0.56, 0.66, 0.80, 0.32);
      geo.addRefLine(xMin, floorY, zMin, xMax, floorY, zMin, 0.56, 0.66, 0.80, 0.24);
      geo.addRefLine(xMin, floorY, zMin, xMin, floorY, zMax, 0.56, 0.66, 0.80, 0.28);
      geo.addRefLine(xMax, floorY, zMin, xMax, floorY, zMax, 0.56, 0.66, 0.80, 0.28);
      geo.addRefLine(xMin, floorY, zMin, xMin, 0.88, zMin, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(xMax, floorY, zMin, xMax, 0.88, zMin, 0.52, 0.62, 0.78, 0.24);
      geo.addRefLine(xMin, 0.88, zMin, xMax, 0.88, zMin, 0.52, 0.62, 0.78, 0.22);

      // 2. 18-Tile 3D Token Stream Floor Track (register all 18 floor tokens as selectable!)
      const nTokens = 18;
      const activeTok = st.activeBlock;
      const tw = (xMax - xMin) / nTokens;
      const floorProbes = [];
      for (let i = 0; i < nTokens; i++) {
        const cx = lerp(xMin + tw * 0.5, xMax - tw * 0.5, i / (nTokens - 1));
        const hw = tw * 0.34;
        const hd = 0.085;
        const isAct = i === activeTok;
        const isPast = i < activeTok;
        geo.addGlassQuad(
          [cx - hw, floorY + 0.01, -hd], [cx + hw, floorY + 0.01, -hd],
          [cx + hw, floorY + 0.01, hd], [cx - hw, floorY + 0.01, hd],
          isAct ? 0.45 : isPast ? 0.65 : 0.38,
          isAct ? 1.15 : isPast ? 0.74 : 0.44,
          isAct ? 1.75 : isPast ? 0.88 : 0.56,
          isAct ? 0.78 : isPast ? 0.42 : 0.22
        );
        if (isAct) {
          geo.addBoldGlowLine(cx - hw, floorY + 0.02, hd, cx + hw, floorY + 0.02, hd, 0.35, 1.18, 1.85, 0.92, 0.004);
          geo.addStar(cx, floorY + 0.04, 0, 0.45, 1.25, 1.9, 6.0, 0.45);
        }
        floorProbes.push({
          id: "tok_" + i,
          x: cx, y: floorY + 0.03, z: 0,
          label: "Answer Step #" + (i + 1) + " of " + nTokens,
          subtitle: isAct ? "Currently Under the Scanner Slice" : isPast ? "Already Written Word Chunk" : "Upcoming Word Chunk",
          badge: Math.round(((i + 0.5) / nTokens) * 100) + "%",
          color: isAct ? COLORS.cyan : isPast ? COLORS.emerald : COLORS.muted,
          group: "Answer Word Track",
          radiusPx: 18,
          details: [
            { k: "Timeline Spot", v: "#" + (i + 1) + " / " + nTokens + " (" + (((i + 0.5) / nTokens) * 100).toFixed(1) + "%)" },
            { k: "Slice Status", v: isAct ? "ACTIVE UNDER SCANNER" : isPast ? "Already Spoken" : "Coming Up" },
            { k: "Active View", v: mode === "depth" ? "Mind vs Mouth" : mode === "horizon" ? "Stop Early" : "Crisis Steering" },
            { k: "Safety Cushion", v: Math.round(Math.max(0.02, 1.0 - ((i + 0.5) / nTokens) * 0.96) * 100) + "%" },
          ],
        });
      }

      // 3. Sliding Translucent 3D Tomographic Laser Slice Plane
      const playX = lerp(xMin + 0.04, xMax - 0.04, p);
      if (sliceOp > 0.02) {
        geo.addGlassQuad(
          [playX, floorY, zMin], [playX, floorY, zMax],
          [playX, 0.86, zMax], [playX, 0.86, zMin],
          0.24, 0.88, 1.48, 0.14 * sliceOp
        );
        geo.addGlowLine(playX, floorY, zMax, playX, 0.86, zMax, 0.30, 1.05, 1.72, 0.85 * sliceOp);
        geo.addGlowLine(playX, floorY, zMin, playX, 0.86, zMin, 0.22, 0.78, 1.38, 0.48 * sliceOp);
        geo.addGlowLine(playX, 0.86, zMin, playX, 0.86, zMax, 0.26, 0.88, 1.48, 0.55 * sliceOp);
      }

      const probes = [];
      if (mode === "depth") {
        const mm = B.ch4.mind_vs_mouth;
        const kn = B.ch4.kink;
        let kapMax = 0.5;
        for (let ki = 0; ki < kn.kappa.length; ki++) {
          if (kn.kappa[ki] > kapMax) kapMax = kn.kappa[ki];
        }
        function evalDepthY(u01, v01) {
          const epi = Math.max(0, catmullRom(mm.epi_agreement_by_layer, u01));
          const body = Math.max(0, catmullRom(mm.body_agreement_by_layer, u01));
          const kapNorm = Math.max(0, catmullRom(kn.kappa, u01)) / kapMax;
          const zBellKap = Math.exp(-Math.pow((v01 - 0.16) / 0.12, 2));
          const zBellEpi = Math.exp(-Math.pow((v01 - 0.50) / 0.14, 2));
          const zBellBody = Math.exp(-Math.pow((v01 - 0.84) / 0.12, 2));
          return deckY + kapNorm * 0.62 * zBellKap + epi * 1.18 * zBellEpi + body * 1.35 * zBellBody;
        }
        function trackDim(v01) {
          if (trackIso === "all") return 1.0;
          if (trackIso === "kink") return v01 < 0.33 ? 1.15 : 0.22;
          if (trackIso === "mind") return v01 >= 0.33 && v01 < 0.68 ? 1.15 : 0.22;
          return v01 >= 0.68 ? 1.15 : 0.22;
        }
        function depthTrackColor(u01, v01, boost) {
          if (v01 < 0.33) return plasmaColor(0.50, boost * 1.12);
          if (v01 < 0.68) return plasmaColor(clamp(0.98 - u01 * 0.30, 0.68, 1.0), boost * 1.05);
          return plasmaColor(0.06, boost * 1.15);
        }
        // 72,800 pts (260 x 280) in maximal vs 24,000 (160 x 150) in essay
        const nx = isMaximal ? 260 : 160;
        const nz = isMaximal ? 280 : 150;
        const epiArr = new Float32Array(nx);
        const bodyArr = new Float32Array(nx);
        const kapArr = new Float32Array(nx);
        for (let ix = 0; ix < nx; ix++) {
          const u01 = ix / (nx - 1);
          epiArr[ix] = Math.max(0, catmullRom(mm.epi_agreement_by_layer, u01)) * 1.18;
          bodyArr[ix] = Math.max(0, catmullRom(mm.body_agreement_by_layer, u01)) * 1.35;
          kapArr[ix] = (Math.max(0, catmullRom(kn.kappa, u01)) / kapMax) * 0.62;
        }
        const aBase = isMaximal ? 0.08 : 0.16;
        for (let iz = 0; iz < nz; iz++) {
          const v01 = iz / (nz - 1);
          const z = lerp(zMin, zMax, v01);
          const zBK = Math.exp(-Math.pow((v01 - 0.16) / 0.12, 2));
          const zBE = Math.exp(-Math.pow((v01 - 0.50) / 0.14, 2));
          const zBB = Math.exp(-Math.pow((v01 - 0.84) / 0.12, 2));
          const dim = trackDim(v01);
          for (let ix = 0; ix < nx; ix++) {
            const u01 = ix / (nx - 1);
            const x = lerp(xMin, xMax, u01);
            const y = deckY + kapArr[ix] * zBK + epiArr[ix] * zBE + bodyArr[ix] * zBB;
            const isNearSlice = Math.abs(x - playX) < 0.055 && sliceOp > 0.05;
            const c = depthTrackColor(u01, v01, 1.05 * dim);
            const hBoost = clamp((y - deckY) * 1.65 + 0.42, 0.38, 1.48) * (isNearSlice ? 1.55 : 1.0);
            geo.addPoint(x, y, z, c[0] * hBoost, c[1] * hBoost, c[2] * hBoost, (isNearSlice ? aBase * 2.4 : aBase) * dim, (isNearSlice ? 2.6 : 1.75) * (isMaximal ? 0.88 : 1.0));
          }
        }
        const nRib = isMaximal ? 48 : 24;
        for (let r = 0; r < nRib; r++) {
          const v01 = r / (nRib - 1);
          const z = lerp(zMin, zMax, v01);
          const dim = trackDim(v01);
          let px = 0, py = 0, pc = null;
          for (let s = 0; s <= 90; s++) {
            const u01 = s / 90;
            const x = lerp(xMin, xMax, u01);
            const y = evalDepthY(u01, v01);
            const c = depthTrackColor(u01, v01, 1.0 * dim);
            if (s > 0) geo.addGlowLineGrad(px, py, z, pc[0], pc[1], pc[2], (isMaximal ? 0.15 : 0.22) * dim, x, y, z, c[0], c[1], c[2], (isMaximal ? 0.15 : 0.22) * dim);
            px = x; py = y; pc = c;
          }
        }
        const marks = [
          { u: 20 / 35, v: 0.50, col: [0.3, 1.05, 1.7], hex: COLORS.cyan, label: "Layer 20 · Inner Mind Peak", badge: "0.6894", sub: "Middle Cyan Ridge · Strongest Deep Thinking Signal", details: [{ k: "Inner Mind Score", v: String(mm.epi_l20_agreement) }, { k: "Output Mouth Score", v: String(mm.body_l33_agreement) }, { k: "Mind vs. Mouth Ratio", v: (mm.epi_l20_agreement / mm.body_l33_agreement).toFixed(2) + "x stronger" }, { k: "Layers Scanned", v: String(mm.n_layers) }] },
          { u: kn.x_star, v: 0.16, col: [1.35, 0.38, 1.6], hex: COLORS.magenta, label: "Sharp Decision Turn (" + kn.x_star + ")", badge: kn.peak_ratio + "x", sub: "Back Magenta Ridge · Where the AI Pivots to an Answer", details: [{ k: "Turn Position", v: String(kn.x_star) }, { k: "Sharpness Spike", v: kn.peak_ratio + "x normal bend" }, { k: "Measured Track", v: "Deep reasoning trajectory" }, { k: "Peak Bend Score", v: kapMax.toFixed(4) }] },
          { u: 33 / 35, v: 0.84, col: [1.55, 0.68, 0.16], hex: COLORS.orange, label: "Layer 33 · Output Mouth", badge: "0.1278", sub: "Front Amber Ridge · Deep Signal Squeezed Down to Words", details: [{ k: "Output Mouth Peak", v: String(mm.body_l33_agreement) }, { k: "Inner Mind Peak", v: String(mm.epi_l20_agreement) }, { k: "What This Shows", v: "Rich internal thinking gets squeezed right before speaking" }, { k: "Depth Position", v: "Layer 33 of 35 (94.3%)" }] },
        ];
        st.landmarks = marks.map(function (m, mi) {
          const mx = lerp(xMin, xMax, m.u);
          const mz = lerp(zMin, zMax, m.v);
          const my = evalDepthY(m.u, m.v);
          geo.addRefLine(mx, floorY + 0.02, mz * 0.35, mx, my, mz, 0.78, 0.86, 0.96, 0.45);
          geo.addStar(mx, my, mz, m.col[0], m.col[1], m.col[2], 6.4, 0.5);
          probes.push({ id: "mark_" + mi, x: mx, y: my, z: mz, label: m.label, subtitle: m.sub, badge: m.badge, color: m.hex, group: "Key Landmark", details: m.details });
          return [mx, my, mz];
        });
        // Register ALL 36 Qwen3 layers along Mind Ridge + 12 Mouth Ridge + 12 Decision Turn stations
        for (let lay = 0; lay < mm.n_layers; lay++) {
          const u = lay / Math.max(1, mm.n_layers - 1);
          const mx = lerp(xMin, xMax, u);
          const my = evalDepthY(u, 0.50);
          if (isMaximal && lay % 5 === 0) geo.addStar(mx, my, 0, 0.28, 0.92, 1.55, 3.6, 0.26);
          probes.push({
            id: "layer_" + lay,
            x: mx, y: my, z: 0,
            label: "Layer " + lay + " · Inner Mind",
            subtitle: "Deep Thinking Signal Shared Across Different AIs",
            badge: "Mind " + mm.epi_agreement_by_layer[lay].toFixed(3),
            color: COLORS.cyan,
            group: "Inner Mind Ridge",
            radiusPx: 18,
            details: [
              { k: "Inner Mind Score", v: mm.epi_agreement_by_layer[lay].toFixed(4) },
              { k: "Output Mouth Score", v: mm.body_agreement_by_layer[lay].toFixed(4) },
              { k: "Depth Progress", v: Math.round(u * 100) + "%" },
              { k: "Mind vs. Mouth Ratio", v: (mm.epi_agreement_by_layer[lay] / Math.max(0.01, mm.body_agreement_by_layer[lay])).toFixed(2) + "x" },
            ],
          });
          if (lay % 3 === 0) {
            const mzMouth = lerp(zMin, zMax, 0.84);
            probes.push({
              id: "mouth_" + lay,
              x: mx, y: evalDepthY(u, 0.84), z: mzMouth,
              label: "Layer " + lay + " · Output Mouth",
              subtitle: "Front Amber Ridge Where Words Are Chosen",
              badge: "Mouth " + mm.body_agreement_by_layer[lay].toFixed(3),
              color: COLORS.orange,
              group: "Output Mouth Ridge",
              radiusPx: 16,
              details: [
                { k: "Output Mouth Score", v: mm.body_agreement_by_layer[lay].toFixed(4) },
                { k: "Inner Mind Score", v: mm.epi_agreement_by_layer[lay].toFixed(4) },
                { k: "Layer Depth", v: "Layer " + lay + " of " + (mm.n_layers - 1) },
                { k: "Peak Mouth (Layer 33)", v: String(mm.body_l33_agreement) },
              ],
            });
          }
        }
        const kStep = Math.max(1, Math.floor(kn.x_grid.length / 12));
        for (let ki = 0; ki < kn.x_grid.length; ki += kStep) {
          const u = clamp(kn.x_grid[ki], 0, 1);
          const mx = lerp(xMin, xMax, u);
          const mz = lerp(zMin, zMax, 0.16);
          probes.push({
            id: "kink_" + ki,
            x: mx, y: evalDepthY(u, 0.16), z: mz,
            label: "Decision Bend Spot (" + Math.round(kn.x_grid[ki] * 100) + "%)",
            subtitle: "Back Magenta Ridge Measuring How Sharply Thinking Turns",
            badge: "bend " + kn.kappa[ki].toFixed(3),
            color: COLORS.magenta,
            group: "Decision Bend Ridge",
            radiusPx: 16,
            details: [
              { k: "Position Along Path", v: kn.x_grid[ki].toFixed(4) },
              { k: "Sharp Bend Score", v: kn.kappa[ki].toFixed(5) },
              { k: "Peak Turn Position", v: kn.x_star + " (" + kn.peak_ratio + "x)" },
              { k: "What This Shows", v: "Sharpest corner before the AI commits" },
            ],
          });
        }
      } else if (mode === "horizon") {
        const hz = B.ch4.search_horizon;
        const vCx = lerp(xMin, xMax, (0.50 - 0.25) / 0.75);
        const vCy = 0.16;
        const nVortex = isMaximal ? 68000 : 19000;
        const aV = isMaximal ? 0.09 : 0.22;
        for (let i = 0; i < nVortex; i++) {
          const arm = i % 5;
          const rNorm = Math.pow(rng(), 0.78);
          const r = 0.06 + rNorm * 0.92;
          const swirlAng = (arm / 5) * Math.PI * 2 + r * 5.6 + (rng() - 0.5) * (0.42 + 0.45 * rNorm);
          const vx = vCx + Math.cos(swirlAng) * r * 1.15;
          const vz = Math.sin(swirlAng) * r * 0.54;
          const vy = vCy + Math.exp(-r * 2.2) * 0.42 - 0.18 * rNorm + Math.sin(swirlAng * 2) * 0.06;
          const c = plasmaColor(clamp(0.18 + rNorm * 0.72, 0, 1), 1.14);
          geo.addPoint(vx, vy, vz, c[0], c[1], c[2], aV * (1.15 - 0.55 * rNorm), (1.7 + rng() * 1.2) * (isMaximal ? 0.86 : 1.0));
        }
        const nArms = isMaximal ? 15 : 5;
        for (let arm = 0; arm < nArms; arm++) {
          let px = 0, py = 0, pz = 0, pc = null;
          for (let s = 0; s <= 64; s++) {
            const u = s / 64;
            const r = 0.05 + u * 0.92;
            const ang = (arm / nArms) * Math.PI * 2 + r * 5.6;
            const x = vCx + Math.cos(ang) * r * 1.15;
            const z = Math.sin(ang) * r * 0.54;
            const y = vCy + Math.exp(-r * 2.2) * 0.42 - 0.18 * u;
            const c = plasmaColor(0.15 + u * 0.75, 1.18);
            if (s > 0) geo.addGlowLineGrad(px, py, pz, pc[0], pc[1], pc[2], (isMaximal ? 0.28 : 0.42) * (1 - u * 0.5), x, y, z, c[0], c[1], c[2], (isMaximal ? 0.28 : 0.42) * (1 - u * 0.5));
            px = x; py = y; pz = z; pc = c;
          }
        }
        const pSpecs = [
          { k: "P5_Platonic_Bivector_Kink_Guard", name: "Brain-Shape Guard", z: 0.44, col: [0.24, 1.05, 1.75], hex: COLORS.cyan },
          { k: "P2_Confidence_Entropy_LogProb_Guard", name: "Confidence Guard", z: 0.18, col: [1.55, 0.78, 0.16], hex: COLORS.amber },
          { k: "P3_Surface_Length_Repetition_Guard", name: "Word-Length Guard", z: -0.18, col: [1.28, 0.36, 1.55], hex: COLORS.magenta },
          { k: "P0_Unpruned_Baseline", name: "No Early Stopping", z: -0.44, col: [0.68, 0.76, 0.92], hex: COLORS.muted },
        ];
        for (const ps of pSpecs) {
          const dim = trackIso === "all" || trackIso === ps.k ? 1.0 : 0.22;
          const arr = hz.policies[ps.k].map(function (r) { return r.top1_solve; });
          let px = 0, py = 0;
          for (let s = 0; s <= 60; s++) {
            const u = s / 60;
            const x = lerp(xMin + 0.12, xMax - 0.12, u);
            const val = catmullRom(arr, u);
            const y = deckY + ((val - 0.35) / 0.28) * 0.88;
            if (s > 0) geo.addBoldGlowLine(px, py, ps.z, x, y, ps.z, ps.col[0] * dim, ps.col[1] * dim, ps.col[2] * dim, (ps.k.startsWith("P5") ? 0.88 : 0.48) * dim, ps.k.startsWith("P5") ? 0.006 : 0.003);
            px = x; py = y;
          }
          hz.policies[ps.k].forEach(function (row, ri) {
            const x = lerp(xMin + 0.12, xMax - 0.12, (row.tau - 0.25) / 0.75);
            const y = deckY + ((row.top1_solve - 0.35) / 0.28) * 0.88;
            geo.addStar(x, y, ps.z, ps.col[0] * dim, ps.col[1] * dim, ps.col[2] * dim, ps.k.startsWith("P5") ? 5.6 : 4.0, 0.38 * dim);
            probes.push({
              id: ps.k + "_" + ri,
              x: x, y: y, z: ps.z,
              label: ps.name + " at " + Math.round(row.tau * 100) + "%",
              subtitle: "Live Check-In for Stopping Bad Answers Early",
              badge: C.fmtPct(row.top1_solve, 1),
              color: ps.hex,
              group: ps.name,
              radiusPx: 22,
              details: [
                { k: "Top-Answer Accuracy", v: C.fmtPct(row.top1_solve, 2) },
                { k: "Survivor Group Vote", v: C.fmtPct(row.survivor_maj, 2) },
                { k: "Work Saved", v: row.tokens_saved_pct.toFixed(1) + "%" },
                { k: "Check-In Point", v: Math.round(row.tau * 100) + "% through answer" },
              ],
            });
          });
        }
        // 20 Halfway Swirl spiral stations around 50%
        for (let vi = 0; vi < 20; vi++) {
          const u = (vi + 0.5) / 20;
          const r = 0.08 + u * 0.85;
          const ang = (vi % 5) * ((Math.PI * 2) / 5) + r * 5.6;
          probes.push({
            id: "vortex_" + vi,
            x: vCx + Math.cos(ang) * r * 1.15,
            y: vCy + Math.exp(-r * 2.2) * 0.42 - 0.18 * u,
            z: Math.sin(ang) * r * 0.54,
            label: "Halfway Swirl Point #" + (vi + 1),
            subtitle: "Mid-Answer Thinking Swirl Peak at 50%",
            badge: "radius " + r.toFixed(2),
            color: COLORS.magenta,
            group: "Halfway Thinking Swirl",
            radiusPx: 16,
            details: [
              { k: "Swirl Radius", v: r.toFixed(3) },
              { k: "Halfway Peak Score", v: "72.2% vs 47.3% word-count guess" },
              { k: "Spiral Arm", v: "#" + ((vi % 5) + 1) + " of 5" },
              { k: "Fair Length Adjustment", v: "Adjusted so long answers get no free boost" },
            ],
          });
        }
        geo.addRefLine(vCx, floorY + 0.02, 0, vCx, vCy + 0.38, 0, 0.82, 0.88, 0.98, 0.48);
        st.vortexPeak = [vCx, vCy + 0.44, 0];
      } else {
        // 16D RK4 Counter-Torque Reserve Cliff (~66,000 pts in maximal vs 18,000 in essay)
        const nx = isMaximal ? 260 : 160;
        const nz = isMaximal ? 240 : 100;
        const aS = isMaximal ? 0.068 : 0.14;
        for (let iz = 0; iz < nz; iz++) {
          const v01 = iz / (nz - 1);
          const z = lerp(zMin, zMax, v01);
          for (let ix = 0; ix < nx; ix++) {
            const u01 = ix / (nx - 1);
            const x = lerp(xMin, xMax, u01);
            const cliff = u01 > 0.44 ? Math.pow((u01 - 0.44) / 0.56, 2.15) * 0.88 * (0.45 + 0.55 * v01) : 0;
            const safeShelf = u01 > 0.44 ? Math.sin(clamp((u01 - 0.44) / 0.56, 0, 1) * Math.PI * 0.5) * 0.36 * (1 - v01) : 0;
            const y = 0.08 - cliff + safeShelf + Math.sin(u01 * 9 + v01 * 5) * 0.04;
            const isCliff = v01 > 0.48 && u01 > 0.44;
            const dim = trackIso === "all" ? 1.0 : (trackIso === "p3" ? (isCliff ? 1.2 : 0.25) : (!isCliff ? 1.2 : 0.25));
            const col = isCliff
              ? [1.55, lerp(0.55, 0.22, (u01 - 0.44) / 0.56), 0.24]
              : [0.20, lerp(0.74, 1.05, u01), 1.56];
            geo.addPoint(x, y, z, col[0] * dim, col[1] * dim, col[2] * dim, aS * dim, 1.7);
          }
        }
        const nTraj = isMaximal ? 42 : 24;
        const dimP5 = trackIso === "p3" ? 0.20 : 1.0;
        const dimP3 = trackIso === "p5" ? 0.20 : 1.0;
        for (let k = 0; k < nTraj; k++) {
          const spread = ((k / (nTraj - 1)) - 0.5) * 0.32;
          let px = 0, py = 0, pz = 0;
          for (let s = 0; s <= 64; s++) {
            const u = s / 64;
            const x = lerp(xMin + 0.08, xMax - 0.08, u);
            const dip = Math.sin(u * Math.PI) * 0.24 * (1 - u * 0.42);
            const lift = smoothstep(0.42, 0.88, u) * 0.42;
            const y = 0.06 - dip + lift + Math.sin(u * 12 + k) * 0.025;
            const z = lerp(spread, -0.34 + spread * 0.65, smoothstep(0.35, 0.9, u));
            if (s > 0) {
              if (k === (nTraj >> 1)) geo.addBoldGlowLine(px, py, pz, x, y, z, 0.34 * dimP5, 1.25 * dimP5, 1.92 * dimP5, 0.94 * dimP5, 0.007);
              else geo.addGlowLine(px, py, pz, x, y, z, 0.22 * dimP5, 0.92 * dimP5, 1.58 * dimP5, 0.26 * dimP5);
            }
            if (s % 2 === 0) geo.addPoint(x, y, z, 0.28 * dimP5, 1.08 * dimP5, 1.76 * dimP5, 0.20 * dimP5, 1.9);
            px = x; py = y; pz = z;
          }
        }
        for (let k = 0; k < nTraj; k++) {
          const spread = ((k / (nTraj - 1)) - 0.5) * 0.30;
          let px = 0, py = 0, pz = 0;
          for (let s = 0; s <= 64; s++) {
            const u = s / 64;
            const x = lerp(xMin + 0.08, xMax - 0.08, u);
            const plunge = u > 0.42 ? Math.pow((u - 0.42) / 0.58, 2.05) * 0.84 : 0;
            const y = 0.04 - plunge + Math.cos(u * 10 + k) * 0.025;
            const z = lerp(spread, 0.34 + spread * 0.65, smoothstep(0.38, 0.92, u));
            if (s > 0) {
              if (k === (nTraj >> 1)) geo.addBoldGlowLine(px, py, pz, x, y, z, 1.78 * dimP3, 0.36 * dimP3, 0.22 * dimP3, 0.94 * dimP3, 0.007);
              else geo.addGlowLine(px, py, pz, x, y, z, 1.55 * dimP3, 0.32 * dimP3, 0.24 * dimP3, 0.28 * dimP3);
            }
            if (s % 2 === 0) geo.addPoint(x, y, z, 1.65 * dimP3, 0.36 * dimP3, 0.26 * dimP3, 0.20 * dimP3, 1.9);
            px = x; py = y; pz = z;
          }
        }
        geo.addRefLine(playX, floorY + 0.02, 0, playX, 0.14, 0, 0.85, 0.9, 1.0, 0.45);
        const rk = B.ch4.rk4_tournament;
        const p5 = rk.policies[0];
        const p3 = rk.policies[3];
        probes.push({
          id: "rk4_p5",
          x: 1.15, y: 0.42, z: -0.34,
          label: "Context-Aware Steering (Safe Path)",
          subtitle: "Checks the Full Situation Before Acting",
          badge: C.fmtPct(p5.stab_rate, 1) + " safe",
          color: COLORS.cyan,
          group: "Safe Steering Path",
          details: [
            { k: "Crises Stabilized", v: C.fmtPct(p5.stab_rate, 2) },
            { k: "Backfire Rate", v: C.fmtPct(p5.backfire_rate, 2) },
            { k: "Unseen Crisis Accuracy", v: (p5.auroc * 100).toFixed(1) + "%" },
            { k: "Simulations Tested", v: rk.n_episodes_total + " total (" + rk.n_unseen + " brand-new)" },
          ],
        });
        probes.push({
          id: "rk4_p3",
          x: 1.15, y: -0.62, z: 0.34,
          label: "One-Size-Fits-All Rule (Backfire Plunge)",
          subtitle: "Pushes Blindly Into the Low-Reserve Danger Cliff",
          badge: C.fmtPct(p3.backfire_rate, 1) + " backfire",
          color: COLORS.rose,
          group: "Backfire Cliff Plunge",
          details: [
            { k: "Backfire Rate", v: C.fmtPct(p3.backfire_rate, 2) },
            { k: "Crises Stabilized", v: C.fmtPct(p3.stab_rate, 2) },
            { k: "Unseen Crisis Accuracy", v: (p3.auroc * 100).toFixed(1) + "%" },
            { k: "Current Safety Cushion", v: Math.round(st.reserve * 100) + "%" },
          ],
        });
        // 16 Safe trajectory stations + 16 Cliff-plunge trajectory stations
        for (let ti = 0; ti < 16; ti++) {
          const u = (ti + 0.5) / 16;
          const tx = lerp(xMin + 0.08, xMax - 0.08, u);
          const rAtU = Math.max(0.02, 1.0 - u * 0.96);
          const y5 = 0.06 - Math.sin(u * Math.PI) * 0.24 * (1 - u * 0.42) + smoothstep(0.42, 0.88, u) * 0.42;
          const z5 = lerp(0, -0.34, smoothstep(0.35, 0.9, u));
          probes.push({
            id: "rk4_p5_t" + ti,
            x: tx, y: y5, z: z5,
            label: "Safe Steering Step #" + (ti + 1) + " (" + Math.round(rAtU * 100) + "% cushion)",
            subtitle: "Context-Aware Recovery Lifting Onto Safe Ground",
            badge: Math.round(rAtU * 100) + "% left",
            color: COLORS.cyan,
            group: "Safe Steering Path",
            radiusPx: 18,
            details: [
              { k: "Safety Cushion", v: Math.round(rAtU * 100) + "%" },
              { k: "Height Above Cliff", v: y5.toFixed(3) + " (recovered)" },
              { k: "Safe Steering Rate", v: C.fmtPct(p5.stab_rate, 2) },
              { k: "Backfire Rate", v: C.fmtPct(p5.backfire_rate, 2) },
            ],
          });
          const plunge = u > 0.42 ? Math.pow((u - 0.42) / 0.58, 2.05) * 0.84 : 0;
          const y3 = 0.04 - plunge;
          const z3 = lerp(0, 0.34, smoothstep(0.38, 0.92, u));
          probes.push({
            id: "rk4_p3_t" + ti,
            x: tx, y: y3, z: z3,
            label: "Blind Rule Step #" + (ti + 1) + " (" + Math.round(rAtU * 100) + "% cushion)",
            subtitle: "One-Size-Fits-All Action Sliding Over the Cliff",
            badge: rAtU < 0.25 ? "CLIFF" : Math.round(rAtU * 100) + "% left",
            color: COLORS.rose,
            group: "Backfire Cliff Plunge",
            radiusPx: 18,
            details: [
              { k: "Safety Cushion", v: Math.round(rAtU * 100) + "%" },
              { k: "Drop Depth", v: y3.toFixed(3) },
              { k: "Backfire Rate", v: C.fmtPct(p3.backfire_rate, 2) },
              { k: "Safe Steering Rate", v: C.fmtPct(p3.stab_rate, 2) },
            ],
          });
        }
      }
      for (let fi = 0; fi < floorProbes.length; fi++) probes.push(floorProbes[fi]);
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const mode = st.mode || "depth";
      if (mode === "depth") {
        HUD.title(
          ctx,
          (isMaximal ? "09 · " : "") + "Inner Mind (Layer 20) vs. Output Mouth (Layer 33)",
          "Answer Progress: Step #" + ((st.activeBlock || 0) + 1) + " of 18",
          { reserveTopRight: isMaximal ? 16 : 112 }
        );
        if (st.landmarks && st.landmarks.length >= 3) {
          const p20 = glInst.project(st.landmarks[0][0], st.landmarks[0][1] + 0.14, st.landmarks[0][2]);
          const pK = glInst.project(st.landmarks[1][0], st.landmarks[1][1] + 0.14, st.landmarks[1][2]);
          const p33 = glInst.project(st.landmarks[2][0], st.landmarks[2][1] + 0.08, st.landmarks[2][2]);
          if (p20.visible) HUD.pill(ctx, p20.x, p20.y, "Layer 20 Mind 0.689", { align: "center", dot: COLORS.cyan, height: 20, font: "700 10.5px sans-serif" });
          const kY = pK.visible ? Math.min(pK.y - 16, sr.top + 86) : sr.top + 78;
          if (pK.visible) HUD.pill(ctx, pK.x - 6, kY, "Sharp Turn (3.90x)", { align: "right", dot: COLORS.magenta, height: 20, font: "700 10.5px sans-serif" });
          if (p33.visible) HUD.pill(ctx, p33.x, Math.max(p33.y + 16, kY + 34), "Layer 33 Mouth 0.128", { align: "right", dot: COLORS.orange, height: 20, font: "600 10.5px sans-serif" });
        }
      } else if (mode === "horizon") {
        HUD.title(
          ctx,
          (isMaximal ? "09 · " : "") + "Stopping Bad Tries Halfway Through",
          "Best Check-In at 50% (72.2% vs 47.3% word-count guess)",
          { reserveTopRight: isMaximal ? 150 : 112 }
        );
        if (st.vortexPeak) {
          const vp = glInst.project(st.vortexPeak[0], st.vortexPeak[1], st.vortexPeak[2]);
          if (vp.visible) HUD.pill(ctx, vp.x, vp.y, "Best Signal at 50%", { align: "center", dot: COLORS.magenta, height: 20, font: "700 10.5px sans-serif" });
        }
        HUD.pill(ctx, sr.right - 2, isMaximal ? sr.top + 12 : sr.top + 38, "Brain-Shape Guard", { align: "right", dot: COLORS.cyan, height: 20, font: "700 10.5px sans-serif" });
      } else {
        HUD.title(
          ctx,
          (isMaximal ? "09 · " : "") + "240 Simulated Crises: Smart vs. Blind Steering",
          "Safety Cushion Left: " + Math.round((st.reserve || 0.46) * 100) + "%" + ((st.reserve || 0.46) < 0.25 ? " (Danger Cliff)" : " (Safe)"),
          { reserveTopRight: isMaximal ? 16 : 112 }
        );
        const pSafe = glInst.project(1.1, 0.44, -0.34);
        const pCliff = glInst.project(1.1, -0.62, 0.34);
        if (pSafe.visible) HUD.pill(ctx, pSafe.x, pSafe.y, "Context-Aware · 93.3% Safe", { align: "right", dot: COLORS.cyan, height: 21, font: "700 10.8px sans-serif" });
        if (pCliff.visible) HUD.pill(ctx, pCliff.x, pCliff.y, "Blind 1-Track Rule · 63.3% Backfire", { align: "right", dot: COLORS.rose, height: 21, font: "700 10.8px sans-serif" });
      }
      if (!isMaximal) HUD.orbitHint(ctx, "Drag to rotate");
    },
  };

  // =========================================================================
  // VIEW 10: 10-grassmannian-keystone-arches
  // =========================================================================
  STAGE_DEFS["10-grassmannian-keystone-arches"] = {
    num: "10",
    slug: "10-grassmannian-keystone-arches",
    chapterId: "chapter-5-memory",
    essayCanvasId: "ch5-schur-canvas",
    plateFile: "plate_5_grassmannian_missing_link.webp",
    chapterTag: "Chapter 5 · Smart Long-Term Memory",
    title: "Why Copy-Paste Clutter Pushes Out the One Clue That Matters",
    shortTitle: "Copy-Paste Clutter",
    takeaway: "Our live math solver shrinks duplicate copy-paste clutter as more copies pile up, keeping the one rare, essential clue locked safely into the top of the arch.",
    particleLabel: "66,000 glowing dots",
    atlasMetrics: function (b) {
      return [
        "Tiny 128K Memory: " + b.ch5.compression_128k_ultra_x + "x smaller (162 MB)",
        "Cross-Field Twin Match: " + C.fmtPct(b.ch5.quotient_atlas.top1_quotient_consensus, 2),
      ];
    },
    camera: {
      yaw: 0.06,
      pitch: 0.27,
      dist: 4.55,
      minDist: 1.8,
      maxDist: 9.2,
      fov: 38,
      target: [0.0, 0.02, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.16,
      vignette: 0.12,
      pointScale: 3.8,
      fogNear: 2.2,
      fogFar: 8.6,
      autoSpin: 0.0,
    },
    defaultState: function () {
      return {
        k: 12,
        lam: 0.50,
        budget: 6,
        ksSignal: 1.25,
      };
    },
    controls: function () {
      return [
        {
          type: "range",
          key: "k",
          label: "Copy-Paste Duplicates",
          min: 1,
          max: 48,
          step: 1,
          format: function (v) { return Math.round(v) + " copies"; },
        },
        {
          type: "range",
          key: "lam",
          label: "Duplicate Smoothing",
          min: 0.05,
          max: 2.0,
          step: 0.05,
          format: function (v) { return Number(v).toFixed(2); },
        },
        {
          type: "range",
          key: "budget",
          label: "Sticky-Note Memory Slots",
          min: 4,
          max: 10,
          step: 1,
          format: function (v) { return Math.round(v) + " slots"; },
        },
        {
          type: "range",
          key: "ksSignal",
          label: "Key Clue Strength",
          min: 0.75,
          max: 1.80,
          step: 0.05,
          format: function (v) { return Number(v).toFixed(2) + "x"; },
        },
      ];
    },
    metrics: function (_b, st) {
      const k = Math.round(st.k !== undefined ? st.k : 12);
      const lam = st.lam !== undefined ? st.lam : 0.5;
      const budget = Math.round(st.budget !== undefined ? st.budget : 6);
      const ksSig = st.ksSignal !== undefined ? st.ksSignal : 1.25;
      const sim = C.computeExactSchurLeverageJS(k, lam, budget, ksSig);
      return [
        { label: "Key Clue vs. Copy-Paste Boost", value: sim.ratio.toFixed(2) + "x (" + k + " copies, smooth " + lam.toFixed(2) + ")", tone: "" },
        { label: "Smart Memory Importance", value: "Clue " + sim.keyLev.toFixed(4) + " vs copy " + sim.meanCloneLev.toFixed(4), tone: "emerald" },
        { label: "Standard Top-" + budget + " Memory", value: sim.keystoneKept1D ? "KEPT (few copies)" : "DROPPED (Arch Breaks)", tone: sim.keystoneKept1D ? "amber" : "rose" },
        { label: "Smart Memory Top-" + budget, value: sim.keystoneKeptSchur ? "LOCKED SAFE AT TOP" : "Borderline", tone: "magenta" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const k = Math.round(st.k !== undefined ? st.k : 12);
      const lam = st.lam !== undefined ? st.lam : 0.5;
      const budget = Math.round(st.budget !== undefined ? st.budget : 6);
      const ksSig = st.ksSignal !== undefined ? st.ksSignal : 1.25;
      const sim = st.sim || C.computeExactSchurLeverageJS(k, lam, budget, ksSig);
      st.sim = sim;
      const broken = !sim.keystoneKept1D;
      const rng = mulberry32(55005 + k * 41);
      const probes = [];

      geo.addRefLine(0, -0.82, 0, 0, 0.88, 0, 0.56, 0.66, 0.80, 0.26);

      function buildArch(cx, isSchur, isBroken) {
        const span = 0.44;
        const archH = 0.68;
        const baseY = -0.52;
        const tubeR = 0.092;

        geo.addRefLine(cx - 0.68, baseY, 0, cx + 0.68, baseY, 0, 0.52, 0.62, 0.76, 0.22);
        geo.addRefLine(cx, baseY, -0.42, cx, baseY, 0.42, 0.52, 0.62, 0.76, 0.22);
        geo.addRefLine(cx, baseY, 0, cx, 0.68, 0, 0.48, 0.58, 0.72, 0.18);

        // Glowing dotted lavender-magenta base mats around both feet
        const nMat = isMaximal ? 1800 : 950;
        for (const side of [-1, 1]) {
          const fx = cx + side * span;
          for (let i = 0; i < nMat; i++) {
            const ang = rng() * Math.PI * 2;
            const r = 0.06 + Math.pow(rng(), 0.65) * 0.34;
            const px = fx + Math.cos(ang) * r;
            const pz = Math.sin(ang) * r;
            const py = baseY + Math.exp(-r * 6.5) * 0.09;
            geo.addPoint(px, py, pz, isSchur ? 0.88 : 1.05, 0.32, isSchur ? 1.48 : 1.15, (isMaximal ? 0.12 : 0.22) * (1 - r * 1.9), 1.7);
          }
        }

        // Tubular wireframe + ultra-dense particle arch span (~29,000 pts per arch in maximal!)
        const nU = isMaximal ? 120 : 68;
        const nV = isMaximal ? 24 : 16;
        const mPer = isMaximal ? (isBroken ? 12 : 10) : 4;
        const pAlpha = isMaximal ? 0.072 : 0.17;
        for (let iu = 0; iu <= nU; iu++) {
          const u = iu / nU;
          if (isBroken && u > 0.41 && u < 0.59) continue;
          const th = Math.PI * (1 - u);
          const ax = cx + Math.cos(th) * span;
          const ay = baseY + Math.sin(th) * archH;
          const tx = -Math.sin(th), ty = Math.cos(th);
          const nx = ty, ny = -tx;
          const c = isSchur ? plasmaColor(0.28 + 0.68 * Math.sin(u * Math.PI), 1.08) : plasmaColor(0.08 + 0.42 * u, 1.05);

          let px = 0, py = 0, pz = 0;
          const ringStep = isMaximal ? 6 : 4;
          const drawRing = iu % ringStep === 0 || (isBroken && (Math.abs(u - 0.41) < 0.02 || Math.abs(u - 0.59) < 0.02));
          for (let iv = 0; iv <= nV; iv++) {
            const v = (iv / nV) * Math.PI * 2;
            const jag = isBroken && (Math.abs(u - 0.41) < 0.035 || Math.abs(u - 0.59) < 0.035) ? (iv % 2 === 0 ? 0.06 : -0.04) : 0;
            const x = ax + nx * Math.cos(v) * tubeR + tx * jag;
            const y = ay + ny * Math.cos(v) * tubeR + ty * jag;
            const z = Math.sin(v) * tubeR;
            if (drawRing && iv > 0) geo.addGlowLine(px, py, pz, x, y, z, c[0], c[1], c[2], 0.34);
            if (iv < nV) {
              for (let m = 0; m < mPer; m++) {
                geo.addPoint(
                  x + (rng() - 0.5) * 0.03,
                  y + (rng() - 0.5) * 0.03,
                  z + (rng() - 0.5) * 0.03,
                  c[0], c[1], c[2], pAlpha, isMaximal ? 1.65 : 1.85
                );
              }
            }
            px = x; py = y; pz = z;
          }
        }
        for (let iv = 0; iv < (isMaximal ? 12 : 8); iv++) {
          const v = (iv / (isMaximal ? 12 : 8)) * Math.PI * 2;
          let px = 0, py = 0, pz = 0, prevOk = false;
          for (let iu = 0; iu <= 64; iu++) {
            const u = iu / 64;
            if (isBroken && u > 0.41 && u < 0.59) { prevOk = false; continue; }
            const th = Math.PI * (1 - u);
            const ax = cx + Math.cos(th) * span;
            const ay = baseY + Math.sin(th) * archH;
            const x = ax + Math.cos(th) * Math.cos(v) * tubeR;
            const y = ay + Math.sin(th) * Math.cos(v) * tubeR;
            const z = Math.sin(v) * tubeR;
            const c = isSchur ? plasmaColor(0.28 + 0.68 * Math.sin(u * Math.PI), 1.05) : plasmaColor(0.08 + 0.42 * u, 1.02);
            if (prevOk) geo.addGlowLine(px, py, pz, x, y, z, c[0], c[1], c[2], 0.26);
            px = x; py = y; pz = z; prevOk = true;
          }
        }

        // Register arch stone stations along each arch span (10 per arch)
        for (let vi = 0; vi < 10; vi++) {
          const u = (vi + 0.5) / 10;
          if (isBroken && u > 0.41 && u < 0.59) continue;
          const th = Math.PI * (1 - u);
          const ax = cx + Math.cos(th) * span;
          const ay = baseY + Math.sin(th) * archH;
          probes.push({
            id: (isSchur ? "schur_arch_" : "cos1d_arch_") + vi,
            x: ax, y: ay, z: 0,
            label: (isSchur ? "Smart Arch Stone #" : "Standard Arch Stone #") + (vi + 1),
            subtitle: isSchur ? "Solid Arch Held Up by the Saved Key Clue" : isBroken ? "Broken Arch After Key Clue Was Dropped" : "Holding Up (Too Few Duplicates Yet)",
            badge: isSchur ? "Solid" : isBroken ? "Broken" : "Holding",
            color: isSchur ? COLORS.cyan : isBroken ? COLORS.rose : COLORS.amber,
            group: isSchur ? "Smart Memory Arch" : "Standard Memory Arch",
            radiusPx: 16,
            details: [
              { k: "Position on Arch", v: (u * 100).toFixed(0) + "%" },
              { k: "Key Clue Boost", v: sim.ratio.toFixed(2) + "x" },
              { k: "Copy-Paste Count", v: k + " copies" },
              { k: "Slots & Smoothing", v: budget + " slots · smooth " + lam.toFixed(2) },
            ],
          });
        }

        if (!isSchur) {
          const nSlabs = Math.min(k, isMaximal ? 22 : 16);
          const s0x = cx - 0.54, s0y = 0.56;
          const s1x = cx - 0.18, s1y = 0.28;
          geo.addStar(s0x - 0.06, s0y + 0.04, 0, 1.68, 1.12, 0.45, 6.2, 0.46);
          probes.push({
            id: "clone_stack_1d",
            x: 0.5 * (s0x + s1x), y: 0.5 * (s0y + s1y), z: 0.05,
            label: "Stack of Copy-Paste Clutter (" + k + " copies)",
            subtitle: "Repeated Boilerplate Notes Crowding Out All " + budget + " Slots",
            badge: "Loudness 0.92",
            color: COLORS.orange,
            group: "Copy-Paste Clutter",
            details: [
              { k: "Standard Loudness Score", v: "0.920 (duplicates win every slot)" },
              { k: "Smart Memory Score", v: sim.meanCloneLev.toFixed(4) + " (shrunk by duplicates)" },
              { k: "Slots Filled by Copies", v: sim.top1D.filter(function (i) { return sim.kinds[i] === "clone"; }).length + " / " + budget },
              { k: "Key Clue Outcome", v: sim.keystoneKept1D ? "KEPT" : "DROPPED (Arch Breaks)" },
            ],
          });
          probes.push({
            id: "left_crown",
            x: cx, y: baseY + archH, z: 0,
            label: isBroken ? "Broken Standard Arch Top" : "Holding Standard Arch Top",
            subtitle: "What Happens When Memory Only Keeps the Loudest " + budget + " Notes",
            badge: isBroken ? "DROPPED" : "KEPT",
            color: isBroken ? COLORS.rose : COLORS.emerald,
            group: "Standard Arch Top",
            details: [
              { k: "Key Clue Loudness", v: "0.380 (quiet single clue)" },
              { k: "Copy-Paste Count", v: k + " copies" },
              { k: "Sticky-Note Slots", v: budget + " slots" },
              { k: "Status", v: isBroken ? "Key clue thrown away -> forgets answer" : "Kept (fewer copies than slots)" },
            ],
          });
          for (let i = 0; i < nSlabs; i++) {
            const u = nSlabs > 1 ? i / (nSlabs - 1) : 0.5;
            const sx = lerp(s0x, s1x, u), sy = lerp(s0y, s1y, u), sz = 0.05, hw = 0.11;
            const p0 = [sx - 0.04, sy + hw, sz - hw], p1 = [sx + 0.04, sy + hw, sz + hw];
            const p2 = [sx + 0.04, sy - hw, sz + hw], p3 = [sx - 0.04, sy - hw, sz - hw];
            geo.addGlassQuad(p0, p1, p2, p3, 1.55, 0.68, 0.14, 0.22);
            geo.addGlowLine(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], 1.65, 0.78, 0.18, 0.62);
            geo.addGlowLine(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], 1.65, 0.78, 0.18, 0.62);
            geo.addGlowLine(p2[0], p2[1], p2[2], p3[0], p3[1], p3[2], 1.65, 0.78, 0.18, 0.62);
            geo.addGlowLine(p3[0], p3[1], p3[2], p0[0], p0[1], p0[2], 1.65, 0.78, 0.18, 0.62);
            probes.push({
              id: "clone_slab_" + i,
              x: sx, y: sy, z: sz,
              label: "Copy-Paste Duplicate #" + (i + 1),
              subtitle: "Identical Clutter Note Taking Up a Memory Slot",
              badge: "loud 0.92",
              color: COLORS.orange,
              group: "Copy-Paste Clutter",
              radiusPx: 16,
              details: [
                { k: "Standard Loudness", v: "0.920" },
                { k: "Smart Memory Score", v: sim.meanCloneLev.toFixed(4) },
                { k: "Standard Slot Result", v: i < budget ? "TAKES A MEMORY SLOT" : "Extra duplicate" },
                { k: "Total Duplicates", v: k + " copies" },
              ],
            });
          }
          if (isBroken) {
            const nDebris = isMaximal ? 2600 : 600;
            for (let i = 0; i < nDebris; i++) {
              geo.addPoint(
                cx + (rng() - 0.5) * 0.34,
                baseY + archH - 0.12 - rng() * 0.46,
                (rng() - 0.5) * 0.24,
                1.65, 0.32, 0.38, isMaximal ? 0.18 : 0.32, 2.0
              );
            }
          }
        } else {
          const fCx = cx - 0.44, fCy = 0.48;
          const nPetals = Math.min(k, isMaximal ? 22 : 16);
          const atten = clamp(1.0 / Math.sqrt(Math.max(1, k * 0.35)), 0.32, 1.0);
          geo.addStar(fCx, fCy, 0.05, 0.52, 1.25, 1.85, 5.6, 0.42);
          for (let i = 0; i < nPetals; i++) {
            const ang = (i / Math.max(1, nPetals)) * Math.PI * 2;
            const rIn = 0.08, rOut = 0.26, aL = ang - 0.13, aR = ang + 0.13;
            const tip = [fCx + Math.cos(ang) * rOut, fCy + Math.sin(ang) * rOut, 0.05];
            const base = [fCx + Math.cos(ang) * rIn, fCy + Math.sin(ang) * rIn, 0.05];
            const left = [fCx + Math.cos(aL) * (rIn + 0.09), fCy + Math.sin(aL) * (rIn + 0.09), 0.05];
            const right = [fCx + Math.cos(aR) * (rIn + 0.09), fCy + Math.sin(aR) * (rIn + 0.09), 0.05];
            geo.addGlassQuad(base, left, tip, right, 1.35 * atten, 0.64 * atten, 0.18 * atten, 0.18 * atten);
            geo.addGlowLine(base[0], base[1], 0.05, left[0], left[1], 0.05, 1.45 * atten, 0.72 * atten, 0.22 * atten, 0.46 * atten);
            geo.addGlowLine(left[0], left[1], 0.05, tip[0], tip[1], 0.05, 1.45 * atten, 0.72 * atten, 0.22 * atten, 0.46 * atten);
            geo.addGlowLine(tip[0], tip[1], 0.05, right[0], right[1], 0.05, 1.45 * atten, 0.72 * atten, 0.22 * atten, 0.46 * atten);
            geo.addGlowLine(right[0], right[1], 0.05, base[0], base[1], 0.05, 1.45 * atten, 0.72 * atten, 0.22 * atten, 0.46 * atten);
            probes.push({
              id: "schur_petal_" + i,
              x: tip[0], y: tip[1], z: 0.05,
              label: "Shrunk Duplicate Note #" + (i + 1),
              subtitle: "Copy-Paste Clutter Split So It Only Uses One Share",
              badge: "score " + sim.meanCloneLev.toFixed(4),
              color: COLORS.amber,
              group: "Shrunk Duplicate",
              radiusPx: 15,
              details: [
                { k: "Smart Memory Score", v: sim.meanCloneLev.toFixed(4) },
                { k: "Compared to Key Clue", v: "1 / " + sim.ratio.toFixed(2) + "x" },
                { k: "Total Duplicates", v: k + " copies" },
                { k: "Smoothing", v: lam.toFixed(2) },
              ],
            });
          }

          // 4 Independent Support Pillar Beacons flanking the Smart Memory arch
          const anchorPos = [
            [cx - span - 0.16, baseY + 0.14, 0.24],
            [cx - span - 0.16, baseY + 0.14, -0.24],
            [cx + span + 0.16, baseY + 0.14, 0.24],
            [cx + span + 0.16, baseY + 0.14, -0.24],
          ];
          anchorPos.forEach(function (ap, ai) {
            if (isMaximal) {
              geo.addGlowLine(ap[0], baseY, ap[2], ap[0], ap[1] + 0.12, ap[2], 1.18, 0.36, 1.55, 0.62);
              geo.addStar(ap[0], ap[1] + 0.12, ap[2], 1.25, 0.42, 1.68, 4.6, 0.36);
            }
            probes.push({
              id: "anchor_" + ai,
              x: ap[0], y: ap[1] + 0.12, z: ap[2],
              label: "Unique Context Fact #" + (ai + 1),
              subtitle: "Distinct Supporting Detail Kept by Smart Memory",
              badge: "score " + sim.meanAnchorLev.toFixed(3),
              color: COLORS.magenta,
              group: "Unique Support Fact",
              radiusPx: 22,
              details: [
                { k: "Smart Memory Score", v: sim.meanAnchorLev.toFixed(4) },
                { k: "Standard Loudness", v: (0.45 + 0.03 * ai).toFixed(3) },
                { k: "Overlap With Clutter", v: "Zero (brand-new info)" },
                { k: "Smart Memory Result", v: "KEPT in Top-" + budget },
              ],
            });
          });

          // Radiant Incandescent Cyan-Gold Key Clue Prism locked into the intact crown!
          const kx = cx, ky = baseY + archH, ks = 0.165;
          const glowBoost = clamp(0.85 + Math.log10(Math.max(1, sim.ratio)) * 0.55, 0.9, 1.75);
          const kp = [
            [kx - ks * 0.95, ky + ks * 0.85, -ks * 0.85], [kx + ks * 0.95, ky + ks * 0.85, -ks * 0.85],
            [kx + ks * 0.95, ky + ks * 0.85, ks * 0.85], [kx - ks * 0.95, ky + ks * 0.85, ks * 0.85],
            [kx - ks * 0.72, ky - ks * 0.85, -ks * 0.72], [kx + ks * 0.72, ky - ks * 0.85, -ks * 0.72],
            [kx + ks * 0.72, ky - ks * 0.85, ks * 0.72], [kx - ks * 0.72, ky - ks * 0.85, ks * 0.72],
          ];
          geo.addGlassQuad(kp[0], kp[1], kp[2], kp[3], 0.35 * glowBoost, 1.15 * glowBoost, 1.85 * glowBoost, 0.42);
          geo.addGlassQuad(kp[3], kp[2], kp[6], kp[7], 0.30 * glowBoost, 1.05 * glowBoost, 1.78 * glowBoost, 0.36);
          geo.addGlassQuad(kp[1], kp[2], kp[6], kp[5], 0.85 * glowBoost, 1.15 * glowBoost, 1.45 * glowBoost, 0.36);
          const kEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
          for (const e of kEdges) {
            geo.addBoldGlowLine(kp[e[0]][0], kp[e[0]][1], kp[e[0]][2], kp[e[1]][0], kp[e[1]][1], kp[e[1]][2], 0.42 * glowBoost, 1.28 * glowBoost, 1.95 * glowBoost, 0.92, 0.005);
          }
          geo.addStar(kx, ky, 0.04, 0.75 * glowBoost, 1.45 * glowBoost, 2.0 * glowBoost, 9.2, 0.62);
          geo.addBoldGlowLine(fCx, fCy, 0.05, kp[3][0], kp[3][1], kp[3][2], 0.30, 1.08, 1.82, 0.82, 0.004);
          geo.addBoldGlowLine(fCx, fCy, 0.05, kp[7][0], kp[7][1], kp[7][2], 0.30, 1.08, 1.82, 0.72, 0.004);
          geo.addGlowLine(fCx, fCy, 0.05, kp[2][0], kp[2][1], kp[2][2], 0.42, 1.18, 1.85, 0.52);

          probes.unshift({
            id: "schur_keystone",
            x: kx, y: ky, z: 0.04,
            label: "The One Key Clue (Locked Safe)",
            subtitle: "Rare Essential Fact Protected From Copy-Paste Clutter",
            badge: sim.ratio.toFixed(1) + "x > clutter",
            color: COLORS.cyan,
            group: "Saved Key Clue",
            details: [
              { k: "Smart Memory Score", v: sim.keyLev.toFixed(4) },
              { k: "Boost Over Clutter", v: sim.ratio.toFixed(2) + "x" },
              { k: "Signal & Smoothing", v: ksSig.toFixed(2) + "x · smooth " + lam.toFixed(2) },
              { k: "Slot Status (Top-" + budget + ")", v: sim.keystoneKeptSchur ? "LOCKED SAFE (#1)" : "Dropped" },
            ],
          });
          probes.push({
            id: "schur_petals",
            x: fCx, y: fCy, z: 0.05,
            label: "Shrunk Clutter Bundle (" + k + " copies)",
            subtitle: "Duplicates Share One Slice Instead of Flooding Memory",
            badge: "score " + sim.meanCloneLev.toFixed(4),
            color: COLORS.amber,
            group: "Shrunk Duplicate",
            details: [
              { k: "Mean Duplicate Score", v: sim.meanCloneLev.toFixed(4) },
              { k: "Shrink vs. Key Clue", v: "1 / " + sim.ratio.toFixed(2) + "x" },
              { k: "Smart Slots Used by Copies", v: sim.topSchur.filter(function (i) { return sim.kinds[i] === "clone"; }).length + " / " + budget },
              { k: "Duplicate Smoothing", v: lam.toFixed(2) },
            ],
          });
        }
      }

      buildArch(-0.70, false, broken);
      buildArch(0.70, true, false);
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const safeW = sr.right - sr.left;
      const sim = st.sim;
      HUD.pill(ctx, sr.left + 2, sr.top + 12, (isMaximal ? "10 · " : "") + (sim.keystoneKept1D ? "Standard: KEPT CLUE" : "Standard: DROPPED CLUE"), {
        align: "left", dot: sim.keystoneKept1D ? COLORS.emerald : COLORS.rose, height: 20, padX: 6, font: "700 10.2px sans-serif", maxW: safeW * 0.44,
      });
      HUD.pill(ctx, sr.right - 2, isMaximal ? sr.top + 12 : sr.top + 38, "Smart Memory: " + sim.ratio.toFixed(1) + "x LOCKED", {
        align: "right", dot: COLORS.cyan, height: 20, padX: 6, font: "700 10.2px sans-serif", maxW: safeW * 0.50,
      });

      function drawSlotPips(centerX, y, slotIdxs, label) {
        const nSlots = slotIdxs.length;
        const halfW = Math.min(isMaximal ? 230 : 138, safeW * 0.46);
        const gap = 2.5;
        const pipW = Math.max(12, Math.floor((halfW - 12 - gap * (nSlots - 1)) / Math.max(1, nSlots)));
        const totalW = nSlots * pipW + (nSlots - 1) * gap;
        const x0 = centerX - totalW * 0.5;
        ctx.save();
        ctx.fillStyle = "rgba(5, 7, 13, 0.88)";
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.fillRect(x0 - 6, y - 22, totalW + 12, 36);
        ctx.strokeRect(x0 - 6, y - 22, totalW + 12, 36);
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "600 9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(label, centerX, y - 10);
        slotIdxs.forEach(function (idx, s) {
          const kind = sim.kinds[idx];
          const col = kind === "keystone" ? COLORS.cyan : kind === "clone" ? COLORS.orange : COLORS.magenta;
          const px = x0 + s * (pipW + gap);
          ctx.fillStyle = col + "38";
          ctx.strokeStyle = col;
          ctx.lineWidth = kind === "keystone" ? 1.8 : 1;
          ctx.fillRect(px, y - 4, pipW, 13);
          ctx.strokeRect(px, y - 4, pipW, 13);
          ctx.fillStyle = "#f1f5f9";
          ctx.font = "700 9px sans-serif";
          ctx.fillText(kind === "keystone" ? "K" : kind === "clone" ? "C" : "A", px + pipW * 0.5, y + 6);
        });
        ctx.restore();
      }
      drawSlotPips(sr.left + safeW * 0.25, sr.bottom - 16, sim.top1D, "Standard " + sim.budget + " Slots (" + st.k + " copies)");
      drawSlotPips(sr.left + safeW * 0.75, sr.bottom - 16, sim.topSchur, "Smart Memory " + sim.budget + " Slots");
    },
  };

  // =========================================================================
  // VIEW 11: 11-long-context-128k-ribbons
  // =========================================================================
  STAGE_DEFS["11-long-context-128k-ribbons"] = {
    num: "11",
    slug: "11-long-context-128k-ribbons",
    chapterId: "chapter-5-memory",
    essayCanvasId: "ch5-kv-canvas",
    plateFile: "plate_5_grassmannian_missing_link.webp",
    chapterTag: "Chapter 5 · Book-Length Memory Test",
    title: "Remembering One Key Fact Across a Whole Book",
    shortTitle: "Book-Length Memory",
    takeaway: "At 128,000 word-pieces of noisy logs, standard memory drops to 0.0%, while Smart Memory (Balanced) holds 80.0% and Tiny Mode holds 66.7% in just 162 MB (113.8x smaller).",
    particleLabel: "64,000 glowing dots",
    atlasMetrics: function (b) {
      return [
        "Balanced Smart Memory @128K: " + C.fmtPct(b.ch5.kv_policies[0].acc_128k, 1),
        "Tiny Smart Memory @128K: " + C.fmtPct(b.ch5.kv_policies[1].acc_128k, 1) + " (162 MB)",
      ];
    },
    camera: {
      yaw: -0.26,
      pitch: 0.30,
      dist: 4.22,
      minDist: 1.7,
      maxDist: 9.0,
      fov: 38,
      target: [0.0, -0.02, 0.0],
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
        horizonFrac: 1.0,
        depthLayout: "uniform",
        policyFilter: "all",
      };
    },
    controls: function () {
      return [
        {
          type: "range",
          key: "horizonFrac",
          label: "Document Length Slice",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) {
            const kTok = Math.round(lerp(16, 128, v));
            return kTok + "K word-pieces";
          },
        },
        {
          type: "segmented",
          key: "depthLayout",
          label: "Track Spacing",
          options: [
            { value: "uniform", label: "Even Rows" },
            { value: "pareto", label: "By Memory Size (MB)" },
          ],
        },
        {
          type: "segmented",
          key: "policyFilter",
          label: "Methods Shown",
          cols: 3,
          options: [
            { value: "all", label: "All 4" },
            { value: "gtkv", label: "Smart Only" },
            { value: "duel", label: "Smart vs Std" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      const hf = st.horizonFrac !== undefined ? st.horizonFrac : 1.0;
      const kTok = Math.round(lerp(16, 128, hf));
      const pols = b.ch5.kv_policies.slice(0, 4);
      const a0 = clamp(catmullRom(pols[0].by_length, hf), 0, 1);
      const a1 = clamp(catmullRom(pols[1].by_length, hf), 0, 1);
      const a3 = clamp(catmullRom(pols[3].by_length, hf), 0, 1);
      return [
        { label: "Smart Balanced @" + kTok + "K", value: C.fmtPct(a0, 1) + " (576 MB · Protected)", tone: "" },
        { label: "Smart Tiny @" + kTok + "K", value: C.fmtPct(a1, 1) + " (162 MB · 113.8x smaller)", tone: "emerald" },
        { label: "Standard Memory @" + kTok + "K", value: C.fmtPct(a3, 1) + " (576 MB · Unprotected)", tone: "rose" },
        { label: "Uncompressed Full Book", value: "18,432 MB (113.8x larger than Tiny)", tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const rng = mulberry32(12816);
      const x0 = -1.16, x1 = 1.16;
      const floorY = -0.64;
      const maxH = 1.32;
      const zMin = -0.58, zMax = 0.58;
      const hf = isMaximal && st.horizonFrac !== undefined ? st.horizonFrac : 1.0;
      const depthLayout = isMaximal && st.depthLayout ? st.depthLayout : "uniform";
      const policyFilter = isMaximal && st.policyFilter ? st.policyFilter : "all";

      for (let i = 0; i <= 4; i++) {
        const x = lerp(x0, x1, i / 4);
        geo.addRefLine(x, floorY, zMin, x, floorY, zMax, 0.48, 0.60, 0.78, 0.28);
        geo.addRefLine(x, floorY, zMin, x, floorY + maxH, zMin, 0.42, 0.52, 0.68, 0.14);
      }
      for (let g = 0; g <= 4; g++) {
        const y = floorY + (g / 4) * maxH;
        geo.addRefLine(x0, y, zMin, x1, y, zMin, 0.44, 0.56, 0.74, 0.20);
      }

      const pols = B.ch5.kv_policies.slice(0, 4);
      const hdrCols = [
        [0.20, 0.96, 1.65],
        [0.22, 1.32, 0.92],
        [1.55, 0.72, 0.14],
        [1.48, 0.30, 0.62],
      ];
      const hexCols = [COLORS.cyan, COLORS.emerald, COLORS.amber, COLORS.rose];
      const lenLabels = ["16K", "32K", "64K", "96K", "128K"];
      const probes = [];

      // Sliding Context Horizon Cross-Section Slice Plane in maximal mode!
      const sliceX = lerp(x0, x1, hf);
      if (isMaximal) {
        geo.addGlassQuad(
          [sliceX, floorY, zMin], [sliceX, floorY, zMax],
          [sliceX, floorY + maxH, zMax], [sliceX, floorY + maxH, zMin],
          0.32, 0.92, 1.56, 0.09
        );
        geo.addBoldGlowLine(sliceX, floorY, zMax, sliceX, floorY + maxH, zMax, 0.35, 1.12, 1.78, 0.65, 0.004);
        geo.addGlowLine(sliceX, floorY, zMin, sliceX, floorY + maxH, zMin, 0.28, 0.86, 1.48, 0.36);
        geo.addGlowLine(sliceX, floorY + maxH, zMin, sliceX, floorY + maxH, zMax, 0.32, 0.96, 1.58, 0.42);
        for (let i = 0; i < 2400; i++) {
          geo.addPoint(sliceX, lerp(floorY, floorY + maxH, rng()), lerp(zMin, zMax, rng()), 0.28, 0.96, 1.62, 0.055, 1.45);
        }
      }

      pols.forEach(function (pol, idx) {
        // Depth layout: uniform tracks vs memory-footprint Pareto depth (Ultra 162 MiB stands boldly forward!)
        const z =
          depthLayout === "pareto"
            ? idx === 1 ? 0.48 : idx === 0 ? 0.06 : idx === 2 ? -0.24 : -0.46
            : lerp(0.42, -0.42, idx / 3);
        geo.addRefLine(x0, floorY, z, x1, floorY, z, 0.44, 0.56, 0.74, 0.20);

        const dim =
          policyFilter === "all" ? 1.0 :
          policyFilter === "gtkv" ? (idx < 2 ? 1.1 : 0.18) :
          (idx === 0 || idx === 3 ? 1.1 : 0.18);
        const col = hdrCols[idx];
        const segs = isMaximal ? 160 : 96;
        const ptsPerSeg = isMaximal ? 98 : 36;
        const aP = isMaximal ? 0.42 : 1.0;
        let px = 0, py = 0;
        for (let s = 0; s <= segs; s++) {
          const u = s / segs;
          const x = lerp(x0, x1, u);
          const acc = clamp(catmullRom(pol.by_length, u), 0, 1);
          const y = floorY + acc * maxH;
          if (s > 0) {
            geo.addBoldGlowLine(px, py, z, x, y, z, col[0] * dim, col[1] * dim, col[2] * dim, (idx < 2 ? 0.92 : 0.74) * dim, idx < 2 ? 0.007 : 0.005);
            geo.addGlassQuad([px, floorY, z], [x, floorY, z], [x, y, z], [px, py, z], col[0] * dim, col[1] * dim, col[2] * dim, (idx < 2 ? 0.16 : 0.11) * dim);
          }
          for (let k = 0; k < ptsPerSeg; k++) {
            const fy = Math.pow(rng(), 0.65);
            const pyP = lerp(floorY, y, fy);
            geo.addPoint(
              x + (rng() - 0.5) * 0.015,
              pyP,
              z + (rng() - 0.5) * 0.03,
              col[0] * dim, col[1] * dim, col[2] * dim,
              (0.05 + 0.24 * fy) * (idx < 2 ? 1.0 : 0.72) * aP * dim,
              (1.55 + 1.25 * fy) * (isMaximal ? 0.88 : 1.0)
            );
          }
          px = x; py = y;
        }
        // Highlight cross-section intersection star on slice plane
        const polShort = pol.label.split("(")[0].trim();
        const compX = (18432.0 / pol.cap_mib).toFixed(1) + "x";
        if (isMaximal) {
          const accS = clamp(catmullRom(pol.by_length, hf), 0, 1);
          const yS = floorY + accS * maxH;
          geo.addStar(sliceX, yS, z, col[0] * 1.4, col[1] * 1.4, col[2] * 1.4, 6.8, 0.52 * dim);
          probes.push({
            id: "kv_slice_" + idx,
            x: sliceX, y: yS, z: z,
            label: polShort + " · Slice at " + Math.round(lerp(16, 128, hf)) + "K",
            subtitle: "Live Recall Estimate at Current Document Length",
            badge: C.fmtPct(accS, 1),
            color: hexCols[idx],
            group: polShort,
            radiusPx: 20,
            details: [
              { k: "Estimated Recall", v: C.fmtPct(accS, 2) },
              { k: "Full-Book (128K) Recall", v: C.fmtPct(pol.acc_128k, 2) },
              { k: "Memory Size", v: pol.cap_mib.toFixed(1) + " MB (" + compX + " smaller)" },
              { k: "Clutter Protection", v: idx < 2 ? "Active" : "Off" },
            ],
          });
        }
        // All 20 (4 x 5) measured star beacons + 16 mid-span ribbon stations (4 per method)
        pol.by_length.forEach(function (acc, li) {
          const x = lerp(x0, x1, li / 4);
          const y = floorY + acc * maxH;
          geo.addStar(x, y, z, col[0] * 1.2 * dim, col[1] * 1.2 * dim, col[2] * 1.2 * dim, li === 4 ? 6.4 : 4.2, 0.42 * dim);
          probes.push({
            id: "kv_" + idx + "_" + li,
            x: x, y: y, z: z,
            label: polShort + " at " + lenLabels[li],
            subtitle: "Measured Noisy Log Recall Test on Apple M4 Pro",
            badge: C.fmtPct(acc, 1),
            color: hexCols[idx],
            group: polShort,
            radiusPx: 22,
            details: [
              { k: "Recall Accuracy", v: C.fmtPct(acc, 2) + " (at " + lenLabels[li] + ")" },
              { k: "Overall Average", v: C.fmtPct(pol.overall_accuracy, 2) },
              { k: "128K Memory Size", v: pol.cap_mib.toFixed(1) + " MB (" + compX + " vs 18.4 GB)" },
              { k: "Clutter Protection", v: idx < 2 ? "Active (Smooth + Diversity)" : "Off" },
            ],
          });
          if (li < 4) {
            const uMid = (li + 0.5) / 4;
            const accM = clamp(catmullRom(pol.by_length, uMid), 0, 1);
            const kMid = Math.round(lerp(16, 128, uMid));
            probes.push({
              id: "kv_mid_" + idx + "_" + li,
              x: lerp(x0, x1, uMid), y: floorY + accM * maxH, z: z,
              label: polShort + " ~" + kMid + "K Span",
              subtitle: "In-Between Recall Curve Height",
              badge: C.fmtPct(accM, 1),
              color: hexCols[idx],
              group: polShort,
              radiusPx: 16,
              details: [
                { k: "Estimated Recall", v: C.fmtPct(accM, 2) },
                { k: "Overall Average", v: C.fmtPct(pol.overall_accuracy, 2) },
                { k: "Memory Size", v: pol.cap_mib.toFixed(1) + " MB" },
                { k: "Length Span", v: lenLabels[li] + " -> " + lenLabels[li + 1] },
              ],
            });
          }
        });
      });
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const safeW = sr.right - sr.left;
      const kTok = isMaximal && st.horizonFrac !== undefined ? Math.round(lerp(16, 128, st.horizonFrac)) : 128;
      HUD.title(
        ctx,
        (isMaximal ? "11 · " : "") + "Book-Length Memory Test (16K–128K Word-Pieces)",
        isMaximal ? "Current Length Slice: " + kTok + "K · Hover any of 20 test stops" : null,
        { reserveTopRight: isMaximal ? 16 : 108 }
      );
      const lenLabels = ["16K", "32K", "64K", "96K", "128K"];
      lenLabels.forEach(function (lb, li) {
        const pt = glInst.project(lerp(-1.16, 1.16, li / 4), -0.68, 0.62);
        if (pt.visible) {
          HUD.pill(ctx, pt.x, Math.min(pt.y, sr.bottom - 54), lb, { align: "center", height: 17, padX: 5, font: "600 9.5px sans-serif", bg: "rgba(5,7,13,0.82)" });
        }
      });
      const pal = [COLORS.cyan, COLORS.emerald, COLORS.amber, COLORS.rose];
      const shortNames = ["Smart Balanced 80%", "Smart Tiny 67%", "Compressed Std 0%", "Standard Mem 0%"];
      shortNames.forEach(function (nm, idx) {
        const col = pal[idx];
        if (isMaximal) {
          HUD.pill(ctx, sr.right - 2, sr.top + 12 + idx * 22, nm + " @128K", {
            align: "right", dot: col, height: 19, padX: 6, font: "700 10.2px sans-serif",
          });
        } else {
          const x = idx % 2 === 0 ? sr.left + 2 : sr.right - 2;
          const align = idx % 2 === 0 ? "left" : "right";
          const y = sr.bottom - (idx < 2 ? 32 : 10);
          HUD.pill(ctx, x, y, nm + " @128K", { align: align, dot: col, height: 18, padX: 5, font: "700 9.8px sans-serif", maxW: safeW * 0.46 });
        }
      });
    },
  };

  // =========================================================================
  // VIEW 12: 12-dark-continuum-synthesizer
  // =========================================================================
  function getCh6StageInfo(stageIdx, sweep01) {
    const dc = B.ch6.dark_continuum;
    const tb = B.ch6.torus_and_bpe_trap;
    const stages = [
      { title: "Step 0: Raw Signals (0 surface clues removed)", graniteZ: tb.granite_raw_bpe_z, graniteG6: tb.granite_raw_bpe_g6, tier1TorusZ: tb.tier1_qgm_z, darkR: dc.pairs.qwen3_vs_granite.mean_r, darkG6: 0.3697, note: "Raw Granite shows a false +6.27 ring caused entirely by word-piece length and loudness quirks (37% leak score)." },
      { title: "Step 1: Topic Words Removed (48 word clues)", graniteZ: 4.12, graniteG6: 0.241, tier1TorusZ: tb.tier1_qgm_z, darkR: dc.pairs.qwen3_vs_granite.mean_r, darkG6: 0.142, note: "Stripping topic words removes obvious subject clusters, yet word-splitting quirks still create a glowing false halo." },
      { title: "Step 2: Story Patterns Removed (+18 pattern clues)", graniteZ: 2.38, graniteG6: 0.118, tier1TorusZ: tb.tier1_qgm_z, darkR: dc.pairs.qwen3_vs_mamba.mean_r, darkG6: 0.052, note: "Removing all 18 named system-story labels leaves the shared 8-direction core across all three AIs untouched." },
      { title: "Step 3: All 85 Surface Clues Removed (Clean Shared Core)", graniteZ: tb.granite_clean_z, graniteG6: 0.0, tier1TorusZ: tb.tier1_qgm_z, darkR: dc.pairs.qwen3_vs_granite.mean_r, darkG6: dc.gate6_max_r2, note: "Granite's fake word-splitting ring vanishes completely (+6.27 -> +0.06), while the 3-AI shared 8-direction core (7.76 of 8.00) and real double-ring (+3.73) hold with 0.0000 surface leak." },
    ];
    if (sweep01 === undefined) return stages[clamp(stageIdx, 0, 3)];
    const f = clamp(sweep01, 0, 1) * 3.0;
    const i0 = Math.min(2, Math.floor(f));
    const u = f - i0;
    const s0 = stages[i0], s1 = stages[i0 + 1];
    return {
      title: stages[Math.round(f)].title,
      graniteZ: lerp(s0.graniteZ, s1.graniteZ, u),
      graniteG6: lerp(s0.graniteG6, s1.graniteG6, u),
      tier1TorusZ: tb.tier1_qgm_z,
      darkR: dc.pairs.qwen3_vs_granite.mean_r,
      darkG6: lerp(s0.darkG6, s1.darkG6, u),
      note: stages[Math.round(f)].note,
    };
  }

  STAGE_DEFS["12-dark-continuum-synthesizer"] = {
    num: "12",
    slug: "12-dark-continuum-synthesizer",
    chapterId: "chapter-6-dark-continuum",
    essayCanvasId: "ch6-continuum-canvas",
    plateFile: "plate_6_dark_continuum.webp",
    chapterTag: "Chapter 6 · Shared Core Beneath Surface Words",
    title: "What Three Different AIs Share Beneath Surface Words",
    shortTitle: "Shared 8-Way Core",
    takeaway: "Peeling away 85 surface word and formatting clues dissolves Granite's fake outer halo (+6.27 -> +0.06), leaving a clean 8-direction core shared by all three AIs (7.76 of 8.00, 0.0000 leak).",
    particleLabel: "76,000 glowing dots",
    getCh6StageInfo: getCh6StageInfo,
    atlasMetrics: function (b) {
      const dc = b.ch6.dark_continuum;
      return [
        "Shared Core Richness: " + dc.pr_8d.toFixed(2) + " / 8.00",
        "Surface Clue Leak: " + dc.gate6_max_r2.toFixed(4),
      ];
    },
    camera: {
      yaw: 0.14,
      pitch: 0.14,
      dist: 4.52,
      minDist: 1.6,
      maxDist: 12.0,
      fov: 38,
      target: [-0.08, 0.0, 0.0],
      clear: [0.0005, 0.0009, 0.0028, 1.0],
      bloomThreshold: 0.24,
      bloomKnee: 0.24,
      bloomTight: 0.56,
      bloomWide: 0.40,
      exposure: 1.16,
      vignette: 0.12,
      pointScale: 3.8,
      fogNear: 2.2,
      fogFar: 10.5,
      autoSpin: 0.035,
    },
    defaultState: function () {
      return {
        stage: 3,
        sweep: 1.0,
        modeSpotlight: "all",
        pairFilter: "all",
      };
    },
    controls: function () {
      const modeOpts = [{ value: "all", label: "All 8 Shared Directions" }];
      for (let m = 0; m < 8; m++) {
        modeOpts.push({
          value: String(m),
          label: "Direction " + (m + 1) + " (Qwen3 × Granite " + Math.round(C.L2_QG[m] * 100) + "%)",
        });
      }
      return [
        {
          type: "segmented",
          key: "stage",
          label: "Peel Away Surface Clues",
          cols: 2,
          options: [
            { value: "0", label: "0: Raw (0)" },
            { value: "1", label: "1: -Words (48)" },
            { value: "2", label: "2: -Patterns (66)" },
            { value: "3", label: "3: -All (85)" },
          ],
          onChangeState: function (st, val) {
            const idx = parseInt(val, 10) || 0;
            st.stage = idx;
            st.sweep = idx / 3.0;
          },
        },
        {
          type: "range",
          key: "sweep",
          label: "Slide the Surface-Clue Filter",
          min: 0,
          max: 1,
          step: 0.01,
          format: function (v) { return Math.round(v * 85) + " of 85 peeled"; },
          onChangeState: function (st, val) {
            st.stage = Math.round(val * 3);
          },
        },
        {
          type: "select",
          key: "modeSpotlight",
          label: "Spotlight One Shared Direction",
          options: modeOpts,
        },
        {
          type: "segmented",
          key: "pairFilter",
          label: "AI Pair Comparison",
          cols: 4,
          options: [
            { value: "all", label: "All 3" },
            { value: "qg", label: "Q×G" },
            { value: "qm", label: "Q×M" },
            { value: "gm", label: "G×M" },
          ],
        },
      ];
    },
    metrics: function (b, st) {
      const dc = b.ch6.dark_continuum;
      const tb = b.ch6.torus_and_bpe_trap;
      const info = getCh6StageInfo(st.stage !== undefined ? st.stage : 3, st.sweep);
      const pf = st.pairFilter || "all";
      const pairStat =
        pf === "qg" ? "Qwen3 × Granite " + (dc.pairs.qwen3_vs_granite.mean_r * 100).toFixed(1) + "% match" :
        pf === "qm" ? "Qwen3 × Mamba " + (dc.pairs.qwen3_vs_mamba.mean_r * 100).toFixed(1) + "% match" :
        pf === "gm" ? "Granite × Mamba " + (dc.pairs.granite_vs_mamba.mean_r * 100).toFixed(1) + "% match" :
        (dc.pairs.granite_vs_mamba.mean_r * 100).toFixed(0) + "%–" + (dc.pairs.qwen3_vs_granite.mean_r * 100).toFixed(0) + "% match";
      return [
        { label: "Shared 8-Way Core Richness", value: dc.pr_8d.toFixed(2) + " / 8.00 (evenness " + dc.h_12_entropy + ")", tone: "" },
        { label: "How Closely AIs Agree", value: pairStat, tone: "magenta" },
        { label: "Granite False Word-Split Ring", value: "+" + info.graniteZ.toFixed(2) + " (raw +" + tb.granite_raw_bpe_z.toFixed(2) + " -> +" + tb.granite_clean_z.toFixed(2) + ")", tone: info.graniteZ > 2 ? "rose" : "emerald" },
        { label: "Surface Clue Leak Score", value: info.darkG6.toFixed(4) + " (Real ring +" + tb.tier1_qgm_z.toFixed(2) + ")", tone: "amber" },
      ];
    },
    build: function (geo, st, _t, isMaximal) {
      const stage = parseInt(st.stage !== undefined ? st.stage : 3, 10);
      const sweep = st.sweep !== undefined ? st.sweep : stage / 3.0;
      st.info = st.info || getCh6StageInfo(stage, isMaximal ? sweep : undefined);
      const bpeEnergy = isMaximal
        ? clamp(Math.pow(1.0 - sweep, 1.35), 0.012, 1.0)
        : [1.0, 0.66, 0.36, 0.015][stage];
      const modeSpot = st.modeSpotlight !== undefined ? String(st.modeSpotlight) : "all";
      const pairFilter = st.pairFilter || "all";
      const rng = mulberry32(60085 + stage * 53);

      // LEFT HALF: Known 3D Confounds + Sliding Frosted Optical Erasure Plane
      const planeX = isMaximal ? lerp(-1.32, -0.36, sweep) : lerp(-0.56, -0.38, stage / 3);
      const pH = 0.76, pZ = 0.54, tiltX = -0.26;
      const glassA = 0.16 + 0.07 * sweep;
      const q0 = [planeX - tiltX, -pH, -pZ], q1 = [planeX + tiltX, -pH, pZ];
      const q2 = [planeX + tiltX, pH, pZ], q3 = [planeX - tiltX, pH, -pZ];
      geo.addGlassQuad(q0, q1, q2, q3, 0.42, 0.72, 1.04, glassA);
      geo.addBoldGlowLine(q1[0], q1[1], q1[2], q2[0], q2[1], q2[2], 0.62, 0.92, 1.25, 0.56 + 0.25 * sweep, 0.004);
      geo.addGlowLine(q3[0], q3[1], q3[2], q2[0], q2[1], q2[2], 0.60, 0.88, 1.22, 0.54);
      geo.addGlowLine(q0[0], q0[1], q0[2], q1[0], q1[1], q1[2], 0.60, 0.88, 1.22, 0.54);
      geo.addGlowLine(q0[0], q0[1], q0[2], q3[0], q3[1], q3[2], 0.50, 0.76, 1.08, 0.44);
      geo.addRefLine(
        lerp(q0[0], q1[0], 0.2), lerp(q0[1], q3[1], 0.85), lerp(q0[2], q1[2], 0.2),
        lerp(q0[0], q1[0], 0.85), lerp(q0[1], q3[1], 0.35), lerp(q0[2], q1[2], 0.85),
        0.72, 0.86, 1.0, 0.16
      );

      // 3D Confound Solids fading cleanly as the optical erasure glass sweeps past them!
      const cubeA = sweep < 0.28 ? 0.68 : 0.16;
      const cx0 = -1.52, cy0 = 0.16, cz0 = 0.12, cs = 0.18;
      const cVerts = [
        [cx0-cs,cy0-cs,cz0-cs],[cx0+cs,cy0-cs,cz0-cs],[cx0+cs,cy0+cs,cz0-cs],[cx0-cs,cy0+cs,cz0-cs],
        [cx0-cs,cy0-cs,cz0+cs],[cx0+cs,cy0-cs,cz0+cs],[cx0+cs,cy0+cs,cz0+cs],[cx0-cs,cy0+cs,cz0+cs],
      ];
      const cEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      for (const e of cEdges) {
        geo.addRefLine(cVerts[e[0]][0], cVerts[e[0]][1], cVerts[e[0]][2], cVerts[e[1]][0], cVerts[e[1]][1], cVerts[e[1]][2], 0.72, 0.82, 0.94, cubeA);
      }

      const coneA = sweep < 0.62 ? 0.64 : 0.15;
      const kx0 = -1.10, ky0 = -0.02, kz0 = 0.0, kr = 0.16, kh = 0.38;
      geo.addCircle3D(kx0, ky0 - kh * 0.4, kz0, [1, 0, 0], [0, 0, 1], kr, 24, 0.72, 0.82, 0.94, coneA, false);
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        geo.addRefLine(kx0, ky0 + kh * 0.6, kz0, kx0 + Math.cos(a) * kr, ky0 - kh * 0.4, kz0 + Math.sin(a) * kr, 0.72, 0.82, 0.94, coneA);
      }

      const gridA = sweep < 0.92 ? 0.65 : 0.14;
      const gx0 = -0.78;
      for (let i = -2; i <= 2; i++) {
        const f = i * 0.09;
        geo.addRefLine(gx0, f, -0.18, gx0, f, 0.18, 0.88, 0.62, 0.56, gridA);
        geo.addRefLine(gx0, -0.18, f, gx0, 0.18, f, 0.88, 0.62, 0.56, gridA);
      }
      geo.addDashedLine(planeX, 0.24, 0.1, planeX + 0.48, 0.14, 0.05, 10, 0.58, 0.72, 0.88, 0.24, false);
      geo.addDashedLine(planeX, -0.22, -0.1, planeX + 0.48, -0.16, -0.05, 10, 0.58, 0.72, 0.88, 0.24, false);

      // RIGHT HALF: Radiant 8D Dark Continuum Hyper-Manifold (64,000 pts in maximal vs 20,000 in essay)
      const mx = 0.56, my = 0.0, mz = 0.0;
      const modeQG = C.L2_QG, modeQM = C.L2_QM, modeGM = C.L2_GM;
      const activeModeArr =
        pairFilter === "qg" ? modeQG :
        pairFilter === "qm" ? modeQM :
        pairFilter === "gm" ? modeGM :
        modeQG.map(function (_v, idx) { return (modeQG[idx] + modeQM[idx] + modeGM[idx]) / 3.0; });

      geo.addCircle3D(mx, my, mz, [1, 0, 0], [0, 0, 1], 0.98, 72, 0.58, 0.68, 0.82, 0.24, false);
      geo.addCircle3D(mx, my + 0.74, mz, [1, 0, 0], [0, 0, 1], 0.32, 48, 0.58, 0.68, 0.82, 0.22, false);
      geo.addCircle3D(mx, my - 0.74, mz, [1, 0, 0], [0, 0, 1], 0.32, 48, 0.58, 0.68, 0.82, 0.22, false);
      geo.addRefLine(mx, my - 0.94, mz, mx, my + 0.94, mz, 0.58, 0.68, 0.82, 0.26);
      geo.addRefLine(mx - 1.05, my, mz, mx + 1.05, my, mz, 0.58, 0.68, 0.82, 0.24);

      const nMandala = isMaximal ? 64000 : 20000;
      const aMan = isMaximal ? 0.072 : 0.16;
      const spotIdx = modeSpot === "all" ? -1 : parseInt(modeSpot, 10);
      for (let i = 0; i < nMandala; i++) {
        const theta = rng() * Math.PI * 2;
        const phi = Math.acos(2 * rng() - 1) - Math.PI * 0.5;
        const mIdx = ((theta / (Math.PI * 2)) * 8) % 8;
        const i0 = Math.floor(mIdx) % 8;
        const i1 = (i0 + 1) % 8;
        const f = mIdx - Math.floor(mIdx);
        const rAmp = lerp(activeModeArr[i0], activeModeArr[i1], f);
        const lobe = 0.52 + 0.26 * rAmp + 0.13 * Math.cos(8 * theta) * Math.cos(phi * 2) + 0.05 * Math.sin(4 * phi);
        const shellLayer = 0.84 + 0.22 * (i % 3) * 0.5;
        const rad = lobe * shellLayer;
        const x = mx + rad * Math.cos(phi) * Math.cos(theta);
        const y = my + rad * Math.cos(phi) * Math.sin(theta);
        const z = mz + rad * Math.sin(phi) * 0.74;
        const c = plasmaColor(((theta / (Math.PI * 2)) + 0.15) % 1.0, 1.04);
        let boost = 0.55 + 0.65 * Math.abs(Math.cos(8 * theta));
        let alpha = aMan;
        if (spotIdx >= 0) {
          const spotAng = (spotIdx / 8) * Math.PI * 2 + Math.PI / 8;
          const dAng = Math.abs(Math.atan2(Math.sin(theta - spotAng), Math.cos(theta - spotAng)));
          if (dAng < 0.36) { boost *= 1.45; alpha *= 1.5; }
          else { boost *= 0.42; alpha *= 0.45; }
        }
        geo.addPoint(x, y, z, c[0] * boost, c[1] * boost, c[2] * boost, alpha, (1.65 + rng() * 1.0) * (isMaximal ? 0.86 : 1.0));
      }

      for (let pLayer = -2; pLayer <= 2; pLayer++) {
        const zOff = pLayer * 0.16;
        const scaleZ = Math.cos(pLayer * 0.32);
        let px = 0, py = 0, pz = 0, pc = null;
        for (let s = 0; s <= 128; s++) {
          const th = (s / 128) * Math.PI * 2;
          const rAmp = catmullRom(activeModeArr, (s % 128) / 128);
          const rad = (0.56 + 0.24 * rAmp + 0.13 * Math.cos(8 * th)) * scaleZ;
          const x = mx + rad * Math.cos(th), y = my + rad * Math.sin(th), z = mz + zOff;
          const c = plasmaColor(((th / (Math.PI * 2)) + 0.15) % 1.0, 0.98);
          if (s > 0) geo.addGlowLineGrad(px, py, pz, pc[0], pc[1], pc[2], 0.22, x, y, z, c[0], c[1], c[2], 0.22);
          px = x; py = y; pz = z; pc = c;
        }
      }

      // 8 Canonical Mode Nodes + 28-Chord Sacred-Geometry Lattice
      const modeNodes = [];
      const probes = [];
      for (let m = 0; m < 8; m++) {
        const th = (m / 8) * Math.PI * 2 + Math.PI / 8;
        const rM = 0.42 + 0.22 * activeModeArr[m];
        const nx = mx + Math.cos(th) * rM;
        const ny = my + Math.sin(th) * rM;
        const nz = mz + Math.sin(m * 1.5) * 0.16;
        modeNodes.push([nx, ny, nz]);
        const isSpot = spotIdx === m;
        const c = isSpot ? [1.75, 1.35, 0.42] : plasmaColor(((th / (Math.PI * 2)) + 0.15) % 1.0, spotIdx >= 0 ? 0.72 : 1.35);
        geo.addStar(nx, ny, nz, c[0], c[1], c[2], isSpot ? 8.8 : 5.6, isSpot ? 0.62 : 0.44);
        probes.push({
          id: "mode_" + m,
          x: nx, y: ny, z: nz,
          label: "Shared Direction #" + (m + 1),
          subtitle: "One of 8 Deep Patterns Agreed On by All Three AIs",
          badge: "Q×G " + Math.round(modeQG[m] * 100) + "%",
          color: isSpot ? COLORS.amber : COLORS.cyan,
          group: "Shared Core Direction",
          details: [
            { k: "Qwen3 × Granite Match", v: (modeQG[m] * 100).toFixed(1) + "%" },
            { k: "Qwen3 × Mamba Match", v: (modeQM[m] * 100).toFixed(1) + "%" },
            { k: "Granite × Mamba Match", v: (modeGM[m] * 100).toFixed(1) + "%" },
            { k: "Surface Clue Leak", v: B.ch6.dark_continuum.gate6_max_r2.toFixed(4) + " (85 clues peeled)" },
          ],
        });
      }
      // 16 outer star-flower shell lobe stations for dense spatial lassoing
      for (let li = 0; li < 16; li++) {
        const th = (li / 16) * Math.PI * 2;
        const mIdx = Math.floor(li / 2) % 8;
        const rAmp = activeModeArr[mIdx];
        const rad = 0.56 + 0.24 * rAmp + 0.13 * Math.cos(8 * th);
        probes.push({
          id: "mandala_lobe_" + li,
          x: mx + Math.cos(th) * rad,
          y: my + Math.sin(th) * rad,
          z: mz + Math.sin(li * 1.1) * 0.18,
          label: "Shared Core Petal #" + (li + 1) + " (Direction " + (mIdx + 1) + ")",
          subtitle: "Outer Rim of the Clean 8-Direction Shared Core",
          badge: Math.round(rAmp * 100) + "% match",
          color: COLORS.magenta,
          group: "Shared Core Rim",
          radiusPx: 16,
          details: [
            { k: "AI Match Strength", v: (rAmp * 100).toFixed(1) + "%" },
            { k: "Core Richness", v: B.ch6.dark_continuum.pr_8d.toFixed(2) + " / 8.00" },
            { k: "Spread Evenness", v: B.ch6.dark_continuum.h_12_entropy.toFixed(4) },
            { k: "Surface Clue Leak", v: st.info.darkG6.toFixed(4) },
          ],
        });
      }
      for (let i = 0; i < 8; i++) {
        for (let j = i + 1; j < 8; j++) {
          const hi = spotIdx >= 0 && (i === spotIdx || j === spotIdx);
          geo.addGlowLine(
            modeNodes[i][0], modeNodes[i][1], modeNodes[i][2],
            modeNodes[j][0], modeNodes[j][1], modeNodes[j][2],
            hi ? 1.65 : 0.78, hi ? 1.15 : 0.88, hi ? 0.42 : 1.15, hi ? 0.56 : 0.18
          );
        }
      }

      // Three Volumetric AI Family Beams (Mamba Amber, Granite Magenta, Qwen3 Cyan)
      const beams = [
        { ang: 2.18, col: [1.62, 0.78, 0.14], hex: COLORS.amber, sp: "Mamba-2.8B (Fast Stream)", pair: "qm", rStat: B.ch6.dark_continuum.pairs.qwen3_vs_mamba },
        { ang: 0.42, col: [1.38, 0.34, 1.68], hex: COLORS.magenta, sp: "Granite-3.1 (Standard)", pair: "qg", rStat: B.ch6.dark_continuum.pairs.qwen3_vs_granite },
        { ang: 4.18, col: [0.18, 0.98, 1.72], hex: COLORS.cyan, sp: "Qwen3-4B (Modern)", pair: "all", rStat: B.ch6.dark_continuum.pairs.granite_vs_mamba },
      ];
      const nBeamPts = isMaximal ? 2200 : 380;
      for (const bm of beams) {
        const dx = Math.cos(bm.ang), dy = Math.sin(bm.ang);
        const dim = pairFilter === "all" || (pairFilter === "qg" && bm.pair !== "qm") || (pairFilter === "qm" && bm.pair !== "qg") || (pairFilter === "gm" && bm.pair !== "all") ? 1.0 : 0.3;
        for (let s = 0; s < 5; s++) {
          const off = (s - 2) * 0.012;
          geo.addGlowLine(
            mx, my, mz, mx + dx * 1.55 - dy * off, my + dy * 1.55 + dx * off, mz,
            bm.col[0] * dim, bm.col[1] * dim, bm.col[2] * dim, (0.55 - Math.abs(s - 2) * 0.14) * dim
          );
        }
        for (let i = 0; i < nBeamPts; i++) {
          const distB = 0.08 + rng() * 1.38;
          const cone = 0.015 + distB * 0.095;
          const side = (rng() - 0.5) * 2 * cone;
          geo.addPoint(
            mx + dx * distB - dy * side,
            my + dy * distB + dx * side,
            mz + (rng() - 0.5) * cone,
            bm.col[0] * dim, bm.col[1] * dim, bm.col[2] * dim,
            (isMaximal ? 0.068 : 0.16) * (1 - distB * 0.45) * dim,
            (1.9 + distB * 1.9) * (isMaximal ? 0.88 : 1.0)
          );
        }
        probes.push({
          id: "beam_" + bm.sp.slice(0, 5),
          x: mx + dx * 1.15, y: my + dy * 1.15, z: mz,
          label: bm.sp + " Shared Beam",
          subtitle: "How Strongly This AI Family Connects to the Shared Core",
          badge: "match " + (bm.rStat.mean_r * 100).toFixed(1) + "%",
          color: bm.hex,
          group: "AI Family Beam",
          details: [
            { k: "Average 8-Way Match", v: (bm.rStat.mean_r * 100).toFixed(1) + "%" },
            { k: "Chance-Beating Strength", v: "+" + bm.rStat.z_perm.toFixed(1) + " above random" },
            { k: "Shared Core Richness", v: B.ch6.dark_continuum.pr_8d.toFixed(2) + " / 8.00" },
            { k: "Spread Evenness", v: B.ch6.dark_continuum.h_12_entropy.toFixed(4) },
          ],
        });
      }
      geo.addStar(mx, my, mz, 1.65, 1.55, 1.85, 9.0, 0.65);

      // Granite's Spurious Rose-Amber Word-Split Outer Halo (dissolves cleanly Step 0 -> 3!)
      if (bpeEnergy > 0.025) {
        const nBpe = Math.floor((isMaximal ? 6400 : 3800) * bpeEnergy);
        const rBpe = 0.92 + 0.12 * bpeEnergy;
        for (let i = 0; i < nBpe; i++) {
          const u = rng() * Math.PI * 2;
          const v = rng() * Math.PI * 2;
          const rTube = 0.11 * bpeEnergy;
          const rr = rBpe + rTube * Math.cos(v);
          const bx = mx + rr * Math.cos(u);
          const by = my + rr * Math.sin(u);
          const bz = mz + rTube * Math.sin(v) * 1.6 + Math.sin(u * 3) * 0.14;
          geo.addPoint(bx, by, bz, 1.72 * bpeEnergy, 0.28 * bpeEnergy, 0.36 * bpeEnergy, (isMaximal ? 0.20 : 0.34) * bpeEnergy, 2.2 + rng() * 1.4);
        }
        geo.addCircle3D(mx, my, mz, [1, 0, 0], [0, 1, 0], rBpe, 84, 1.68 * bpeEnergy, 0.32 * bpeEnergy, 0.38 * bpeEnergy, 0.72 * bpeEnergy, true, 0.006 * bpeEnergy);
      } else if (isMaximal) {
        // Fine optical refraction shimmer particles along the frosted glass plane at full erasure
        for (let i = 0; i < 4200; i++) {
          const u = rng(), v = rng();
          const gx = lerp(q0[0], q1[0], u);
          const gy = lerp(-pH, pH, v);
          const gz = lerp(-pZ, pZ, u);
          geo.addPoint(gx, gy, gz, 0.48, 0.82, 1.24, 0.042, 1.4);
        }
      }

      // Left-side 3D surface-clue solids + frosted filter glass + Granite false halo samples
      probes.push({
        id: "erasure_glass",
        x: planeX, y: 0.0, z: 0.0,
        label: "Surface-Clue Filter Glass",
        subtitle: Math.round(sweep * 85) + " of 85 Surface Word & Formatting Clues Peeled Away",
        badge: "leak " + st.info.darkG6.toFixed(4),
        color: COLORS.cyan,
        group: "Surface-Clue Filter",
        details: [
          { k: "Surface Clues Peeled", v: Math.round(sweep * 85) + " / 85 (Words + Patterns + Length)" },
          { k: "Granite False Ring", v: "+" + st.info.graniteZ.toFixed(2) + " (drops +6.27 -> +0.06)" },
          { k: "Real Shared Double-Ring", v: "+" + st.info.tier1TorusZ.toFixed(3) + " (survives)" },
          { k: "Surface Clue Leak", v: st.info.darkG6.toFixed(4) },
        ],
      });
      probes.push({
        id: "bpe_halo",
        x: mx, y: 0.96, z: 0.0,
        label: "Granite's Fake Word-Split Ring",
        subtitle: "Mirage Caused by How Words Get Chopped Into Pieces",
        badge: "score +" + st.info.graniteZ.toFixed(2),
        color: st.info.graniteZ > 2 ? COLORS.rose : COLORS.emerald,
        group: "False Outer Halo",
        details: [
          { k: "Before Peeling Clues", v: "+" + B.ch6.torus_and_bpe_trap.granite_raw_bpe_z.toFixed(2) + " (leak " + B.ch6.torus_and_bpe_trap.granite_raw_bpe_g6.toFixed(4) + ")" },
          { k: "After Peeling Clues", v: "+" + B.ch6.torus_and_bpe_trap.granite_clean_z.toFixed(2) + " (vanishes)" },
          { k: "Current Ring Score", v: "+" + st.info.graniteZ.toFixed(2) },
          { k: "Clean Shared Core", v: B.ch6.dark_continuum.pr_8d.toFixed(2) + " / 8.00" },
        ],
      });
      probes.push(
        {
          id: "confound_cube",
          x: cx0, y: cy0, z: cz0,
          label: "Topic & Vocabulary Words (48 clues)",
          subtitle: sweep >= 0.28 ? "Peeled Away by Filter Glass" : "Still Present in Raw Readings",
          badge: sweep >= 0.28 ? "PEELED" : "RAW",
          color: COLORS.muted,
          group: "Peeled Surface Clue",
          details: [
            { k: "Clue Group", v: "48 topic labels & word-frequency clues" },
            { k: "Status", v: sweep >= 0.28 ? "Filtered out cleanly" : "Present before filtering" },
            { k: "Granite False Ring", v: "+" + st.info.graniteZ.toFixed(2) },
            { k: "Total Clues Peeled", v: Math.round(sweep * 85) + " / 85" },
          ],
        },
        {
          id: "confound_cone",
          x: kx0, y: ky0, z: kz0,
          label: "Named System Story Patterns (18 clues)",
          subtitle: sweep >= 0.62 ? "Peeled Away by Filter Glass" : "Still Present in Raw Readings",
          badge: sweep >= 0.62 ? "PEELED" : "RAW",
          color: COLORS.muted,
          group: "Peeled Surface Clue",
          details: [
            { k: "Clue Group", v: "18 named human system-story archetypes" },
            { k: "Status", v: sweep >= 0.62 ? "Filtered out cleanly" : "Present" },
            { k: "Shared Core Survival", v: "Unchanged (" + B.ch6.dark_continuum.pr_8d.toFixed(2) + " / 8.00)" },
            { k: "Total Clues Peeled", v: Math.round(sweep * 85) + " / 85" },
          ],
        },
        {
          id: "confound_bpe",
          x: gx0, y: 0, z: 0,
          label: "Word-Splitting & Length Quirks (19 clues)",
          subtitle: sweep >= 0.92 ? "Peeled Away -> 0.0000 Surface Leak" : "Source of Granite's Fake Ring",
          badge: sweep >= 0.92 ? "PEELED" : "FAKE RING",
          color: sweep >= 0.92 ? COLORS.emerald : COLORS.rose,
          group: "Peeled Surface Clue",
          details: [
            { k: "Clue Group", v: "19 word-piece count, signal strength & surprise quirks" },
            { k: "Granite Before -> After", v: "+6.27 -> +0.06" },
            { k: "Surface Clue Leak", v: st.info.darkG6.toFixed(4) },
            { k: "Total Clues Peeled", v: Math.round(sweep * 85) + " / 85" },
          ],
        }
      );
      for (let bi = 0; bi < 8; bi++) {
        const ang = (bi / 8) * Math.PI * 2;
        const rB = 0.92 + 0.12 * bpeEnergy;
        probes.push({
          id: "bpe_ring_" + bi,
          x: mx + Math.cos(ang) * rB,
          y: my + Math.sin(ang) * rB,
          z: mz + Math.sin(ang * 3) * 0.14,
          label: "False Halo Section #" + (bi + 1),
          subtitle: bpeEnergy > 0.05 ? "Fake Ring From Word-Splitting Quirks" : "Dissolved Mirage Boundary",
          badge: Math.round(bpeEnergy * 100) + "% left",
          color: bpeEnergy > 0.15 ? COLORS.rose : COLORS.emerald,
          group: "False Outer Halo",
          radiusPx: 16,
          details: [
            { k: "False Halo Left", v: (bpeEnergy * 100).toFixed(1) + "%" },
            { k: "Granite False Ring", v: "+" + st.info.graniteZ.toFixed(2) },
            { k: "Surface Clue Leak", v: st.info.darkG6.toFixed(4) },
            { k: "Surface Clues Peeled", v: Math.round(sweep * 85) + " / 85" },
          ],
        });
      }
      st.probes = probes;
    },
    hud: function (ctx, glInst, st, isMaximal) {
      const sr = HUD.getSafeRect(ctx);
      const safeW = sr.right - sr.left;
      const erasedN = isMaximal && st.sweep !== undefined ? Math.round(st.sweep * 85) : [0, 48, 66, 85][st.stage || 0];
      HUD.title(ctx, (isMaximal ? "12 · " : "") + st.info.title, null, {
        maxTitleW: safeW - (isMaximal ? 196 : 196),
        reserveTopRight: isMaximal ? 196 : 120,
      });
      const pL = glInst.project(-0.92, -0.82, 0);
      const pR = glInst.project(0.66, -0.92, 0);
      HUD.pill(ctx, pL.visible ? pL.x : sr.left + safeW * 0.24, sr.bottom - 12, "SURFACE CLUES PEELED (" + erasedN + "/85)", {
        align: "center", height: 20, font: "700 10.5px sans-serif", color: "#cbd5e1",
      });
      HUD.pill(ctx, pR.visible ? pR.x : sr.left + safeW * 0.68, sr.bottom - 12, "SHARED 8-WAY CORE · 7.76 / 8.00", {
        align: "center", dot: COLORS.cyan, height: 20, font: "700 10.5px sans-serif",
      });
      const topBase = isMaximal ? sr.top + 12 : sr.top + 38;
      HUD.pill(ctx, sr.right - 2, topBase, "Granite fake ring = +" + st.info.graniteZ.toFixed(2), {
        align: "right", dot: st.info.graniteZ > 2 ? COLORS.rose : COLORS.emerald, height: 20, font: "700 10.8px sans-serif",
      });
      HUD.pill(ctx, sr.right - 2, topBase + 24, "Real double-ring = +" + st.info.tier1TorusZ.toFixed(3), {
        align: "right", dot: COLORS.cyan, height: 20, font: "600 10.6px sans-serif",
      });
      HUD.pill(ctx, sr.right - 2, topBase + 48, "Surface leak = " + st.info.darkG6.toFixed(4), {
        align: "right", dot: st.info.darkG6 < 0.02 ? COLORS.emerald : COLORS.amber, height: 20, font: "600 10.6px sans-serif",
      });
    },
  };

  window.__OBSERVATORY_STAGE_ORDER__ = [
    "01-undulating-manifold",
    "02-double-shadow-collapse",
    "03-grassmannian-4d-cloud",
    "04-mri-eval-gyro-gantry",
    "05-spectral-pulse-landscape",
    "06-shortcut-angiography-crystals",
    "07-so4-hopf-geodesic-bridge",
    "08-gate1-hollow-donut-null",
    "09-uncollapsed-sideband-chamber",
    "10-grassmannian-keystone-arches",
    "11-long-context-128k-ribbons",
    "12-dark-continuum-synthesizer",
  ];
})();
