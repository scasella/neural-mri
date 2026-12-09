/* High-Dimensional Brain Imaging: Shared WebGL2 HDR Volumetric Engine & Math Core
 * Zero external dependencies, zero CDN, XSS-safe DOM creation, 100% locked repository tensors.
 * Multi-pass RGBA16F HDR framebuffer -> dual-scale 9-tap separable Gaussian bloom -> ACES filmic composite.
 */
(function () {
  "use strict";

  const B = window.__BRAIN_IMAGING_BUNDLE__;
  if (!B) {
    return;
  }

  const params = new URLSearchParams(window.location.search);
  const isScreenshot = params.get("screenshot") === "1";
  const forceReduced =
    params.get("reducedMotion") === "1" ||
    (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  if (forceReduced) {
    document.body.classList.add("reduced-motion");
  }
  if (params.get("mode") === "compact") {
    document.body.classList.add("compact-mode");
  }

  const COLORS = {
    bg: "#05070d",
    grid: "#1b263b",
    axis: "#334155",
    ink: "#f1f5f9",
    body: "#d6e0ec",
    muted: "#9fb0c7",
    cyan: "#38bdf8",
    amber: "#fbbf24",
    orange: "#ff7a18",
    magenta: "#e879f9",
    emerald: "#34d399",
    rose: "#fb7185",
  };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else if (k === "disabled" && !v) continue;
        else node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function setMetrics(hostId, items) {
    const host = typeof hostId === "string" ? document.getElementById(hostId) : hostId;
    if (!host) return;
    host.replaceChildren();
    for (const item of items) {
      const cell = el("div", { class: "metric-cell " + (item.tone || "") });
      cell.appendChild(el("p", { class: "metric-label" }, item.label));
      cell.appendChild(el("p", { class: "metric-value" }, item.value));
      host.appendChild(cell);
    }
  }

  function setBarList(hostId, rows) {
    const host = typeof hostId === "string" ? document.getElementById(hostId) : hostId;
    if (!host) return;
    host.replaceChildren();
    for (const r of rows) {
      const row = el("div", { class: "bar-row" });
      row.appendChild(el("span", { class: "bar-label" }, r.label));
      const track = el("div", { class: "bar-track" });
      const pct = Math.max(2, Math.min(100, r.frac * 100));
      const fill = el("div", {
        class: "bar-fill",
        style: "width:" + pct.toFixed(1) + "%;background:" + r.color + ";",
      });
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(el("span", { class: "bar-num" }, r.valueText));
      host.appendChild(row);
    }
  }

  function fmtPct(v, digits) {
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function smoothstep(e0, e1, x) {
    const d = e1 - e0;
    const t = clamp((x - e0) / (Math.abs(d) < 1e-6 ? 1e-6 : d), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function catmullRom(arr, u) {
    const n = arr.length;
    if (n === 0) return 0;
    if (n === 1) return arr[0];
    const x = clamp(u, 0, 1) * (n - 1);
    const i = Math.min(n - 2, Math.floor(x));
    const t = x - i;
    const p0 = arr[Math.max(0, i - 1)];
    const p1 = arr[i];
    const p2 = arr[Math.min(n - 1, i + 1)];
    const p3 = arr[Math.min(n - 1, i + 2)];
    const t2 = t * t;
    const t3 = t2 * t;
    return (
      0.5 *
      (2 * p1 +
        (-p0 + p2) * t +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
    );
  }

  // Exact Chi_d distribution PDF, survival function, and inverse quantile (for d = 2, 3, 4, 8, 16)
  function erfcApprox(x) {
    const z = Math.abs(x);
    const t = 1.0 / (1.0 + 0.5 * z);
    const r =
      t *
      Math.exp(
        -z * z -
          1.26551223 +
          t *
            (1.00002368 +
              t *
                (0.37409196 +
                  t *
                    (0.09678418 +
                      t *
                        (-0.18628806 +
                          t *
                            (0.27886807 +
                              t *
                                (-1.13520398 +
                                  t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
      );
    return x >= 0 ? r : 2.0 - r;
  }

  function logGammaHalf(d) {
    // Exact ln(Gamma(d/2)) for integer d >= 1
    if (d % 2 === 0) {
      let s = 0;
      for (let k = 2; k < d / 2; k++) s += Math.log(k);
      return s;
    }
    let s = 0.5 * Math.log(Math.PI);
    for (let k = 1; k <= (d - 1) / 2; k++) s += Math.log(k - 0.5);
    return s;
  }

  function chiPDF(r, d) {
    if (r <= 1e-6) return 0;
    const lp = (1 - d * 0.5) * Math.log(2) + (d - 1) * Math.log(r) - 0.5 * r * r - logGammaHalf(d);
    return Math.exp(lp);
  }

  function chiSurvival(r, d) {
    if (r <= 0) return 1.0;
    const x = 0.5 * r * r;
    if (d % 2 === 0) {
      const k = d / 2;
      let sum = 1.0;
      let term = 1.0;
      for (let j = 1; j < k; j++) {
        term *= x / j;
        sum += term;
      }
      return clamp(sum * Math.exp(-x), 0, 1);
    }
    // Odd d (e.g. d = 3)
    const sx = Math.sqrt(x);
    let q = erfcApprox(sx);
    if (d >= 3) {
      const k = (d - 1) / 2;
      let term = (2.0 / Math.sqrt(Math.PI)) * sx * Math.exp(-x);
      let extra = term;
      for (let j = 1; j < k; j++) {
        term *= x / (j + 0.5);
        extra += term;
      }
      q += extra;
    }
    return clamp(q, 0, 1);
  }

  function chiQuantile(qKeep, d) {
    if (qKeep >= 0.9999) return 0;
    let lo = 0;
    let hi = Math.sqrt(d) + 8.0;
    for (let it = 0; it < 42; it++) {
      const mid = 0.5 * (lo + hi);
      if (chiSurvival(mid, d) > qKeep) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  // Exact Optical Plasma Color Ramp: Solar Gold/Amber -> Coral -> Rose Magenta -> Ultramarine -> Electric Sapphire Cyan
  const PLASMA_STOPS = [
    [0.0, 1.48, 0.62, 0.08],
    [0.24, 1.24, 0.28, 0.16],
    [0.48, 0.98, 0.28, 0.82],
    [0.72, 0.24, 0.44, 1.32],
    [1.0, 0.16, 0.92, 1.48],
  ];

  function plasmaColor(t, boost) {
    const k = clamp(t, 0, 1);
    const b = boost === undefined ? 1.0 : boost;
    for (let i = 0; i < PLASMA_STOPS.length - 1; i++) {
      const s0 = PLASMA_STOPS[i];
      const s1 = PLASMA_STOPS[i + 1];
      if (k <= s1[0]) {
        const f = (k - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
        return [
          lerp(s0[1], s1[1], f) * b,
          lerp(s0[2], s1[2], f) * b,
          lerp(s0[3], s1[3], f) * b,
        ];
      }
    }
    const last = PLASMA_STOPS[PLASMA_STOPS.length - 1];
    return [last[1] * b, last[2] * b, last[3] * b];
  }

  const POLE_HDR = [
    [1.48, 0.72, 0.14], // Pole 0: Solar Amber
    [0.18, 0.88, 1.52], // Pole 1: Sapphire Cyan
    [1.18, 0.34, 1.38], // Pole 2: Luminous Magenta
    [0.22, 1.18, 0.78], // Pole 3: Emerald Cyan
  ];

  const PULSES = [
    { id: "p1", short: "1. Thinking Width", title: "Checkup 1: How Wide the AI's Thinking Opens in the Middle", angle: 0 },
    { id: "p2", short: "2. Idea Separation", title: "Checkup 2: How Cleanly Ideas Separate Once Fluff Is Removed", angle: 60 },
    { id: "p3", short: "3. Memory Spikes", title: "Checkup 3: Spotting Duplicate Clutter & Sharp Memory Spikes", angle: 120 },
    { id: "p4", short: "4. Step Order", title: "Checkup 4: Does Step Order Matter? (A-then-B vs. B-then-A)", angle: 180 },
    { id: "p5", short: "5. Broken-Step Test", title: "Checkup 5: Does the AI Notice a Broken Math Step Mid-Answer?", angle: 240 },
    { id: "p6", short: "6. Hard Puzzle Load", title: "Checkup 6: Keeping Track of Long, Tricky Multi-Step Context", angle: 300 },
  ];

  function friendlyStatus(raw) {
    const s = String(raw || "");
    if (s === "QUANT_REASONING_CLIFF_RISK") return "Sharp Drop on Hard Tasks";
    if (s === "RECURRENT_ORDER_AMNESIA") return "Step-Order Confusion";
    if (s === "SHORTCUT_VARNISH_CONTAMINATION") return "Surface-Fluff Bias";
    if (s === "HEALTHY" || s === "OK") return "Healthy";
    return s.replace(/_/g, " ").toLowerCase().replace(/^\w/, function (c) { return c.toUpperCase(); });
  }

  // =========================================================================
  // Column-Major 4x4 Matrix Math with Off-Center Principal-Point Shift Support
  // =========================================================================
  const Mat4 = {
    perspective: function (fovYRad, aspect, near, far, shiftX, shiftY) {
      const f = 1.0 / Math.tan(fovYRad * 0.5);
      const nf = 1.0 / (near - far);
      const out = new Float32Array(16);
      out[0] = f / Math.max(aspect, 0.01);
      out[5] = f;
      out[8] = shiftX || 0.0;
      out[9] = shiftY || 0.0;
      out[10] = (far + near) * nf;
      out[11] = -1.0;
      out[14] = 2.0 * far * near * nf;
      return out;
    },
    lookAt: function (ex, ey, ez, cx, cy, cz, ux, uy, uz) {
      let zx = ex - cx;
      let zy = ey - cy;
      let zz = ez - cz;
      let len = Math.hypot(zx, zy, zz) || 1;
      zx /= len;
      zy /= len;
      zz /= len;
      let xx = uy * zz - uz * zy;
      let xy = uz * zx - ux * zz;
      let xz = ux * zy - uy * zx;
      len = Math.hypot(xx, xy, xz);
      if (len < 1e-5) {
        xx = 1;
        xy = 0;
        xz = 0;
      } else {
        xx /= len;
        xy /= len;
        xz /= len;
      }
      const yx = zy * xz - zz * xy;
      const yy = zz * xx - zx * xz;
      const yz = zx * xy - zy * xx;
      const out = new Float32Array(16);
      out[0] = xx;
      out[1] = yx;
      out[2] = zx;
      out[3] = 0;
      out[4] = xy;
      out[5] = yy;
      out[6] = zy;
      out[7] = 0;
      out[8] = xz;
      out[9] = yz;
      out[10] = zz;
      out[11] = 0;
      out[12] = -(xx * ex + xy * ey + xz * ez);
      out[13] = -(yx * ex + yy * ey + yz * ez);
      out[14] = -(zx * ex + zy * ey + zz * ez);
      out[15] = 1;
      return out;
    },
    mul: function (a, b) {
      const out = new Float32Array(16);
      for (let col = 0; col < 4; col++) {
        const b0 = b[col * 4];
        const b1 = b[col * 4 + 1];
        const b2 = b[col * 4 + 2];
        const b3 = b[col * 4 + 3];
        out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
        out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
        out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
        out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
      }
      return out;
    },
    project: function (mvp, x, y, z, cssW, cssH) {
      const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
      const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
      const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
      const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
      if (cw <= 0.05) return { x: -999, y: -999, z: 99, w: cw, visible: false };
      const nx = cx / cw;
      const ny = cy / cw;
      return {
        x: (nx * 0.5 + 0.5) * cssW,
        y: (0.5 - ny * 0.5) * cssH,
        z: cz / cw,
        w: cw,
        visible: nx >= -1.2 && nx <= 1.2 && ny >= -1.2 && ny <= 1.2,
      };
    },
  };

  // =========================================================================
  // Shared Real-Data Helpers (Locked Bundle Tensors & Exact Matrix Solvers)
  // =========================================================================
  const L1_Q = B.ch0.w10_1_l1.species.qwen3.pr;
  const L1_G = B.ch0.w10_1_l1.species.granite.pr;
  const L1_M = B.ch0.w10_1_l1.species.mamba.pr;
  const L2_QG = B.ch6.dark_continuum.pairs.qwen3_vs_granite.per_mode_r;
  const L2_QM = B.ch6.dark_continuum.pairs.qwen3_vs_mamba.per_mode_r;
  const L2_GM = B.ch6.dark_continuum.pairs.granite_vs_mamba.per_mode_r;
  const CH0_DEPTHS = B.ch0.w10_1_l1.depth_fracs;
  const CH0_Q_NORM = L1_Q.map(function (v) { return v / 22.0; });
  const CH0_M_NORM = L1_M.map(function (v) { return v / 36.0; });
  const CH0_G_NORM = L1_G.map(function (v) { return v / 26.0; });

  function evalThesisManifoldY(u01, v01, layerIdx, phase, speciesMode) {
    const q = catmullRom(L1_Q, u01) / 36.0;
    const g = catmullRom(L1_G, u01) / 36.0;
    const m = catmullRom(L1_M, u01) / 36.0;
    const m1 = catmullRom(L2_QG, v01);
    const m2 = catmullRom(L2_QM, v01);
    const m3 = catmullRom(L2_GM, v01);

    let env;
    if (speciesMode === "qwen3") {
      env = q * 1.28 * (0.85 + 0.25 * m1);
    } else if (speciesMode === "granite") {
      env = g * 1.18 * (0.85 + 0.25 * m3);
    } else if (speciesMode === "mamba") {
      env = m * 0.98 * (0.85 + 0.25 * m2);
    } else {
      env = lerp(lerp(m * 0.95, g * 1.12, smoothstep(0.0, 0.55, v01)), q * 1.25, smoothstep(0.45, 1.0, v01));
    }
    const ridge1 = Math.sin(u01 * Math.PI * 3.2 + v01 * 4.4 + phase) * (0.14 + 0.16 * m1);
    const ridge2 = Math.cos(u01 * Math.PI * 5.6 - v01 * 3.1 - phase * 0.7) * (0.08 + 0.10 * m2);
    const fold = Math.sin((u01 * 2.2 + v01 * 1.7 + layerIdx * 0.22) * Math.PI) * 0.11 * m3;
    const edgeTaper = Math.sin(clamp(u01, 0, 1) * Math.PI) * (0.35 + 0.65 * Math.sin(clamp(v01, 0, 1) * Math.PI));
    const strataShift = (layerIdx - 1.0) * 0.085 * (0.4 + 0.6 * Math.cos(u01 * 5.0 + v01 * 4.0));
    return (env * 0.72 + (ridge1 + ridge2 + fold) * edgeTaper + strataShift) * 0.85 - 0.16;
  }

  function getSelectedCh0Block(key) {
    if (key === "all_16") {
      if (!B.ch0._all16Cache) {
        const allPts = [];
        let totalVal = 0;
        for (const bk of B.ch0.block_order) {
          const b = B.ch0.blocks[bk];
          totalVal += b.n_val;
          for (let i = 0; i < b.pts.length; i++) {
            const p = b.pts[i];
            allPts.push([p[0], p[1], p[2], p[3], p[4], b.block_id]);
          }
        }
        B.ch0._all16Cache = {
          block_id: 0,
          title: "All 16 Idea Groups",
          n_total: allPts.length,
          n_val: totalVal,
          pts: allPts,
          pole_xyz: B.ch0.blocks.block_426.pole_xyz,
        };
      }
      return B.ch0._all16Cache;
    }
    return B.ch0.blocks[key] || B.ch0.blocks.block_426;
  }

  function tomoNormVec(t) {
    const c01 = function (x) {
      return Math.max(0.08, Math.min(1, x));
    };
    return [
      c01(t.pulse1.trunk_health_score),
      c01(t.pulse2.quotient_opening / 0.85),
      c01((t.pulse3.unique_vs_clone_leverage_ratio - 0.8) / 1.5),
      c01(t.pulse4.z_swap / 4.2),
      c01(t.pulse5.step_corruption_nll_sensitivity / 0.9),
      c01(1.0 - Math.max(0, t.pulse6.bpb_s2_high_holonomy - 0.55) / 1.25),
    ];
  }

  function evalCyclic6(vec6, th) {
    const u = ((th % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
    const f = (u / (Math.PI * 2)) * 6;
    const i0 = Math.floor(f) % 6;
    const i1 = (i0 + 1) % 6;
    const t = f - Math.floor(f);
    const s = t * t * (3 - 2 * t);
    return lerp(vec6[i0], vec6[i1], s);
  }

  function interpSweep(arr, t) {
    if (!arr.length) return { d_off: 0, nll_ratio: 1 };
    if (t <= arr[0].t) return arr[0];
    if (t >= arr[arr.length - 1].t) return arr[arr.length - 1];
    for (let i = 0; i < arr.length - 1; i++) {
      if (t >= arr[i].t && t <= arr[i + 1].t) {
        const u = (t - arr[i].t) / Math.max(arr[i + 1].t - arr[i].t, 1e-6);
        return {
          d_off: arr[i].d_off + u * (arr[i + 1].d_off - arr[i].d_off),
          nll_ratio: arr[i].nll_ratio + u * (arr[i + 1].nll_ratio - arr[i].nll_ratio),
        };
      }
    }
    return arr[arr.length - 1];
  }

  function solveLinearSystem(A, b) {
    const d = b.length;
    const M = A.map(function (row, i) {
      return row.slice().concat([b[i]]);
    });
    for (let col = 0; col < d; col++) {
      let piv = col;
      for (let r = col + 1; r < d; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      }
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
      const diag = Math.max(Math.abs(M[col][col]), 1e-12) * (M[col][col] >= 0 ? 1 : -1);
      for (let r = col + 1; r < d; r++) {
        const fac = M[r][col] / diag;
        for (let c = col; c <= d; c++) {
          M[r][c] -= fac * M[col][c];
        }
      }
    }
    const x = new Array(d).fill(0);
    for (let i = d - 1; i >= 0; i--) {
      let s = M[i][d];
      for (let j = i + 1; j < d; j++) s -= M[i][j] * x[j];
      x[i] = s / M[i][i];
    }
    return x;
  }

  function computeExactSchurLeverageJS(kClones, ridgeAlpha, budgetOpt, keystoneSignalOpt) {
    const d = 8;
    const N = kClones + 5;
    const budget = budgetOpt !== undefined ? clamp(Math.round(budgetOpt), 4, Math.min(10, N)) : 6;
    const ksSig = keystoneSignalOpt !== undefined ? keystoneSignalOpt : 1.25;
    const V = [];
    const kinds = [];
    const attnScores = [];

    for (let i = 0; i < kClones; i++) {
      const jitter = 0.03 * Math.sin(i * 1.7 + 0.4);
      const row = [1.45, 0.55 + jitter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12];
      V.push(row);
      kinds.push("clone");
      attnScores.push(0.92 - 0.004 * (i % 5));
    }
    V.push([0.0, 0.0, ksSig, 0.0, 0.0, 0.0, 0.0, 0.0]);
    kinds.push("keystone");
    attnScores.push(0.38);

    for (let a = 0; a < 4; a++) {
      const row = new Array(d).fill(0);
      row[3 + a] = 0.95;
      V.push(row);
      kinds.push("anchor");
      attnScores.push(0.45 + 0.03 * a);
    }

    const q0 = new Array(N).fill(1.0 / Math.sqrt(N));
    const q1 = [];
    let norm1 = 0;
    for (let i = 0; i < N; i++) {
      const t = N > 1 ? -1.0 + (2.0 * i) / (N - 1) : 0;
      q1.push(t);
      norm1 += t * t;
    }
    norm1 = Math.sqrt(Math.max(norm1, 1e-12));
    for (let i = 0; i < N; i++) q1[i] /= norm1;

    const p0 = new Array(d).fill(0);
    const p1 = new Array(d).fill(0);
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < d; j++) {
        p0[j] += q0[i] * V[i][j];
        p1[j] += q1[i] * V[i][j];
      }
    }
    const Vp = V.map(function (row, i) {
      return row.map(function (val, j) {
        return val - q0[i] * p0[j] - q1[i] * p1[j];
      });
    });

    const G = Array.from({ length: d }, function () {
      return new Array(d).fill(0);
    });
    for (let i = 0; i < N; i++) {
      for (let a = 0; a < d; a++) {
        for (let b = 0; b < d; b++) {
          G[a][b] += Vp[i][a] * Vp[i][b];
        }
      }
    }
    let tr = 0;
    for (let a = 0; a < d; a++) tr += G[a][a];
    const lam = Math.max(ridgeAlpha * Math.max(N / d, 1.0), 0.1) * Math.max(tr / N, 1e-9);
    for (let a = 0; a < d; a++) G[a][a] += lam;

    const lev = Vp.map(function (v) {
      const sol = solveLinearSystem(G, v);
      let dot = 0;
      for (let a = 0; a < d; a++) dot += v[a] * sol[a];
      return Math.max(0, dot);
    });

    let cloneLevSum = 0;
    let cloneN = 0;
    let keyLev = 0;
    let anchorLevSum = 0;
    let anchorN = 0;
    for (let i = 0; i < N; i++) {
      if (kinds[i] === "clone") {
        cloneLevSum += lev[i];
        cloneN += 1;
      } else if (kinds[i] === "keystone") {
        keyLev = lev[i];
      } else {
        anchorLevSum += lev[i];
        anchorN += 1;
      }
    }
    const meanCloneLev = cloneLevSum / Math.max(cloneN, 1);
    const meanAnchorLev = anchorLevSum / Math.max(anchorN, 1);

    const idxs = Array.from({ length: N }, function (_, i) { return i; });
    const top1D = idxs.slice().sort(function (a, b) { return attnScores[b] - attnScores[a]; }).slice(0, budget);
    const topSchur = idxs.slice().sort(function (a, b) { return lev[b] - lev[a]; }).slice(0, budget);

    return {
      N: N,
      budget: budget,
      ksSig: ksSig,
      kinds: kinds,
      attnScores: attnScores,
      lev: lev,
      meanCloneLev: meanCloneLev,
      meanAnchorLev: meanAnchorLev,
      keyLev: keyLev,
      ratio: keyLev / Math.max(meanCloneLev, 1e-12),
      top1D: top1D,
      topSchur: topSchur,
      keystoneKept1D: top1D.some(function (i) { return kinds[i] === "keystone"; }),
      keystoneKeptSchur: topSchur.some(function (i) { return kinds[i] === "keystone"; }),
    };
  }

  // All 9 Live Laptop Brain-Scan Setups Registry (for Chapter 1 / View 04 & View 05 custom matchups)
  const LIVE_M4_REGIMES = (function () {
    const b1 = B.ch1.track_b1;
    const b2 = B.ch1.track_b2;
    return [
      { id: "none", label: "Qwen3 Full Strength (Standard 4-bit)", tomo: b1.tomograms["none"], holdout: b1.holdout["none"] },
      { id: "granite_intact", label: "Granite Hybrid (36 Fast-Stream + 4 Lookback)", tomo: b2.sparse_hybrid_mamba2_attn, holdout: null },
      { id: "iso-2p5-so4-midtrunk", label: "Same-Size 2.5-bit: Smart Shrink (Protects Middle)", tomo: b1.tomograms["iso-2p5-so4-midtrunk"], holdout: b1.holdout["iso-2p5-so4-midtrunk"] },
      { id: "iso-2p5-so4-edge", label: "Same-Size 2.5-bit: Edge-Only Shrink", tomo: b1.tomograms["iso-2p5-so4-edge"], holdout: b1.holdout["iso-2p5-so4-edge"] },
      { id: "iso-2p5-naive-norotor", label: "Same-Size 2.5-bit: Careless Shrink (No Balancing)", tomo: b1.tomograms["iso-2p5-naive-norotor"], holdout: b1.holdout["iso-2p5-naive-norotor"] },
      { id: "kv-4bit-so4", label: "Shrunk Working Memory: Spike-Balanced (4-bit)", tomo: b1.tomograms["kv-4bit-so4"], holdout: b1.holdout["kv-4bit-so4"] },
      { id: "kv-4bit-norotor", label: "Shrunk Working Memory: Unbalanced (4-bit)", tomo: b1.tomograms["kv-4bit-norotor"], holdout: b1.holdout["kv-4bit-norotor"] },
      { id: "qwen_clamp", label: "Qwen3 with Short Memory Window (32 Words)", tomo: b2.pure_transformer_clamp_mid_window, holdout: null },
      { id: "granite_clamp", label: "Granite Hybrid with Short Memory Window (32 Words)", tomo: b2.sparse_hybrid_clamp_mid_window, holdout: null },
    ];
  })();
  const LIVE_M4_BY_ID = {};
  LIVE_M4_REGIMES.forEach(function (r) { LIVE_M4_BY_ID[r.id] = r; });

  function getDuelSpec(duelKey, customAId, customBId) {
    const b1 = B.ch1.track_b1;
    const b2 = B.ch1.track_b2;
    if (duelKey === "custom") {
      const rA = LIVE_M4_BY_ID[customAId] || LIVE_M4_REGIMES[2];
      const rB = LIVE_M4_BY_ID[customBId] || LIVE_M4_REGIMES[4];
      const tA = rA.tomo;
      const tB = rB.tomo;
      return {
        tomoA: tA,
        tomoB: tB,
        labelA: rA.label,
        labelB: rB.label,
        cmpBars: [
          { k: "Middle Width Health", a: tA.pulse1.trunk_health_score * 100, b: tB.pulse1.trunk_health_score * 100, max: 100, unit: "%" },
          { k: "Step-Order Score", a: Math.max(0, tA.pulse4.z_swap), b: Math.max(0, tB.pulse4.z_swap), max: 5.0, unit: "" },
          { k: "Broken-Step Catch", a: tA.pulse5.step_corruption_nll_sensitivity, b: tB.pulse5.step_corruption_nll_sensitivity, max: 0.95, unit: "" },
          { k: "Overall Brain Score", a: tA.composite.overall_health_index * 100, b: tB.composite.overall_health_index * 100, max: 100, unit: "%" },
        ],
        metrics: [
          { label: "AI A Score / Scan Time", value: (tA.composite.overall_health_index * 100).toFixed(1) + "% · " + tA.telemetry.active_scan_elapsed_s.toFixed(1) + " sec", tone: "" },
          { label: "AI B Score / Scan Time", value: (tB.composite.overall_health_index * 100).toFixed(1) + "% · " + tB.telemetry.active_scan_elapsed_s.toFixed(1) + " sec", tone: "amber" },
          { label: "Broken-Step Reaction (A vs B)", value: "+" + tA.pulse5.step_corruption_nll_sensitivity.toFixed(2) + " vs +" + tB.pulse5.step_corruption_nll_sensitivity.toFixed(2), tone: "emerald" },
          { label: "Laptop Memory Used (A / B)", value: tA.telemetry.peak_metal_gib.toFixed(2) + " / " + tB.telemetry.peak_metal_gib.toFixed(2) + " GB", tone: "magenta" },
        ],
        readoutText: "Custom comparison: " + rA.label + " vs. " + rB.label,
      };
    }
    if (duelKey === "iso_2p5") {
      const tomoA = b1.tomograms["iso-2p5-so4-midtrunk"];
      const tomoB = b1.tomograms["iso-2p5-naive-norotor"];
      const hoA = b1.holdout["iso-2p5-so4-midtrunk"];
      const hoB = b1.holdout["iso-2p5-naive-norotor"];
      const duelG = b1.mcnemar_duels.so4_midtrunk_vs_naive_greedy;
      return {
        tomoA: tomoA,
        tomoB: tomoB,
        labelA: "Smart Shrink (Same Size, Middle Protected)",
        labelB: "Careless Shrink (Same Size, Unbalanced)",
        cmpBars: [
          { k: "Filler-Word Error (Lower=Better)", a: tomoA.pulse6.bpb_s0_boilerplate, b: tomoB.pulse6.bpb_s0_boilerplate, max: 2.8, unit: "" },
          { k: "Broken-Step Catch", a: tomoA.pulse5.step_corruption_nll_sensitivity, b: tomoB.pulse5.step_corruption_nll_sensitivity, max: 0.75, unit: "" },
          { k: "Long-Clue Memory", a: tomoA.pulse6.delta_nll_long_ctx, b: tomoB.pulse6.delta_nll_long_ctx, max: 4.5, unit: "" },
          { k: "Real Puzzle Score", a: (hoA.greedy_accuracy || 0) * 100, b: (hoB.greedy_accuracy || 0) * 100, max: 30, unit: "%" },
        ],
        metrics: [
          { label: "File Size Difference", value: b1.iso_byte_parity_bytes.exact_byte_delta + " bytes (exact tie)", tone: "emerald" },
          { label: "Laptop Memory Used", value: tomoA.telemetry.peak_metal_gib.toFixed(2) + " GB peak", tone: "" },
          { label: "Real Multi-Step Puzzles", value: fmtPct(hoA.greedy_accuracy) + " vs " + fmtPct(hoB.greedy_accuracy) + " (+" + duelG.delta_pp.toFixed(1) + " pts)", tone: "amber" },
          { label: "Full Brain-Scan Time", value: tomoA.telemetry.active_scan_elapsed_s.toFixed(1) + " sec (no typing needed)", tone: "magenta" },
        ],
        readoutText: "Flat-chart trap: Careless Shrink looks better on filler words yet fails 7x worse on real puzzles (3.0% vs 21.1%)",
      };
    }
    if (duelKey === "kv_4bit") {
      const tomoA = b1.tomograms["kv-4bit-so4"];
      const tomoB = b1.tomograms["kv-4bit-norotor"];
      const hoA = b1.holdout["kv-4bit-so4"];
      const hoB = b1.holdout["kv-4bit-norotor"];
      return {
        tomoA: tomoA,
        tomoB: tomoB,
        labelA: "4-Bit Working Memory (Spike-Balanced)",
        labelB: "4-Bit Working Memory (Unbalanced)",
        cmpBars: [
          { k: "Step-Order Score", a: tomoA.pulse4.z_swap, b: tomoB.pulse4.z_swap, max: 4.5, unit: "" },
          { k: "Hard-Puzzle Error (Lower=Better)", a: tomoA.pulse6.bpb_s2_high_holonomy, b: tomoB.pulse6.bpb_s2_high_holonomy, max: 1.0, unit: "" },
          { k: "New Puzzle Accuracy", a: hoA.choice_accuracy * 100, b: hoB.choice_accuracy * 100, max: 100, unit: "%" },
          { k: "Overall Brain Score", a: tomoA.composite.overall_health_index * 100, b: tomoB.composite.overall_health_index * 100, max: 100, unit: "%" },
        ],
        metrics: [
          { label: "Memory Spike Peak Cut", value: tomoA.pulse3.crest_factor_raw.toFixed(2) + " -> " + tomoA.pulse3.crest_factor_so4.toFixed(2), tone: "" },
          { label: "Memory Rounding Error Cut", value: "-" + tomoA.pulse3.simulated_quant_mse_reduction_pct.toFixed(1) + "%", tone: "emerald" },
          { label: "Step-Order Score Rescue", value: tomoB.pulse4.z_swap.toFixed(2) + " -> " + tomoA.pulse4.z_swap.toFixed(2), tone: "amber" },
          { label: "Puzzle Accuracy Kept", value: fmtPct(hoB.choice_accuracy) + " -> " + fmtPct(hoA.choice_accuracy), tone: "magenta" },
        ],
        readoutText: "Balancing memory spikes fixes step-order confusion and keeps 97.2% puzzle accuracy (vs 71.4% unbalanced)",
      };
    }
    if (duelKey === "cross_sub") {
      const tomoA = b2.pure_transformer;
      const tomoB = b2.sparse_hybrid_mamba2_attn;
      return {
        tomoA: tomoA,
        tomoB: tomoB,
        labelA: "Qwen3 (36 Full-Lookback Layers)",
        labelB: "Granite Hybrid (36 Fast-Stream + 4 Lookback)",
        cmpBars: [
          { k: "Clue-Protection Ratio", a: tomoA.pulse3.unique_vs_clone_leverage_ratio, b: tomoB.pulse3.unique_vs_clone_leverage_ratio, max: 2.6, unit: "x" },
          { k: "Step-Order Score", a: tomoA.pulse4.z_swap, b: tomoB.pulse4.z_swap, max: 5.0, unit: "" },
          { k: "Broken-Step Catch", a: tomoA.pulse5.step_corruption_nll_sensitivity, b: tomoB.pulse5.step_corruption_nll_sensitivity, max: 1.0, unit: "" },
          { k: "Long-Clue Memory", a: tomoA.pulse6.delta_nll_long_ctx, b: tomoB.pulse6.delta_nll_long_ctx, max: 4.2, unit: "" },
        ],
        metrics: [
          { label: "Qwen3 Scan / Memory", value: tomoA.telemetry.active_scan_elapsed_s.toFixed(1) + "s · " + tomoA.telemetry.peak_metal_gib.toFixed(2) + " GB", tone: "" },
          { label: "Granite Hybrid Scan / Mem", value: tomoB.telemetry.active_scan_elapsed_s.toFixed(1) + "s · " + tomoB.telemetry.peak_metal_gib.toFixed(2) + " GB", tone: "magenta" },
          { label: "4 Lookback Layers Fix Order", value: "+" + tomoB.pulse4.z_swap.toFixed(2) + " (vs Pure Fast-Stream -1.39)", tone: "emerald" },
          { label: "Faster Than Standard Tests", value: b1.latency_and_speedup.speedup_vs_400x256_pure_decode_x + "x faster than full Q&A", tone: "amber" },
        ],
        readoutText: "Just 4 full-lookback layers in Granite Hybrid rescue step-order memory; both AIs scan in under 30 seconds",
      };
    }
    if (duelKey === "clamp_sub") {
      const tomoA = b2.pure_transformer_clamp_mid_window;
      const tomoB = b2.sparse_hybrid_clamp_mid_window;
      const qBase = b2.pure_transformer;
      const gBase = b2.sparse_hybrid_mamba2_attn;
      const qDrop = tomoA.pulse6.bpb_s2_high_holonomy - qBase.pulse6.bpb_s2_high_holonomy;
      const gDrop = tomoB.pulse6.bpb_s2_high_holonomy - gBase.pulse6.bpb_s2_high_holonomy;
      return {
        tomoA: tomoA,
        tomoB: tomoB,
        labelA: "Qwen3 (Short 32-Word Middle Window)",
        labelB: "Granite Hybrid (Short 32-Word Middle Window)",
        cmpBars: [
          { k: "Filler-Word Error", a: tomoA.pulse6.bpb_s0_boilerplate, b: tomoB.pulse6.bpb_s0_boilerplate, max: 1.6, unit: "" },
          { k: "Hard-Puzzle Error", a: tomoA.pulse6.bpb_s2_high_holonomy, b: tomoB.pulse6.bpb_s2_high_holonomy, max: 1.7, unit: "" },
          { k: "Long-Clue Memory Kept", a: tomoA.pulse6.delta_nll_long_ctx, b: tomoB.pulse6.delta_nll_long_ctx, max: 4.0, unit: "" },
          { k: "Step-Order Score", a: tomoA.pulse4.z_swap, b: tomoB.pulse4.z_swap, max: 4.5, unit: "" },
        ],
        metrics: [
          { label: "Qwen3 Hard-Task Damage", value: "+" + qDrop.toFixed(3) + " error (" + friendlyStatus(tomoA.composite.primary_status) + ")", tone: "rose" },
          { label: "Granite Hybrid Damage", value: "+" + gDrop.toFixed(3) + " error (" + friendlyStatus(tomoB.composite.primary_status) + ")", tone: "amber" },
          { label: "Granite Memory Kept", value: fmtPct(tomoB.pulse6.delta_nll_long_ctx / gBase.pulse6.delta_nll_long_ctx), tone: "emerald" },
          { label: "Qwen3 Memory Kept", value: fmtPct(tomoA.pulse6.delta_nll_long_ctx / qBase.pulse6.delta_nll_long_ctx), tone: "" },
        ],
        readoutText: "Granite Hybrid's 36 fast-stream layers ride right past the short-memory squeeze, cutting hard-task damage by 39%",
      };
    }
    const tomoA = b2.pure_transformer;
    const tomoB = b1.tomograms["iso-2p5-naive-norotor"];
    const gtq = B.ch1.m4pro_gt_quant;
    const l3 = B.ch1.w10_1_l3_berry;
    const v13s = B.ch1.mlx_gtkv_v1_3_so4;
    return {
      tomoA: tomoA,
      tomoB: tomoB,
      labelA: "Balanced & Protected AI Setups",
      labelB: "Unbalanced / Flat-Chart Traps",
      cmpBars: [
        { k: "Step-Order Score", a: Math.max(0, l3.attn_qg_z_swap), b: Math.max(0, l3.mamba_qm_z_swap), max: 4.5, unit: "" },
        { k: "3-Bit Math Gain", a: gtq.gt3_vs_obs3_gsm8k_pp, b: 0, max: 35, unit: " pts" },
        { k: "16K Memory Drift (Lower=Better)", a: v13s.kl16k_so4_parity, b: v13s.kl16k_norotor_parity, max: 1.1, unit: "" },
        { k: "Memory Spike Peak", a: v13s.l0_k_crest_so4, b: v13s.l0_k_crest_raw, max: 7.0, unit: "" },
      ],
      metrics: [
        { label: "Granite 3-Bit Math Gain", value: "+" + gtq.gt3_vs_obs3_gsm8k_pp.toFixed(1) + " pts (exact same file size)", tone: "emerald" },
        { label: "16K Memory Drift Cut", value: v13s.kl_drop_factor_x.toFixed(1) + "x smaller (" + v13s.kl16k_norotor_parity + " -> " + v13s.kl16k_so4_parity + ")", tone: "" },
        { label: "Lookback vs Fast-Stream Order", value: "Lookback +" + l3.attn_qg_z_swap.toFixed(2) + " vs Fast-Stream " + l3.mamba_qm_z_swap.toFixed(2), tone: "amber" },
        { label: "Memory Rounding Error Cut", value: "-" + v13s.l0_k_mse_reduction_pct.toFixed(1) + "%", tone: "magenta" },
      ],
      readoutText: "Saved lab matchups confirm flat-chart traps across shrunk AI weights, long working memory, and brain designs",
    };
  }

  // =========================================================================
  // High-Throughput Typed Float32 Geometry Builder (Zero GC Churn)
  // =========================================================================
  function GrowFloat32(initialFloats) {
    this.buf = new Float32Array(initialFloats || 4096);
    this.len = 0;
  }
  GrowFloat32.prototype.reset = function () {
    this.len = 0;
  };
  GrowFloat32.prototype.ensure = function (extra) {
    const need = this.len + extra;
    if (need <= this.buf.length) return;
    let cap = this.buf.length * 2;
    while (cap < need) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  };
  GrowFloat32.prototype.sub = function () {
    return this.buf.subarray(0, this.len);
  };

  // Exact Regular Icosahedron Topology (12 vertices, 20 faces, 30 edges)
  const ICO_PHI = (1 + Math.sqrt(5)) * 0.5;
  const ICO_NORM = Math.hypot(1, ICO_PHI);
  const ICO_VERTS = [
    [-1, ICO_PHI, 0],
    [1, ICO_PHI, 0],
    [-1, -ICO_PHI, 0],
    [1, -ICO_PHI, 0],
    [0, -1, ICO_PHI],
    [0, 1, ICO_PHI],
    [0, -1, -ICO_PHI],
    [0, 1, -ICO_PHI],
    [ICO_PHI, 0, -1],
    [ICO_PHI, 0, 1],
    [-ICO_PHI, 0, -1],
    [-ICO_PHI, 0, 1],
  ].map(function (v) {
    const x0 = v[0] / ICO_NORM;
    const y0 = v[1] / ICO_NORM;
    const z0 = v[2] / ICO_NORM;
    const ang = Math.atan2(1, ICO_PHI);
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    return [x0 * c + y0 * s, -x0 * s + y0 * c, z0];
  });
  const ICO_FACES = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  const ICO_EDGES = (function () {
    const seen = {};
    const out = [];
    for (const f of ICO_FACES) {
      for (let k = 0; k < 3; k++) {
        const a = f[k];
        const b = f[(k + 1) % 3];
        const key = a < b ? a + "_" + b : b + "_" + a;
        if (!seen[key]) {
          seen[key] = true;
          out.push([a, b]);
        }
      }
    }
    return out;
  })();

  function GeoBuilder(maximalPrealloc) {
    this.tris = new GrowFloat32(maximalPrealloc ? 16384 : 4096);
    this.refLines = new GrowFloat32(maximalPrealloc ? 16384 : 4096);
    this.glowLines = new GrowFloat32(maximalPrealloc ? 131072 : 32768);
    this.points = new GrowFloat32(maximalPrealloc ? 720000 : 196608);
  }
  GeoBuilder.prototype.clear = function () {
    this.tris.reset();
    this.refLines.reset();
    this.glowLines.reset();
    this.points.reset();
  };
  GeoBuilder.prototype.addPoint = function (x, y, z, r, g, b, a, size) {
    const p = this.points;
    p.ensure(8);
    const o = p.len;
    const d = p.buf;
    d[o] = x;
    d[o + 1] = y;
    d[o + 2] = z;
    d[o + 3] = r;
    d[o + 4] = g;
    d[o + 5] = b;
    d[o + 6] = a;
    d[o + 7] = size;
    p.len = o + 8;
  };
  GeoBuilder.prototype.addStar = function (x, y, z, r, g, b, size, auraAlpha) {
    this.addPoint(x, y, z, r * 1.4, g * 1.4, b * 1.4, 0.95, size);
    this.addPoint(x, y, z, r, g, b, auraAlpha === undefined ? 0.34 : auraAlpha, size * 2.5);
  };
  GeoBuilder.prototype.addRefLine = function (x0, y0, z0, x1, y1, z1, r, g, b, a) {
    const l = this.refLines;
    l.ensure(14);
    const o = l.len;
    const d = l.buf;
    d[o] = x0; d[o + 1] = y0; d[o + 2] = z0; d[o + 3] = r; d[o + 4] = g; d[o + 5] = b; d[o + 6] = a;
    d[o + 7] = x1; d[o + 8] = y1; d[o + 9] = z1; d[o + 10] = r; d[o + 11] = g; d[o + 12] = b; d[o + 13] = a;
    l.len = o + 14;
  };
  GeoBuilder.prototype.addGlowLine = function (x0, y0, z0, x1, y1, z1, r, g, b, a) {
    const l = this.glowLines;
    l.ensure(14);
    const o = l.len;
    const d = l.buf;
    d[o] = x0; d[o + 1] = y0; d[o + 2] = z0; d[o + 3] = r; d[o + 4] = g; d[o + 5] = b; d[o + 6] = a;
    d[o + 7] = x1; d[o + 8] = y1; d[o + 9] = z1; d[o + 10] = r; d[o + 11] = g; d[o + 12] = b; d[o + 13] = a;
    l.len = o + 14;
  };
  GeoBuilder.prototype.addGlowLineGrad = function (x0, y0, z0, r0, g0, b0, a0, x1, y1, z1, r1, g1, b1, a1) {
    const l = this.glowLines;
    l.ensure(14);
    const o = l.len;
    const d = l.buf;
    d[o] = x0; d[o + 1] = y0; d[o + 2] = z0; d[o + 3] = r0; d[o + 4] = g0; d[o + 5] = b0; d[o + 6] = a0;
    d[o + 7] = x1; d[o + 8] = y1; d[o + 9] = z1; d[o + 10] = r1; d[o + 11] = g1; d[o + 12] = b1; d[o + 13] = a1;
    l.len = o + 14;
  };
  GeoBuilder.prototype.addBoldGlowLine = function (x0, y0, z0, x1, y1, z1, r, g, b, a, spread) {
    const sp = spread || 0.008;
    this.addGlowLine(x0, y0, z0, x1, y1, z1, r * 1.25, g * 1.25, b * 1.25, a);
    this.addGlowLine(x0, y0 + sp, z0, x1, y1 + sp, z1, r, g, b, a * 0.6);
    this.addGlowLine(x0, y0 - sp, z0, x1, y1 - sp, z1, r, g, b, a * 0.6);
    this.addGlowLine(x0 + sp, y0, z0, x1 + sp, y1, z1, r, g, b, a * 0.5);
  };
  GeoBuilder.prototype.addDashedLine = function (x0, y0, z0, x1, y1, z1, segs, r, g, b, a, isGlow) {
    for (let i = 0; i < segs; i += 2) {
      const t0 = i / segs;
      const t1 = Math.min(1, (i + 1.05) / segs);
      const ax = lerp(x0, x1, t0);
      const ay = lerp(y0, y1, t0);
      const az = lerp(z0, z1, t0);
      const bx = lerp(x0, x1, t1);
      const by = lerp(y0, y1, t1);
      const bz = lerp(z0, z1, t1);
      if (isGlow) this.addGlowLine(ax, ay, az, bx, by, bz, r, g, b, a);
      else this.addRefLine(ax, ay, az, bx, by, bz, r, g, b, a);
    }
  };
  GeoBuilder.prototype.addGlassTri = function (p0, p1, p2, r, g, b, a) {
    const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    const t = this.tris;
    t.ensure(30);
    const d = t.buf;
    let o = t.len;
    const pts = [p0, p1, p2];
    for (let k = 0; k < 3; k++) {
      d[o++] = pts[k][0]; d[o++] = pts[k][1]; d[o++] = pts[k][2];
      d[o++] = nx; d[o++] = ny; d[o++] = nz;
      d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    }
    t.len = o;
  };
  GeoBuilder.prototype.addGlassQuad = function (p0, p1, p2, p3, r, g, b, a) {
    this.addGlassTri(p0, p1, p2, r, g, b, a);
    this.addGlassTri(p0, p2, p3, r, g, b, a);
  };
  GeoBuilder.prototype.addCircle3D = function (cx, cy, cz, u, v, radius, segs, r, g, b, a, isGlow, boldSpread) {
    let px = 0, py = 0, pz = 0;
    for (let i = 0; i <= segs; i++) {
      const th = (i / segs) * Math.PI * 2;
      const ct = Math.cos(th) * radius;
      const st = Math.sin(th) * radius;
      const x = cx + u[0] * ct + v[0] * st;
      const y = cy + u[1] * ct + v[1] * st;
      const z = cz + u[2] * ct + v[2] * st;
      if (i > 0) {
        if (isGlow) {
          if (boldSpread) this.addBoldGlowLine(px, py, pz, x, y, z, r, g, b, a, boldSpread);
          else this.addGlowLine(px, py, pz, x, y, z, r, g, b, a);
        } else {
          this.addRefLine(px, py, pz, x, y, z, r, g, b, a);
        }
      }
      px = x; py = y; pz = z;
    }
  };
  GeoBuilder.prototype.addIcosahedron = function (cx, cy, cz, radius, glassCol, edgeCol, glowAlpha, rotY) {
    const cyr = Math.cos(rotY || 0);
    const syr = Math.sin(rotY || 0);
    const verts = ICO_VERTS.map(function (v) {
      const x = v[0] * cyr - v[2] * syr;
      const z = v[0] * syr + v[2] * cyr;
      return [cx + x * radius, cy + v[1] * radius, cz + z * radius];
    });
    if (glassCol && glassCol[3] > 0.005) {
      for (const f of ICO_FACES) {
        this.addGlassTri(verts[f[0]], verts[f[1]], verts[f[2]], glassCol[0], glassCol[1], glassCol[2], glassCol[3]);
      }
    }
    for (const e of ICO_EDGES) {
      const a = verts[e[0]];
      const b = verts[e[1]];
      this.addRefLine(a[0], a[1], a[2], b[0], b[1], b[2], edgeCol[0], edgeCol[1], edgeCol[2], edgeCol[3]);
      if (glowAlpha > 0) {
        this.addGlowLine(a[0], a[1], a[2], b[0], b[1], b[2], edgeCol[0] * 1.15, edgeCol[1] * 1.2, edgeCol[2] * 1.3, glowAlpha);
      }
    }
    return verts;
  };

  // =========================================================================
  // WebGL2 + GLSL ES 3.00 HDR Dual-Scale Bloom & Volumetric Engine (ManifoldGL)
  // =========================================================================
  const SHADERS = {
    glassVS:
      "#version 300 es\nprecision highp float;\n" +
      "layout(location=0) in vec3 aPos;\n" +
      "layout(location=1) in vec3 aNormal;\n" +
      "layout(location=2) in vec4 aColor;\n" +
      "uniform mat4 uMVP;\n" +
      "out vec3 vPos;\n" +
      "out vec3 vNormal;\n" +
      "out vec4 vColor;\n" +
      "void main(){\n" +
      "  vPos = aPos;\n" +
      "  vNormal = aNormal;\n" +
      "  vColor = aColor;\n" +
      "  gl_Position = uMVP * vec4(aPos, 1.0);\n" +
      "}\n",
    glassFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec3 vPos;\n" +
      "in vec3 vNormal;\n" +
      "in vec4 vColor;\n" +
      "uniform vec3 uCamPos;\n" +
      "out vec4 fragColor;\n" +
      "void main(){\n" +
      "  vec3 N = normalize(vNormal);\n" +
      "  vec3 V = normalize(uCamPos - vPos);\n" +
      "  float ndv = abs(dot(N, V));\n" +
      "  float fres = pow(1.0 - ndv, 2.25);\n" +
      "  float alpha = clamp(vColor.a * (0.24 + 1.15 * fres), 0.0, 0.92);\n" +
      "  vec3 col = vColor.rgb * (0.35 + 1.65 * fres);\n" +
      "  fragColor = vec4(col, alpha);\n" +
      "}\n",
    lineVS:
      "#version 300 es\nprecision highp float;\n" +
      "layout(location=0) in vec3 aPos;\n" +
      "layout(location=1) in vec4 aColor;\n" +
      "uniform mat4 uMVP;\n" +
      "uniform float uFogNear;\n" +
      "uniform float uFogFar;\n" +
      "out vec4 vColor;\n" +
      "out float vFog;\n" +
      "void main(){\n" +
      "  vec4 clip = uMVP * vec4(aPos, 1.0);\n" +
      "  gl_Position = clip;\n" +
      "  vColor = aColor;\n" +
      "  vFog = clamp(1.22 - (clip.w - uFogNear) / max(0.01, uFogFar - uFogNear), 0.24, 1.0);\n" +
      "}\n",
    lineFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec4 vColor;\n" +
      "in float vFog;\n" +
      "uniform float uAdditive;\n" +
      "out vec4 fragColor;\n" +
      "void main(){\n" +
      "  if (uAdditive > 0.5) {\n" +
      "    fragColor = vec4(vColor.rgb * vColor.a * vFog, 1.0);\n" +
      "  } else {\n" +
      "    fragColor = vec4(vColor.rgb, vColor.a * vFog);\n" +
      "  }\n" +
      "}\n",
    pointVS:
      "#version 300 es\nprecision highp float;\n" +
      "layout(location=0) in vec3 aPos;\n" +
      "layout(location=1) in vec4 aColor;\n" +
      "layout(location=2) in float aSize;\n" +
      "uniform mat4 uMVP;\n" +
      "uniform float uDpr;\n" +
      "uniform float uPointScale;\n" +
      "uniform float uFogNear;\n" +
      "uniform float uFogFar;\n" +
      "out vec4 vColor;\n" +
      "out float vFog;\n" +
      "void main(){\n" +
      "  vec4 clip = uMVP * vec4(aPos, 1.0);\n" +
      "  gl_Position = clip;\n" +
      "  float w = max(0.45, clip.w);\n" +
      "  gl_PointSize = clamp(aSize * uDpr * uPointScale / w, 1.15, 52.0);\n" +
      "  vColor = aColor;\n" +
      "  vFog = clamp(1.24 - (clip.w - uFogNear) / max(0.01, uFogFar - uFogNear), 0.18, 1.0);\n" +
      "}\n",
    pointFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec4 vColor;\n" +
      "in float vFog;\n" +
      "out vec4 fragColor;\n" +
      "void main(){\n" +
      "  vec2 uv = gl_PointCoord * 2.0 - 1.0;\n" +
      "  float r2 = dot(uv, uv);\n" +
      "  if (r2 > 1.0) discard;\n" +
      "  float core = exp(-9.2 * r2);\n" +
      "  float aura = 0.54 * exp(-2.35 * r2);\n" +
      "  float w = vColor.a * vFog;\n" +
      "  vec3 col = vColor.rgb * (core * 0.96 + aura) * w + vec3(core * 0.32 * w);\n" +
      "  fragColor = vec4(col, 1.0);\n" +
      "}\n",
    quadVS:
      "#version 300 es\nprecision highp float;\n" +
      "out vec2 vUv;\n" +
      "void main(){\n" +
      "  float x = float((gl_VertexID & 1) << 2) - 1.0;\n" +
      "  float y = float((gl_VertexID & 2) << 1) - 1.0;\n" +
      "  vUv = vec2(x * 0.5 + 0.5, y * 0.5 + 0.5);\n" +
      "  gl_Position = vec4(x, y, 0.0, 1.0);\n" +
      "}\n",
    brightFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec2 vUv;\n" +
      "uniform sampler2D uScene;\n" +
      "uniform float uThreshold;\n" +
      "uniform float uKnee;\n" +
      "out vec4 fragColor;\n" +
      "void main(){\n" +
      "  vec3 c = texture(uScene, vUv).rgb;\n" +
      "  float peak = max(c.r, max(c.g, c.b));\n" +
      "  float soft = clamp(peak - uThreshold + uKnee, 0.0, 2.0 * uKnee);\n" +
      "  soft = (soft * soft) / max(4.0 * uKnee, 1e-4);\n" +
      "  float contrib = max(soft, peak - uThreshold) / max(peak, 1e-4);\n" +
      "  fragColor = vec4(c * contrib, 1.0);\n" +
      "}\n",
    blurFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec2 vUv;\n" +
      "uniform sampler2D uTex;\n" +
      "uniform vec2 uStep;\n" +
      "out vec4 fragColor;\n" +
      "void main(){\n" +
      "  vec3 s = texture(uTex, vUv).rgb * 0.227027;\n" +
      "  s += (texture(uTex, vUv + uStep * 1.0).rgb + texture(uTex, vUv - uStep * 1.0).rgb) * 0.1945946;\n" +
      "  s += (texture(uTex, vUv + uStep * 2.0).rgb + texture(uTex, vUv - uStep * 2.0).rgb) * 0.1216216;\n" +
      "  s += (texture(uTex, vUv + uStep * 3.0).rgb + texture(uTex, vUv - uStep * 3.0).rgb) * 0.054054;\n" +
      "  s += (texture(uTex, vUv + uStep * 4.0).rgb + texture(uTex, vUv - uStep * 4.0).rgb) * 0.016216;\n" +
      "  fragColor = vec4(s, 1.0);\n" +
      "}\n",
    compositeFS:
      "#version 300 es\nprecision highp float;\n" +
      "in vec2 vUv;\n" +
      "uniform sampler2D uScene;\n" +
      "uniform sampler2D uBloomTight;\n" +
      "uniform sampler2D uBloomWide;\n" +
      "uniform float uTight;\n" +
      "uniform float uWide;\n" +
      "uniform float uExposure;\n" +
      "uniform float uVignette;\n" +
      "out vec4 fragColor;\n" +
      "vec3 aces(vec3 x){\n" +
      "  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);\n" +
      "}\n" +
      "void main(){\n" +
      "  vec3 hdr = texture(uScene, vUv).rgb;\n" +
      "  hdr += texture(uBloomTight, vUv).rgb * uTight;\n" +
      "  hdr += texture(uBloomWide, vUv).rgb * uWide;\n" +
      "  vec2 d = vUv * 2.0 - 1.0;\n" +
      "  hdr *= (1.0 - uVignette * dot(d, d));\n" +
      "  vec3 mapped = aces(max(hdr * uExposure, vec3(0.0)));\n" +
      "  fragColor = vec4(pow(mapped, vec3(1.0 / 2.2)), 1.0);\n" +
      "}\n",
  };

  const ALL_GL_INSTANCES = [];
  window.__MANIFOLD_GL_INSTANCES__ = ALL_GL_INSTANCES;
  let essayPaused = false;
  window.__SET_ESSAY_GL_PAUSED__ = function (p) {
    essayPaused = Boolean(p);
  };
  let glObserver = null;

  function createShader(gl, type, src, errLog) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(sh) || "Shader compile error";
      errLog.push(msg);
      console.error("ManifoldGL shader error:", msg);
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc, errLog) {
    const vs = createShader(gl, gl.VERTEX_SHADER, vsSrc, errLog);
    const fs = createShader(gl, gl.FRAGMENT_SHADER, fsSrc, errLog);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const msg = gl.getProgramInfoLog(prog) || "Program link error";
      errLog.push(msg);
      console.error("ManifoldGL link error:", msg);
      gl.deleteProgram(prog);
      return null;
    }
    return prog;
  }

  function createRenderTarget(gl, w, h, useFloat, withDepth) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const internalFmt = useFloat ? gl.RGBA16F : gl.RGBA8;
    const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    let depthRb = null;
    if (withDepth) {
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
    }

    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return { fbo: fbo, tex: tex, depthRb: depthRb, w: w, h: h, ok: ok };
  }

  function destroyRenderTarget(gl, rt) {
    if (!rt) return;
    if (rt.fbo) gl.deleteFramebuffer(rt.fbo);
    if (rt.tex) gl.deleteTexture(rt.tex);
    if (rt.depthRb) gl.deleteRenderbuffer(rt.depthRb);
  }

  // Crisp Hi-DPI HUD Overlay Drawing Helpers (with Safe-Viewport Clamping & 3D Probe Reticles)
  const HUD = {
    getSafeRect: function (ctx) {
      const cw = ctx.canvas._cssW || 540;
      const ch = ctx.canvas._cssH || 380;
      return ctx.canvas._safeRect || { left: 8, right: cw - 8, top: 6, bottom: ch - 6 };
    },
    fitText: function (ctx, text, maxW) {
      if (!maxW || ctx.measureText(text).width <= maxW) return text;
      let s = text;
      while (s.length > 4 && ctx.measureText(s + "…").width > maxW) {
        s = s.slice(0, -1);
      }
      return s + "…";
    },
    pill: function (ctx, x, y, text, opts) {
      const o = opts || {};
      const font = o.font || "600 11.5px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif";
      ctx.font = font;
      const sr = HUD.getSafeRect(ctx);
      const safeW = Math.max(80, sr.right - sr.left);
      const padX = o.padX || 7;
      const h = o.height || 21;
      const dotW = o.dot ? 10 : 0;
      const maxTxtW = o.maxW ? o.maxW - padX * 2 - dotW : safeW - padX * 2 - dotW;
      const label = HUD.fitText(ctx, text, Math.max(24, maxTxtW));
      const m = ctx.measureText(label);
      const w = m.width + padX * 2 + dotW;
      let rx = x;
      if (o.align === "center") rx = x - w * 0.5;
      else if (o.align === "right") rx = x - w;
      const ry = y - h * 0.5;

      rx = clamp(rx, sr.left, Math.max(sr.left, sr.right - w));
      const clampedRy = clamp(ry, sr.top, Math.max(sr.top, sr.bottom - h));

      ctx.save();
      ctx.fillStyle = o.bg || "rgba(5, 7, 13, 0.86)";
      ctx.strokeStyle = o.border || "rgba(148, 163, 184, 0.34)";
      ctx.lineWidth = 1;
      const rad = 5;
      ctx.beginPath();
      ctx.moveTo(rx + rad, clampedRy);
      ctx.lineTo(rx + w - rad, clampedRy);
      ctx.quadraticCurveTo(rx + w, clampedRy, rx + w, clampedRy + rad);
      ctx.lineTo(rx + w, clampedRy + h - rad);
      ctx.quadraticCurveTo(rx + w, clampedRy + h, rx + w - rad, clampedRy + h);
      ctx.lineTo(rx + rad, clampedRy + h);
      ctx.quadraticCurveTo(rx, clampedRy + h, rx, clampedRy + h - rad);
      ctx.lineTo(rx, clampedRy + rad);
      ctx.quadraticCurveTo(rx, clampedRy, rx + rad, clampedRy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (o.dot) {
        ctx.fillStyle = o.dot;
        ctx.beginPath();
        ctx.arc(rx + padX + 3, clampedRy + h * 0.5, 3.1, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = o.color || "#f1f5f9";
      ctx.textBaseline = "middle";
      ctx.fillText(label, rx + padX + dotW, clampedRy + h * 0.5 + 0.5);
      ctx.restore();
      return { x: rx, y: clampedRy, w: w, h: h };
    },
    title: function (ctx, titleText, subText, opts) {
      const o = opts || {};
      const sr = HUD.getSafeRect(ctx);
      const safeW = Math.max(100, sr.right - sr.left);
      const hasActions = Boolean(ctx.canvas && ctx.canvas.parentElement && ctx.canvas.parentElement.querySelector(".gl-stage-actions"));
      const topRightReserve = o.reserveTopRight !== undefined ? o.reserveTopRight : (hasActions ? 176 : 0);
      HUD.pill(ctx, sr.left + 2, sr.top + 12, titleText, {
        font: "700 11.8px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
        bg: "rgba(5, 7, 13, 0.88)",
        border: "rgba(56, 189, 248, 0.30)",
        color: "#f1f5f9",
        height: 23,
        maxW: o.maxTitleW ? Math.min(o.maxTitleW, safeW - topRightReserve) : safeW - topRightReserve,
      });
      if (subText) {
        HUD.pill(ctx, sr.left + 2, sr.bottom - 11, subText, {
          font: "600 10.8px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
          bg: "rgba(5, 7, 13, 0.86)",
          border: "rgba(148, 163, 184, 0.24)",
          color: "#cbd5e1",
          height: 20,
          maxW: o.maxSubW ? Math.min(o.maxSubW, safeW - 68) : safeW - 68,
        });
      }
    },
    orbitHint: function (ctx, label) {
      const sr = HUD.getSafeRect(ctx);
      ctx.save();
      ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif";
      const txt = label || "Drag 3D";
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = "rgba(5, 7, 13, 0.82)";
      ctx.fillRect(sr.right - tw - 10, sr.bottom - 19, tw + 10, 18);
      ctx.fillStyle = "#9fb0c7";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, sr.right - tw - 5, sr.bottom - 10);
      ctx.restore();
    },
    probeReticle: function (ctx, pt, probe, isPinned, pulsePhase) {
      if (!pt || !pt.visible || !probe) return;
      const sr = HUD.getSafeRect(ctx);
      const col = isPinned ? COLORS.amber : probe.color || COLORS.cyan;
      const x = pt.x;
      const y = pt.y;
      const pulse = 1.0 + 0.10 * Math.sin(pulsePhase || 0);

      ctx.save();
      // Subtle glow halo
      const grad = ctx.createRadialGradient(x, y, 2, x, y, 22 * pulse);
      grad.addColorStop(0, col + "55");
      grad.addColorStop(1, col + "00");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, 22 * pulse, 0, Math.PI * 2);
      ctx.fill();

      // Outer dashed precision reticle ring
      ctx.strokeStyle = col;
      ctx.lineWidth = isPinned ? 1.8 : 1.35;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(x, y, 14.5 * pulse, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Inner solid ring + 4 cardinal ticks
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(x, y, 6.2, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4;
      const r0 = 9.5;
      const r1 = 18.5;
      ctx.beginPath();
      ctx.moveTo(x - r1, y); ctx.lineTo(x - r0, y);
      ctx.moveTo(x + r0, y); ctx.lineTo(x + r1, y);
      ctx.moveTo(x, y - r1); ctx.lineTo(x, y - r0);
      ctx.moveTo(x, y + r0); ctx.lineTo(x, y + r1);
      ctx.stroke();

      // Center jewel
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x, y, 2.3, 0, Math.PI * 2);
      ctx.fill();

      // Callout leader line & badge
      const goLeft = x > (sr.left + sr.right) * 0.52;
      const lx = goLeft ? x - 24 : x + 24;
      const ly = y < sr.top + 84 ? y + 36 : y - 40;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x + (goLeft ? -11 : 11), y + (ly > y ? 9 : -9));
      ctx.lineTo(lx, ly);
      ctx.stroke();

      const tag = (isPinned ? "[SELECTED] " : "") + probe.label + (probe.badge ? " · " + probe.badge : "");
      HUD.pill(ctx, lx, ly, tag, {
        align: goLeft ? "right" : "left",
        dot: col,
        height: 22,
        font: "700 10.8px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
        bg: "rgba(5, 8, 16, 0.94)",
        border: col,
        color: "#f8fafc",
        maxW: Math.min(242, (sr.right - sr.left) * 0.48),
      });
      ctx.restore();
    },

    // Monotone-chain 2D convex hull for screen-space multi-point selection boundary
    convexHull2D: function (pts) {
      if (!pts || pts.length <= 2) return pts ? pts.slice() : [];
      const sorted = pts.slice().sort(function (a, b) {
        return a.x === b.x ? a.y - b.y : a.x - b.x;
      });
      function cross(o, a, b) {
        return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
      }
      const lower = [];
      for (let i = 0; i < sorted.length; i++) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], sorted[i]) <= 0) {
          lower.pop();
        }
        lower.push(sorted[i]);
      }
      const upper = [];
      for (let i = sorted.length - 1; i >= 0; i--) {
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], sorted[i]) <= 0) {
          upper.pop();
        }
        upper.push(sorted[i]);
      }
      lower.pop();
      upper.pop();
      return lower.concat(upper);
    },

    // Glowing multi-point collection rings + padded 2D convex hull & summary tag
    multiSelectCluster: function (ctx, screenItems, totalCount, pulsePhase) {
      if (!screenItems || screenItems.length === 0) return;
      const sr = HUD.getSafeRect(ctx);
      const pulse = 1.0 + 0.08 * Math.sin(pulsePhase || 0);
      ctx.save();

      // Draw translucent padded convex hull for 2 <= visible <= 260 points
      if (screenItems.length >= 2 && screenItems.length <= 260) {
        const rawPts = screenItems.map(function (it) { return { x: it.pt.x, y: it.pt.y }; });
        let cx = 0, cy = 0;
        for (let i = 0; i < rawPts.length; i++) {
          cx += rawPts[i].x;
          cy += rawPts[i].y;
        }
        cx /= rawPts.length;
        cy /= rawPts.length;

        const hull = HUD.convexHull2D(rawPts);
        if (hull.length >= 3) {
          const pad = 16;
          ctx.beginPath();
          for (let i = 0; i < hull.length; i++) {
            const dx = hull[i].x - cx;
            const dy = hull[i].y - cy;
            const len = Math.max(1e-4, Math.hypot(dx, dy));
            const px = hull[i].x + (dx / len) * pad;
            const py = hull[i].y + (dy / len) * pad;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fillStyle = "rgba(56, 189, 248, 0.065)";
          ctx.fill();
          ctx.strokeStyle = "rgba(56, 189, 248, 0.42)";
          ctx.lineWidth = 1.45;
          ctx.setLineDash([6, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        } else if (hull.length === 2) {
          ctx.strokeStyle = "rgba(56, 189, 248, 0.48)";
          ctx.lineWidth = 1.4;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(hull[0].x, hull[0].y);
          ctx.lineTo(hull[1].x, hull[1].y);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Draw crisp glowing multi-select beacon rings + white-hot core on EVERY visible selected point
      let minY = Infinity;
      let sumX = 0;
      for (let i = 0; i < screenItems.length; i++) {
        const it = screenItems[i];
        const x = it.pt.x;
        const y = it.pt.y;
        const col = it.probe.color || COLORS.cyan;
        if (y < minY) minY = y;
        sumX += x;

        const rOuter = (screenItems.length > 50 ? 7.2 : 9.2) * pulse;
        ctx.strokeStyle = COLORS.cyan;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, rOuter, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(x, y, rOuter * 0.62, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(x, y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // Floating summary tag cleanly above the hull's top/centroid inside safeRect
      const tagX = clamp(sumX / screenItems.length, sr.left + 90, sr.right - 90);
      const tagY = clamp(minY - 26, sr.top + 48, sr.bottom - 48);
      HUD.pill(ctx, tagX, tagY, "✦ " + (totalCount || screenItems.length) + " POINTS SELECTED", {
        align: "center",
        dot: COLORS.cyan,
        height: 23,
        padX: 10,
        font: "700 10.8px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
        bg: "rgba(5, 10, 22, 0.94)",
        border: "rgba(56, 189, 248, 0.72)",
        color: "#f8fafc",
      });
      ctx.restore();
    },

    // Active Freehand Lasso / Marquee Brush overlay during drag
    lassoOverlay: function (ctx, lassoPoints, previewItems, cursorPos, isAdditive) {
      if (!lassoPoints || lassoPoints.length < 2) return;
      const sr = HUD.getSafeRect(ctx);
      ctx.save();

      // Preview rings on every point currently inside the lasso
      if (previewItems && previewItems.length > 0) {
        for (let i = 0; i < previewItems.length; i++) {
          const it = previewItems[i];
          const x = it.screen.x;
          const y = it.screen.y;
          ctx.strokeStyle = COLORS.amber;
          ctx.lineWidth = 1.7;
          ctx.beginPath();
          ctx.arc(x, y, 8.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(x, y, 2.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Luminous freehand lasso polygon
      ctx.beginPath();
      ctx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fill();

      // Solid glowing stroke along drawn trail
      ctx.beginPath();
      ctx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
      for (let i = 1; i < lassoPoints.length; i++) {
        ctx.lineTo(lassoPoints[i].x, lassoPoints[i].y);
      }
      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 1.9;
      ctx.stroke();

      // Dashed closing chord back to origin
      const last = lassoPoints[lassoPoints.length - 1];
      ctx.beginPath();
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(lassoPoints[0].x, lassoPoints[0].y);
      ctx.strokeStyle = "rgba(232, 121, 249, 0.72)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Live cursor count pill
      const nCap = previewItems ? previewItems.length : 0;
      const cx = cursorPos ? cursorPos.x : last.x;
      const cy = cursorPos ? cursorPos.y : last.y;
      const px = clamp(cx + 18, sr.left + 84, sr.right - 84);
      const py = clamp(cy - 22, sr.top + 36, sr.bottom - 36);
      HUD.pill(ctx, px, py, (isAdditive ? "+ Adding " : "Selecting ") + nCap + " point" + (nCap === 1 ? "" : "s") + "…", {
        align: "left",
        dot: nCap > 0 ? COLORS.amber : COLORS.cyan,
        height: 22,
        padX: 9,
        font: "700 10.6px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif",
        bg: "rgba(5, 10, 22, 0.94)",
        border: "rgba(56, 189, 248, 0.75)",
        color: "#f8fafc",
      });
      ctx.restore();
    },
  };

  // =========================================================================
  // ManifoldGL WebGL2 Instance (Supports Essay + Maximal Theater Modes)
  // =========================================================================
  function ManifoldGL(canvas, opts) {
    this.canvas = canvas;
    this.id = canvas.id || "gl-stage";
    this.opts = Object.assign(
      {
        yaw: 0.42,
        pitch: 0.34,
        dist: 3.3,
        minDist: 1.35,
        maxDist: 9.5,
        fov: 40,
        target: [0, 0, 0],
        clear: [0.0005, 0.0009, 0.0028, 1.0],
        bloomThreshold: 0.24,
        bloomKnee: 0.22,
        bloomTight: 0.62,
        bloomWide: 0.44,
        exposure: 1.18,
        vignette: 0.14,
        pointScale: 4.8,
        fogNear: 1.6,
        fogFar: 6.4,
        autoSpin: 0.09,
        hud: true,
        interactive: true,
        enableZoomPan: false,
        isTheater: false,
        maximalPrealloc: false,
        onBuild: null,
        onHud: null,
        onPostHud: null,
        onCameraChange: null,
        onHoverProbe: null,
        onClickProbe: null,
        onLassoPreview: null,
        onLassoComplete: null,
      },
      opts || {}
    );

    this.yaw = this.opts.yaw;
    this.pitch = this.opts.pitch;
    this.targetYaw = this.opts.yaw;
    this.targetPitch = this.opts.pitch;
    this.defaultYaw = this.opts.yaw;
    this.defaultPitch = this.opts.pitch;
    this.dist = this.opts.dist;
    this.targetDist = this.opts.dist;
    this.defaultDist = this.opts.dist;
    this.pan = [0, 0, 0];
    this.targetPan = [0, 0, 0];

    this.viewShiftX = 0;
    this.viewShiftY = 0;
    this.targetShiftX = 0;
    this.targetShiftY = 0;
    this.safeRect = null;

    // Live optical multipliers (adjustable in Maximal Theater Dock)
    this.bloomMult = 1.0;
    this.exposureMult = 1.0;
    this.pointScaleMult = 1.0;
    this.autoOrbitEnabled = Boolean(this.opts.autoSpin);
    this.cinemaMode = false;

    this.time = 0;
    this.visible = true;
    this.dirty = true;
    this.shaderErrors = [];
    this.webgl2 = false;
    this.hdrFloat = false;
    this.particleCount = 0;
    this.lineCount = 0;
    this.triCount = 0;
    this.drawCount = 0;
    this.geo = new GeoBuilder(this.opts.maximalPrealloc);
    this.mvp = new Float32Array(16);
    this.camPos = [0, 0, 3];
    this.cssW = 540;
    this.cssH = 380;
    this.dpr = 1;
    this.state = {};
    this.pointerMovedDist = 0;
    this.selectionMode = false;
    this.isLassoActive = false;
    this.lassoAdditive = false;
    this.lassoPoints = [];
    this.lassoPreviewHits = [];
    this.lassoCursor = null;

    // Attach crisp Hi-DPI HUD overlay canvas inside parent wrap
    this.hudCanvas = null;
    this.hudCtx = null;
    if (this.opts.hud && canvas.parentElement) {
      const existingHud = canvas.parentElement.querySelector(":scope > canvas.hud-overlay");
      const hc = existingHud || el("canvas", { class: "hud-overlay", "aria-hidden": "true" });
      if (!existingHud) canvas.parentElement.appendChild(hc);
      this.hudCanvas = hc;
      this.hudCtx = hc.getContext("2d");
    }

    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: true,
      stencil: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.gl = gl;

    if (gl) {
      this.webgl2 = true;
      const extF = gl.getExtension("EXT_color_buffer_float");
      const extH = gl.getExtension("EXT_color_buffer_half_float");
      this.hdrFloat = Boolean(extF || extH);

      this.progGlass = createProgram(gl, SHADERS.glassVS, SHADERS.glassFS, this.shaderErrors);
      this.progLine = createProgram(gl, SHADERS.lineVS, SHADERS.lineFS, this.shaderErrors);
      this.progPoint = createProgram(gl, SHADERS.pointVS, SHADERS.pointFS, this.shaderErrors);
      this.progBright = createProgram(gl, SHADERS.quadVS, SHADERS.brightFS, this.shaderErrors);
      this.progBlur = createProgram(gl, SHADERS.quadVS, SHADERS.blurFS, this.shaderErrors);
      this.progComposite = createProgram(gl, SHADERS.quadVS, SHADERS.compositeFS, this.shaderErrors);

      this.quadVao = gl.createVertexArray();

      this.triVao = gl.createVertexArray();
      this.triVbo = gl.createBuffer();
      gl.bindVertexArray(this.triVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.triVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);

      this.refVao = gl.createVertexArray();
      this.refVbo = gl.createBuffer();
      gl.bindVertexArray(this.refVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.refVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

      this.glowVao = gl.createVertexArray();
      this.glowVbo = gl.createBuffer();
      gl.bindVertexArray(this.glowVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glowVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

      this.ptVao = gl.createVertexArray();
      this.ptVbo = gl.createBuffer();
      gl.bindVertexArray(this.ptVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ptVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 32, 28);
      gl.bindVertexArray(null);

      this.u = {
        glassMVP: gl.getUniformLocation(this.progGlass, "uMVP"),
        glassCam: gl.getUniformLocation(this.progGlass, "uCamPos"),
        lineMVP: gl.getUniformLocation(this.progLine, "uMVP"),
        lineFogNear: gl.getUniformLocation(this.progLine, "uFogNear"),
        lineFogFar: gl.getUniformLocation(this.progLine, "uFogFar"),
        lineAdd: gl.getUniformLocation(this.progLine, "uAdditive"),
        ptMVP: gl.getUniformLocation(this.progPoint, "uMVP"),
        ptDpr: gl.getUniformLocation(this.progPoint, "uDpr"),
        ptScale: gl.getUniformLocation(this.progPoint, "uPointScale"),
        ptFogNear: gl.getUniformLocation(this.progPoint, "uFogNear"),
        ptFogFar: gl.getUniformLocation(this.progPoint, "uFogFar"),
        brightScene: gl.getUniformLocation(this.progBright, "uScene"),
        brightThresh: gl.getUniformLocation(this.progBright, "uThreshold"),
        brightKnee: gl.getUniformLocation(this.progBright, "uKnee"),
        blurTex: gl.getUniformLocation(this.progBlur, "uTex"),
        blurStep: gl.getUniformLocation(this.progBlur, "uStep"),
        compScene: gl.getUniformLocation(this.progComposite, "uScene"),
        compTight: gl.getUniformLocation(this.progComposite, "uBloomTight"),
        compWide: gl.getUniformLocation(this.progComposite, "uBloomWide"),
        compTightS: gl.getUniformLocation(this.progComposite, "uTight"),
        compWideS: gl.getUniformLocation(this.progComposite, "uWide"),
        compExp: gl.getUniformLocation(this.progComposite, "uExposure"),
        compVig: gl.getUniformLocation(this.progComposite, "uVignette"),
      };

      this.rtScene = null;
      this.rtA = null;
      this.rtB = null;
      this.rtC = null;
      this.rtD = null;
      this.fboW = 0;
      this.fboH = 0;
    }

    if (this.opts.interactive) {
      this._bindPointerControls();
    }

    if (!this.opts.isTheater) {
      ALL_GL_INSTANCES.push(this);
      if (glObserver) glObserver.observe(canvas);
    }
    this.resize();
  }

  ManifoldGL.prototype.applyStageConfig = function (cfg, resetCamera) {
    Object.assign(this.opts, cfg);
    this.defaultYaw = cfg.yaw !== undefined ? cfg.yaw : this.defaultYaw;
    this.defaultPitch = cfg.pitch !== undefined ? cfg.pitch : this.defaultPitch;
    this.defaultDist = cfg.dist !== undefined ? cfg.dist : this.defaultDist;
    if (resetCamera) {
      this.yaw = this.defaultYaw;
      this.targetYaw = this.defaultYaw;
      this.pitch = this.defaultPitch;
      this.targetPitch = this.defaultPitch;
      this.dist = this.defaultDist;
      this.targetDist = this.defaultDist;
      this.pan = [0, 0, 0];
      this.targetPan = [0, 0, 0];
    }
  };

  ManifoldGL.prototype.setCameraPreset = function (preset) {
    if (preset === "iso" || preset === "reset") {
      this.targetYaw = this.defaultYaw;
      this.targetPitch = this.defaultPitch;
      this.targetDist = this.defaultDist;
      this.targetPan = [0, 0, 0];
    } else if (preset === "top") {
      this.targetYaw = 0.0;
      this.targetPitch = 1.38;
      this.targetPan = [0, 0, 0];
    } else if (preset === "front") {
      this.targetYaw = 0.0;
      this.targetPitch = 0.06;
      this.targetPan = [0, 0, 0];
    } else if (preset === "side") {
      this.targetYaw = Math.PI * 0.5;
      this.targetPitch = 0.14;
      this.targetPan = [0, 0, 0];
    }
    if (forceReduced || isScreenshot) {
      this.snapCamera();
      this.renderNow();
    }
    if (this.opts.onCameraChange) this.opts.onCameraChange(this);
  };

  ManifoldGL.prototype.snapCamera = function () {
    this.yaw = this.targetYaw;
    this.pitch = this.targetPitch;
    this.dist = this.targetDist;
    this.pan[0] = this.targetPan[0];
    this.pan[1] = this.targetPan[1];
    this.pan[2] = this.targetPan[2];
    this.viewShiftX = this.targetShiftX;
    this.viewShiftY = this.targetShiftY;
  };

  ManifoldGL.prototype.setViewportFraming = function (shiftX, shiftY, safeRect, immediate) {
    this.targetShiftX = shiftX || 0;
    this.targetShiftY = shiftY || 0;
    this.safeRect = safeRect || null;
    if (this.hudCanvas) {
      this.hudCanvas._safeRect = this.safeRect;
    }
    if (immediate || forceReduced || isScreenshot) {
      this.viewShiftX = this.targetShiftX;
      this.viewShiftY = this.targetShiftY;
    }
  };

  ManifoldGL.prototype._panByPixels = function (dx, dy) {
    const t = this.opts.target;
    const tx = t[0] + this.targetPan[0];
    const ty = t[1] + this.targetPan[1];
    const tz = t[2] + this.targetPan[2];
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    // Forward from camera to target
    const fx = -cp * sy;
    const fy = -sp;
    const fz = -cp * cy;
    // Right = normalize(cross(forward, up(0,1,0))) = (-fz, 0, fx)
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rLen = Math.hypot(rx, rz);
    if (rLen < 1e-5) {
      rx = cy;
      rz = -sy;
    } else {
      rx /= rLen;
      rz /= rLen;
    }
    // CamUp = cross(right, forward)
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const fovRad = (this.opts.fov * Math.PI) / 180;
    const worldPerPx = (2.0 * this.dist * Math.tan(fovRad * 0.5)) / Math.max(120, this.cssH);
    const sX = -dx * worldPerPx;
    const sY = dy * worldPerPx;
    this.targetPan[0] = clamp(this.targetPan[0] + rx * sX + ux * sY, -2.5, 2.5);
    this.targetPan[1] = clamp(this.targetPan[1] + ry * sX + uy * sY, -2.5, 2.5);
    this.targetPan[2] = clamp(this.targetPan[2] + rz * sX + uz * sY, -2.5, 2.5);
    void tx; void ty; void tz;
  };

  ManifoldGL.prototype.pickNearestProbe = function (clientX, clientY) {
    const probes = this.state && this.state.probes;
    if (!probes || !probes.length) return null;
    const rect = this.canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    let best = null;
    let bestScore = Infinity;
    for (let i = 0; i < probes.length; i++) {
      const pr = probes[i];
      const pt = this.project(pr.x, pr.y, pr.z);
      if (!pt.visible) continue;
      const distPx = Math.hypot(pt.x - mx, pt.y - my);
      const hitR = pr.radiusPx || 30;
      if (distPx <= hitR) {
        const score = distPx + pt.w * 1.4;
        if (score < bestScore) {
          bestScore = score;
          best = { probe: pr, index: i, screen: pt, distPx: distPx };
        }
      }
    }
    return best;
  };

  ManifoldGL.prototype.pickProbesInRegion = function (polyPts) {
    const probes = this.state && this.state.probes;
    if (!probes || !probes.length || !polyPts || polyPts.length < 2) return [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < polyPts.length; i++) {
      const p = polyPts[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    // Polygon signed area via shoelace formula
    let area2 = 0;
    const n = polyPts.length;
    for (let i = 0; i < n; i++) {
      const a = polyPts[i];
      const b = polyPts[(i + 1) % n];
      area2 += a.x * b.y - b.x * a.y;
    }
    const usePoly = n >= 5 && Math.abs(area2) * 0.5 >= 180;
    const tol = 6.0;

    function pointInPolyOrEdge(px, py) {
      let inside = false;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const xi = polyPts[i].x, yi = polyPts[i].y;
        const xj = polyPts[j].x, yj = polyPts[j].y;
        const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
        if (intersect) inside = !inside;
        // Generous 6px distance tolerance to polygon edges
        const dx = xj - xi;
        const dy = yj - yi;
        const len2 = dx * dx + dy * dy;
        if (len2 > 1e-6) {
          const t = clamp(((px - xi) * dx + (py - yi) * dy) / len2, 0, 1);
          const d = Math.hypot(px - (xi + t * dx), py - (yi + t * dy));
          if (d <= tol) return true;
        }
      }
      return inside;
    }

    const hits = [];
    for (let i = 0; i < probes.length; i++) {
      const pr = probes[i];
      const pt = this.project(pr.x, pr.y, pr.z);
      if (!pt.visible) continue;
      if (pt.x < -12 || pt.x > this.cssW + 12 || pt.y < -12 || pt.y > this.cssH + 12) continue;
      if (pt.x < minX - tol || pt.x > maxX + tol || pt.y < minY - tol || pt.y > maxY + tol) continue;
      if (!usePoly || pointInPolyOrEdge(pt.x, pt.y)) {
        hits.push({ probe: pr, index: i, screen: pt });
      }
    }
    return hits;
  };

  ManifoldGL.prototype._bindPointerControls = function () {
    const self = this;
    const activePtrs = new Map();
    let dragMode = null; // "orbit" | "pan" | "pinch" | "lasso"
    let lx = 0;
    let ly = 0;
    let lastPinchDist = 0;

    if (this.opts.enableZoomPan) {
      this.canvas.addEventListener("contextmenu", function (ev) {
        ev.preventDefault();
      });
      this.canvas.addEventListener(
        "wheel",
        function (ev) {
          ev.preventDefault();
          const factor = Math.exp(clamp(ev.deltaY, -180, 180) * 0.0014);
          self.targetDist = clamp(self.targetDist * factor, self.opts.minDist, self.opts.maxDist);
          if (forceReduced || isScreenshot) {
            self.dist = self.targetDist;
            self.renderNow();
          }
          if (self.opts.onCameraChange) self.opts.onCameraChange(self);
        },
        { passive: false }
      );
    }

    this.canvas.addEventListener("pointerdown", function (ev) {
      activePtrs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      self.pointerMovedDist = 0;
      if (activePtrs.size === 2 && self.opts.enableZoomPan) {
        dragMode = "pinch";
        self.isLassoActive = false;
        self.lassoPoints = [];
        self.lassoPreviewHits = [];
        const pts = Array.from(activePtrs.values());
        lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        lx = 0.5 * (pts[0].x + pts[1].x);
        ly = 0.5 * (pts[0].y + pts[1].y);
      } else if (ev.button === 0 && (self.selectionMode || ev.altKey)) {
        const rect = self.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        dragMode = "lasso";
        self.isLassoActive = true;
        self.lassoAdditive = Boolean(ev.shiftKey || ev.metaKey || ev.ctrlKey);
        self.lassoPoints = [{ x: sx, y: sy }];
        self.lassoCursor = { x: sx, y: sy };
        self.lassoPreviewHits = [];
        lx = ev.clientX;
        ly = ev.clientY;
      } else {
        const wantsPan = self.opts.enableZoomPan && (ev.shiftKey || ev.button === 2);
        dragMode = wantsPan ? "pan" : "orbit";
        lx = ev.clientX;
        ly = ev.clientY;
      }
      try {
        self.canvas.setPointerCapture(ev.pointerId);
      } catch (_e) {
        // Ignore synthetic pointer capture errors
      }
    });

    this.canvas.addEventListener("pointermove", function (ev) {
      if (activePtrs.has(ev.pointerId)) {
        activePtrs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      }
      if (!dragMode) {
        if (self.opts.onHoverProbe) {
          const hit = self.pickNearestProbe(ev.clientX, ev.clientY);
          self.opts.onHoverProbe(hit, ev);
        }
        return;
      }
      if (dragMode === "lasso") {
        const dx = ev.clientX - lx;
        const dy = ev.clientY - ly;
        lx = ev.clientX;
        ly = ev.clientY;
        self.pointerMovedDist += Math.hypot(dx, dy);
        const rect = self.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        self.lassoCursor = { x: sx, y: sy };
        const prev = self.lassoPoints[self.lassoPoints.length - 1];
        if (!prev || Math.hypot(sx - prev.x, sy - prev.y) >= 3) {
          self.lassoPoints.push({ x: sx, y: sy });
        }
        self.lassoPreviewHits = self.pickProbesInRegion(self.lassoPoints);
        if (self.opts.onLassoPreview) {
          self.opts.onLassoPreview(self.lassoPreviewHits, self.lassoPoints, ev);
        }
        self.renderNow();
        return;
      }
      if (dragMode === "pinch" && activePtrs.size >= 2) {
        const pts = Array.from(activePtrs.values());
        const dNow = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const cx = 0.5 * (pts[0].x + pts[1].x);
        const cy = 0.5 * (pts[0].y + pts[1].y);
        if (lastPinchDist > 8 && dNow > 8) {
          self.targetDist = clamp(self.targetDist * (lastPinchDist / dNow), self.opts.minDist, self.opts.maxDist);
        }
        self._panByPixels(cx - lx, cy - ly);
        lastPinchDist = dNow;
        lx = cx;
        ly = cy;
        self.pointerMovedDist += 10;
      } else {
        const dx = ev.clientX - lx;
        const dy = ev.clientY - ly;
        lx = ev.clientX;
        ly = ev.clientY;
        self.pointerMovedDist += Math.hypot(dx, dy);
        if (dragMode === "pan") {
          self._panByPixels(dx, dy);
        } else {
          self.targetYaw += dx * 0.0085;
          self.targetPitch = clamp(self.targetPitch + dy * 0.007, -1.46, 1.46);
        }
      }
      if (forceReduced || isScreenshot) {
        self.snapCamera();
        self.renderNow();
      }
      if (self.opts.onCameraChange) self.opts.onCameraChange(self);
    });

    const endDrag = function (ev) {
      const modeEnded = dragMode;
      const wasShortClick = (modeEnded === "orbit" || modeEnded === "pan") && self.pointerMovedDist < 6 && ev.button !== 2;
      const wasLassoDrag = modeEnded === "lasso" && self.pointerMovedDist >= 8;
      const wasLassoClick = modeEnded === "lasso" && self.pointerMovedDist < 8;
      const additive = self.lassoAdditive || Boolean(ev.shiftKey || ev.metaKey || ev.ctrlKey);
      const finalPoly = self.lassoPoints.slice();

      activePtrs.delete(ev.pointerId);
      if (activePtrs.size === 0) {
        dragMode = null;
      }
      if (modeEnded === "lasso") {
        self.isLassoActive = false;
        self.lassoPoints = [];
        self.lassoPreviewHits = [];
        self.lassoCursor = null;
        if (wasLassoDrag && self.opts.onLassoComplete) {
          const captured = self.pickProbesInRegion(finalPoly);
          self.opts.onLassoComplete(captured, { additive: additive, ev: ev });
        } else if (wasLassoClick && self.opts.onClickProbe) {
          const hit = self.pickNearestProbe(ev.clientX, ev.clientY);
          self.opts.onClickProbe(hit, ev);
        }
        self.renderNow();
      } else if (wasShortClick && self.opts.onClickProbe) {
        const hit = self.pickNearestProbe(ev.clientX, ev.clientY);
        self.opts.onClickProbe(hit, ev);
      }
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener("pointerleave", function () {
      if (!dragMode && self.opts.onHoverProbe) {
        self.opts.onHoverProbe(null, null);
      }
    });
    this.canvas.addEventListener("dblclick", function () {
      self.setCameraPreset("reset");
    });
  };

  ManifoldGL.prototype.resize = function () {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(200, Math.round(rect.width || parseFloat(this.canvas.getAttribute("width")) || 540));
    const cssH = Math.max(180, Math.round(rect.height || parseFloat(this.canvas.getAttribute("height")) || 380));
    const pxW = Math.round(cssW * dpr);
    const pxH = Math.round(cssH * dpr);
    this.cssW = cssW;
    this.cssH = cssH;
    this.dpr = dpr;

    if (this.canvas.width !== pxW || this.canvas.height !== pxH) {
      this.canvas.width = pxW;
      this.canvas.height = pxH;
    }
    if (this.hudCanvas) {
      if (this.hudCanvas.width !== pxW || this.hudCanvas.height !== pxH) {
        this.hudCanvas.width = pxW;
        this.hudCanvas.height = pxH;
      }
      this.hudCanvas._cssW = cssW;
      this.hudCanvas._cssH = cssH;
      this.hudCanvas._safeRect = this.safeRect;
    }

    if (this.gl && (this.fboW !== pxW || this.fboH !== pxH)) {
      this._allocFBOs(pxW, pxH);
    }
  };

  ManifoldGL.prototype._allocFBOs = function (w, h) {
    const gl = this.gl;
    destroyRenderTarget(gl, this.rtScene);
    destroyRenderTarget(gl, this.rtA);
    destroyRenderTarget(gl, this.rtB);
    destroyRenderTarget(gl, this.rtC);
    destroyRenderTarget(gl, this.rtD);

    let useF = this.hdrFloat;
    let rtS = createRenderTarget(gl, w, h, useF, true);
    if (!rtS.ok && useF) {
      destroyRenderTarget(gl, rtS);
      useF = false;
      this.hdrFloat = false;
      rtS = createRenderTarget(gl, w, h, false, true);
    }
    const hw = Math.max(2, w >> 1);
    const hh = Math.max(2, h >> 1);
    const qw = Math.max(2, w >> 2);
    const qh = Math.max(2, h >> 2);
    this.rtScene = rtS;
    this.rtA = createRenderTarget(gl, hw, hh, useF, false);
    this.rtB = createRenderTarget(gl, hw, hh, useF, false);
    this.rtC = createRenderTarget(gl, qw, qh, useF, false);
    this.rtD = createRenderTarget(gl, qw, qh, useF, false);
    this.fboW = w;
    this.fboH = h;
  };

  ManifoldGL.prototype.upload = function () {
    const gl = this.gl;
    if (!gl) return;
    const g = this.geo;
    this.triCount = (g.tris.len / 10) | 0;
    this.refCount = (g.refLines.len / 7) | 0;
    this.glowCount = (g.glowLines.len / 7) | 0;
    this.lineCount = this.refCount + this.glowCount;
    this.particleCount = (g.points.len / 8) | 0;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.triVbo);
    gl.bufferData(gl.ARRAY_BUFFER, g.tris.sub(), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.refVbo);
    gl.bufferData(gl.ARRAY_BUFFER, g.refLines.sub(), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glowVbo);
    gl.bufferData(gl.ARRAY_BUFFER, g.glowLines.sub(), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ptVbo);
    gl.bufferData(gl.ARRAY_BUFFER, g.points.sub(), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.dirty = false;
  };

  ManifoldGL.prototype.rebuild = function (state) {
    this.state = state !== undefined ? state : this.state;
    if (this.opts.onBuild) {
      this.geo.clear();
      this.opts.onBuild(this.geo, this.state, this.time);
      this.upload();
    }
    this.renderNow();
  };

  ManifoldGL.prototype.project = function (x, y, z) {
    return Mat4.project(this.mvp, x, y, z, this.cssW, this.cssH);
  };

  ManifoldGL.prototype.renderNow = function () {
    const gl = this.gl;
    if (!gl || !this.rtScene || this.shaderErrors.length > 0) return;

    const w = this.fboW;
    const h = this.fboH;
    const aspect = w / Math.max(1, h);
    const t = this.opts.target;
    const tx = t[0] + this.pan[0];
    const ty = t[1] + this.pan[1];
    const tz = t[2] + this.pan[2];
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const ex = tx + this.dist * cp * sy;
    const ey = ty + this.dist * sp;
    const ez = tz + this.dist * cp * cy;
    this.camPos = [ex, ey, ez];

    const proj = Mat4.perspective(
      (this.opts.fov * Math.PI) / 180,
      aspect,
      0.1,
      45.0,
      this.viewShiftX,
      this.viewShiftY
    );
    const view = Mat4.lookAt(ex, ey, ez, tx, ty, tz, 0, 1, 0);
    this.mvp = Mat4.mul(proj, view);

    // PASS 1: HDR Scene Framebuffer
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtScene.fbo);
    gl.viewport(0, 0, w, h);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    const cc = this.opts.clear;
    gl.clearColor(cc[0], cc[1], cc[2], cc[3]);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);

    if (this.triCount > 0) {
      gl.useProgram(this.progGlass);
      gl.uniformMatrix4fv(this.u.glassMVP, false, this.mvp);
      gl.uniform3f(this.u.glassCam, ex, ey, ez);
      gl.depthMask(false);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.triVao);
      gl.drawArrays(gl.TRIANGLES, 0, this.triCount);
    }

    if (this.refCount > 0) {
      gl.useProgram(this.progLine);
      gl.uniformMatrix4fv(this.u.lineMVP, false, this.mvp);
      gl.uniform1f(this.u.lineFogNear, this.opts.fogNear);
      gl.uniform1f(this.u.lineFogFar, this.opts.fogFar);
      gl.uniform1f(this.u.lineAdd, 0.0);
      gl.depthMask(false);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.refVao);
      gl.drawArrays(gl.LINES, 0, this.refCount);
    }

    if (this.glowCount > 0) {
      gl.useProgram(this.progLine);
      gl.uniformMatrix4fv(this.u.lineMVP, false, this.mvp);
      gl.uniform1f(this.u.lineFogNear, this.opts.fogNear);
      gl.uniform1f(this.u.lineFogFar, this.opts.fogFar);
      gl.uniform1f(this.u.lineAdd, 1.0);
      gl.depthMask(false);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindVertexArray(this.glowVao);
      gl.drawArrays(gl.LINES, 0, this.glowCount);
    }

    if (this.particleCount > 0) {
      gl.useProgram(this.progPoint);
      gl.uniformMatrix4fv(this.u.ptMVP, false, this.mvp);
      gl.uniform1f(this.u.ptDpr, this.dpr);
      gl.uniform1f(this.u.ptScale, this.opts.pointScale * this.pointScaleMult);
      gl.uniform1f(this.u.ptFogNear, this.opts.fogNear);
      gl.uniform1f(this.u.ptFogFar, this.opts.fogFar);
      gl.depthMask(false);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindVertexArray(this.ptVao);
      gl.drawArrays(gl.POINTS, 0, this.particleCount);
    }

    // PASS 2: Half-Res Bright-Pass Extraction -> rtA
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.quadVao);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtA.fbo);
    gl.viewport(0, 0, this.rtA.w, this.rtA.h);
    gl.useProgram(this.progBright);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rtScene.tex);
    gl.uniform1i(this.u.brightScene, 0);
    gl.uniform1f(this.u.brightThresh, this.opts.bloomThreshold);
    gl.uniform1f(this.u.brightKnee, this.opts.bloomKnee);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 3: Dual-Scale 9-Tap Separable Gaussian Blur
    gl.useProgram(this.progBlur);
    gl.uniform1i(this.u.blurTex, 0);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtB.fbo);
    gl.viewport(0, 0, this.rtB.w, this.rtB.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtA.tex);
    gl.uniform2f(this.u.blurStep, 1.35 / this.rtA.w, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtA.fbo);
    gl.viewport(0, 0, this.rtA.w, this.rtA.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtB.tex);
    gl.uniform2f(this.u.blurStep, 0.0, 1.35 / this.rtB.h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtC.fbo);
    gl.viewport(0, 0, this.rtC.w, this.rtC.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtA.tex);
    gl.uniform2f(this.u.blurStep, 2.2 / this.rtC.w, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtD.fbo);
    gl.viewport(0, 0, this.rtD.w, this.rtD.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtC.tex);
    gl.uniform2f(this.u.blurStep, 0.0, 2.2 / this.rtD.h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtC.fbo);
    gl.viewport(0, 0, this.rtC.w, this.rtC.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtD.tex);
    gl.uniform2f(this.u.blurStep, 3.0 / this.rtC.w, 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtD.fbo);
    gl.viewport(0, 0, this.rtD.w, this.rtD.h);
    gl.bindTexture(gl.TEXTURE_2D, this.rtC.tex);
    gl.uniform2f(this.u.blurStep, 0.0, 3.0 / this.rtD.h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // PASS 4: ACES Filmic Tone-Mapping + Subtle Vignette -> Screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.progComposite);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rtScene.tex);
    gl.uniform1i(this.u.compScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.rtA.tex);
    gl.uniform1i(this.u.compTight, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.rtD.tex);
    gl.uniform1i(this.u.compWide, 2);
    gl.uniform1f(this.u.compTightS, this.opts.bloomTight * this.bloomMult);
    gl.uniform1f(this.u.compWideS, this.opts.bloomWide * this.bloomMult);
    gl.uniform1f(this.u.compExp, this.opts.exposure * this.exposureMult);
    gl.uniform1f(this.u.compVig, this.opts.vignette);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindVertexArray(null);
    this.drawCount += 1;

    // Draw crisp DPR-scaled HUD overlay cleanly on top of WebGL2
    if (this.hudCtx) {
      const ctx = this.hudCtx;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, this.cssW, this.cssH);
      if (!this.cinemaMode && this.opts.onHud) {
        this.opts.onHud(ctx, this, this.state);
      }
      if (this.opts.onPostHud) {
        this.opts.onPostHud(ctx, this, this.state);
      }
    }
  };

  // High-Resolution 4K PNG Snapshot Exporter (min(maxTexSize, 3840) x 2160 HDR + HUD composite)
  ManifoldGL.prototype.capture4KSnapshot = function (filename, captionTitle, doneCb) {
    const gl = this.gl;
    if (!gl) {
      if (doneCb) doneCb(false);
      return;
    }
    const maxTex = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || 4096);
    const snapW = Math.min(maxTex, 3840);
    const snapH = Math.min(maxTex, 2160);

    const prevW = this.canvas.width;
    const prevH = this.canvas.height;
    const prevCssW = this.cssW;
    const prevCssH = this.cssH;
    const prevDpr = this.dpr;
    const prevSX = this.viewShiftX;
    const prevSY = this.viewShiftY;
    const prevSafe = this.safeRect;

    try {
      this.canvas.width = snapW;
      this.canvas.height = snapH;
      this.cssW = snapW * 0.5;
      this.cssH = snapH * 0.5;
      this.dpr = 2;
      this.viewShiftX = 0;
      this.viewShiftY = 0;
      this.safeRect = { left: 24, right: this.cssW - 24, top: 24, bottom: this.cssH - 24 };
      if (this.hudCanvas) {
        this.hudCanvas.width = snapW;
        this.hudCanvas.height = snapH;
        this.hudCanvas._cssW = this.cssW;
        this.hudCanvas._cssH = this.cssH;
        this.hudCanvas._safeRect = this.safeRect;
      }
      this._allocFBOs(snapW, snapH);
      this.renderNow();

      const comp = document.createElement("canvas");
      comp.width = snapW;
      comp.height = snapH;
      const cctx = comp.getContext("2d");
      cctx.fillStyle = "#05070d";
      cctx.fillRect(0, 0, snapW, snapH);
      cctx.drawImage(this.canvas, 0, 0, snapW, snapH);
      if (this.hudCanvas && !this.cinemaMode) {
        cctx.drawImage(this.hudCanvas, 0, 0, snapW, snapH);
      }
      // Discreet museum archival footer stamp
      cctx.save();
      cctx.font = "600 22px -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif";
      cctx.fillStyle = "rgba(159, 176, 199, 0.72)";
      cctx.textAlign = "right";
      cctx.textBaseline = "bottom";
      cctx.fillText(
        "Looking Inside an AI's Brain · " + (captionTitle || filename) + " · " + snapW + "×" + snapH + " 4K Snapshot",
        snapW - 36,
        snapH - 26
      );
      cctx.restore();

      const triggerDownload = function (href) {
        const a = document.createElement("a");
        a.href = href;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
      };
      if (comp.toBlob) {
        comp.toBlob(function (blob) {
          if (blob) {
            const url = URL.createObjectURL(blob);
            triggerDownload(url);
            window.setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
            if (doneCb) doneCb(true, snapW, snapH);
          } else if (doneCb) {
            doneCb(false);
          }
        }, "image/png");
      } else {
        triggerDownload(comp.toDataURL("image/png"));
        if (doneCb) doneCb(true, snapW, snapH);
      }
    } finally {
      this.canvas.width = prevW;
      this.canvas.height = prevH;
      this.cssW = prevCssW;
      this.cssH = prevCssH;
      this.dpr = prevDpr;
      this.viewShiftX = prevSX;
      this.viewShiftY = prevSY;
      this.safeRect = prevSafe;
      if (this.hudCanvas) {
        this.hudCanvas.width = prevW;
        this.hudCanvas.height = prevH;
        this.hudCanvas._cssW = prevCssW;
        this.hudCanvas._cssH = prevCssH;
        this.hudCanvas._safeRect = prevSafe;
      }
      this._allocFBOs(prevW, prevH);
      this.renderNow();
    }
  };

  // Visibility Observer for embedded essay instances
  glObserver =
    typeof IntersectionObserver !== "undefined"
      ? new IntersectionObserver(
          function (entries) {
            for (const ent of entries) {
              for (const inst of ALL_GL_INSTANCES) {
                if (inst.canvas === ent.target) {
                  inst.visible = ent.isIntersecting;
                  if (inst.visible && !essayPaused) {
                    inst.resize();
                    inst.renderNow();
                  }
                }
              }
            }
          },
          { rootMargin: "160px 0px" }
        )
      : null;

  let lastFrameTs = 0;
  function tickAllGL(ts) {
    const dt = lastFrameTs ? Math.min(0.05, (ts - lastFrameTs) * 0.001) : 0.016;
    lastFrameTs = ts;
    if (!essayPaused) {
      for (const inst of ALL_GL_INSTANCES) {
        if (!inst.visible || !inst.gl) continue;
        if (inst.opts.autoSpin && inst.autoOrbitEnabled && !forceReduced && !isScreenshot) {
          inst.targetYaw += inst.opts.autoSpin * dt;
        }
        inst.yaw += (inst.targetYaw - inst.yaw) * 0.14;
        inst.pitch += (inst.targetPitch - inst.pitch) * 0.14;
        inst.dist += (inst.targetDist - inst.dist) * 0.16;
        inst.time += dt;
        if (inst.opts.animateDynamic && !forceReduced && !isScreenshot) {
          inst.geo.clear();
          inst.opts.onBuild(inst.geo, inst.state, inst.time);
          inst.upload();
        }
        inst.renderNow();
      }
    }
    window.requestAnimationFrame(tickAllGL);
  }

  window.__RENDER_ALL_MANIFOLD_GL__ = function () {
    for (const inst of ALL_GL_INSTANCES) {
      inst.resize();
      inst.snapCamera();
      inst.renderNow();
    }
  };

  window.__OBSERVATORY_CORE__ = {
    B: B,
    params: params,
    isScreenshot: isScreenshot,
    forceReduced: forceReduced,
    COLORS: COLORS,
    POLE_HDR: POLE_HDR,
    PULSES: PULSES,
    LIVE_M4_REGIMES: LIVE_M4_REGIMES,
    LIVE_M4_BY_ID: LIVE_M4_BY_ID,
    L1_Q: L1_Q,
    L1_G: L1_G,
    L1_M: L1_M,
    L2_QG: L2_QG,
    L2_QM: L2_QM,
    L2_GM: L2_GM,
    CH0_DEPTHS: CH0_DEPTHS,
    CH0_Q_NORM: CH0_Q_NORM,
    CH0_M_NORM: CH0_M_NORM,
    CH0_G_NORM: CH0_G_NORM,
    el: el,
    setMetrics: setMetrics,
    setBarList: setBarList,
    fmtPct: fmtPct,
    clamp: clamp,
    lerp: lerp,
    smoothstep: smoothstep,
    mulberry32: mulberry32,
    catmullRom: catmullRom,
    chiPDF: chiPDF,
    chiSurvival: chiSurvival,
    chiQuantile: chiQuantile,
    plasmaColor: plasmaColor,
    Mat4: Mat4,
    GeoBuilder: GeoBuilder,
    HUD: HUD,
    ManifoldGL: ManifoldGL,
    evalThesisManifoldY: evalThesisManifoldY,
    getSelectedCh0Block: getSelectedCh0Block,
    tomoNormVec: tomoNormVec,
    evalCyclic6: evalCyclic6,
    interpSweep: interpSweep,
    computeExactSchurLeverageJS: computeExactSchurLeverageJS,
    getDuelSpec: getDuelSpec,
    ALL_GL_INSTANCES: ALL_GL_INSTANCES,
    startEssayLoop: function () {
      if (!forceReduced && !isScreenshot) {
        window.requestAnimationFrame(tickAllGL);
      }
    },
  };
})();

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

/* High-Dimensional Brain Imaging: Maximal Interactive WebGL2 Theater Controller,
 * Multi-Point & Lasso Selection System, Live Gemini 4 Neon (Medium) Analyst Drawer & Atlas Gallery.
 * Handles standalone views/<slug>.html, views/index.html gallery, and in-essay Theater modal expansion.
 * 100% XSS-safe pure-DOM creation, zero CDN, zero raw HTML injection.
 */
(function () {
  "use strict";

  const C = window.__OBSERVATORY_CORE__;
  const STAGES = window.__OBSERVATORY_STAGES__;
  const ORDER = window.__OBSERVATORY_STAGE_ORDER__;
  if (!C || !STAGES || !ORDER) return;

  const B = C.B;
  const el = C.el;
  const clamp = C.clamp;

  const isStandalone = Boolean(document.body.getAttribute("data-theater-view"));
  const isGallery = document.body.getAttribute("data-theater-gallery") === "1";

  // =========================================================================
  // 1. ATLAS GALLERY PAGE (views/index.html)
  // =========================================================================
  if (isGallery) {
    const grid = document.getElementById("atlas-grid");
    const prov = document.getElementById("atlas-provenance");
    if (prov) {
      prov.textContent =
        "Inside an AI's Mind (" +
        B.meta.tier +
        " edition) · " +
        B.meta.manifests_verified +
        " verified data packages (" +
        B.meta.files_verified +
        " files checked, 0 mismatches)";
    }
    if (grid) {
      grid.replaceChildren();
      ORDER.forEach(function (slug) {
        const def = STAGES[slug];
        const card = el("article", { class: "atlas-card", "data-atlas-slug": slug });

        const media = el("a", {
          class: "atlas-media",
          href: "./" + slug + ".html",
          "aria-label": "Open " + def.title + " interactive 3D view",
        });
        const img = el("img", {
          src: "../assets/plates/" + def.plateFile,
          alt: def.title + " visual preview",
          loading: "eager",
        });
        media.appendChild(img);
        const scrim = el("div", { class: "atlas-media-scrim" });
        const topRow = el("div", { class: "atlas-media-badges" });
        topRow.appendChild(el("span", { class: "atlas-badge-num" }, def.num + " / 12"));
        topRow.appendChild(el("span", { class: "atlas-badge-pts" }, def.particleLabel));
        scrim.appendChild(topRow);
        scrim.appendChild(el("span", { class: "atlas-chapter-tag" }, def.chapterTag));
        media.appendChild(scrim);
        card.appendChild(media);

        const body = el("div", { class: "atlas-card-body" });
        body.appendChild(el("h2", { class: "atlas-card-title" }, def.title));
        body.appendChild(el("p", { class: "atlas-card-desc" }, def.takeaway));

        const metricRow = el("div", { class: "atlas-metric-chips" });
        const mList = def.atlasMetrics ? def.atlasMetrics(B) : [];
        for (const mt of mList) {
          metricRow.appendChild(el("span", { class: "atlas-chip" }, mt));
        }
        body.appendChild(metricRow);

        const actions = el("div", { class: "atlas-card-actions" });
        actions.appendChild(el("a", { class: "atlas-btn-primary", href: "./" + slug + ".html" }, "Open Full 3D →"));
        actions.appendChild(el("a", { class: "atlas-btn-secondary", href: "../index.html#" + def.chapterId }, "Read Story"));
        body.appendChild(actions);

        card.appendChild(body);
        grid.appendChild(card);
      });
    }
    if (C.isScreenshot) {
      window.requestAnimationFrame(function () {
        window.requestAnimationFrame(function () {
          document.body.id = "screenshot-ready";
          document.body.dataset.qaReady = "true";
        });
      });
    }
    return;
  }

  // =========================================================================
  // 2. PURE-DOM XSS-SAFE MARKDOWN RENDERER (headings, bold, italic, code, lists, tables)
  // =========================================================================
  function appendInlineMarkdown(parent, text, depth) {
    const str = String(text || "");
    const d = depth || 0;
    const tokRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\$[^$\n]+\$)/g;
    let lastIdx = 0;
    let match;
    while ((match = tokRe.exec(str)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(str.slice(lastIdx, match.index)));
      }
      const tok = match[0];
      if (tok.startsWith("`") && tok.endsWith("`")) {
        parent.appendChild(el("code", { class: "md-inline-code" }, tok.slice(1, -1)));
      } else if (tok.startsWith("**") && tok.endsWith("**")) {
        const strongEl = el("strong");
        if (d < 2) appendInlineMarkdown(strongEl, tok.slice(2, -2), d + 1);
        else strongEl.textContent = tok.slice(2, -2);
        parent.appendChild(strongEl);
      } else if (tok.startsWith("*") && tok.endsWith("*")) {
        const emEl = el("em");
        if (d < 2) appendInlineMarkdown(emEl, tok.slice(1, -1), d + 1);
        else emEl.textContent = tok.slice(1, -1);
        parent.appendChild(emEl);
      } else if (tok.startsWith("$") && tok.endsWith("$")) {
        // Render simple inline math spans cleanly without raw LaTeX delimiters
        const cleaned = tok
          .slice(1, -1)
          .replace(/\\text\{([^}]+)\}/g, "$1")
          .replace(/\\\|/g, "‖")
          .replace(/\\sigma/g, "σ")
          .replace(/\\tau/g, "τ")
          .replace(/\\lambda/g, "λ")
          .replace(/\\chi/g, "χ")
          .replace(/\\approx/g, "≈")
          .replace(/\\times/g, "×")
          .replace(/\\pm/g, "±")
          .replace(/\{([^}]+)\}/g, "$1");
        parent.appendChild(el("code", { class: "md-inline-code md-math" }, cleaned));
      } else {
        parent.appendChild(document.createTextNode(tok));
      }
      lastIdx = tokRe.lastIndex;
    }
    if (lastIdx < str.length) {
      parent.appendChild(document.createTextNode(str.slice(lastIdx)));
    }
  }

  function renderSafeMarkdown(container, rawText) {
    container.replaceChildren();
    const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;

    function isTableSep(line) {
      return /^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(line);
    }

    function splitRow(line) {
      let s = line.trim();
      if (s.startsWith("|")) s = s.slice(1);
      if (s.endsWith("|")) s = s.slice(0, -1);
      return s.split("|").map(function (c) { return c.trim(); });
    }

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i += 1;
        continue;
      }

      // Fenced code block
      if (trimmed.startsWith("```")) {
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const pre = el("pre", { class: "md-code-block" });
        pre.appendChild(el("code", null, codeLines.join("\n")));
        container.appendChild(pre);
        continue;
      }

      // Headings
      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const level = Math.min(4, Math.max(2, hMatch[1].length + 1));
        const hEl = el("h" + level, { class: "md-heading md-h" + hMatch[1].length });
        appendInlineMarkdown(hEl, hMatch[2]);
        container.appendChild(hEl);
        i += 1;
        continue;
      }

      // Markdown Table
      if (trimmed.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const headers = splitRow(trimmed);
        i += 2;
        const tblWrap = el("div", { class: "md-table-wrap" });
        const tbl = el("table", { class: "md-table" });
        const thead = el("thead");
        const trH = el("tr");
        for (const hCell of headers) {
          const th = el("th");
          appendInlineMarkdown(th, hCell);
          trH.appendChild(th);
        }
        thead.appendChild(trH);
        tbl.appendChild(thead);

        const tbody = el("tbody");
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          const cells = splitRow(lines[i]);
          const tr = el("tr");
          for (let ci = 0; ci < headers.length; ci++) {
            const td = el("td");
            appendInlineMarkdown(td, cells[ci] !== undefined ? cells[ci] : "");
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
          i += 1;
        }
        tbl.appendChild(tbody);
        tblWrap.appendChild(tbl);
        container.appendChild(tblWrap);
        continue;
      }

      // Unordered list
      if (/^[-*•]\s+/.test(trimmed)) {
        const ul = el("ul", { class: "md-list" });
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].trim().replace(/^[-*•]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        container.appendChild(ul);
        continue;
      }

      // Ordered list
      if (/^\d+[.)]\s+/.test(trimmed)) {
        const ol = el("ol", { class: "md-list md-olist" });
        while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i].trim().replace(/^\d+[.)]\s+/, ""));
          ol.appendChild(li);
          i += 1;
        }
        container.appendChild(ol);
        continue;
      }

      // Paragraph (accumulate consecutive plain lines)
      const pLines = [trimmed];
      i += 1;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith("```") &&
        !/^#{1,4}\s+/.test(lines[i].trim()) &&
        !/^[-*•]\s+/.test(lines[i].trim()) &&
        !/^\d+[.)]\s+/.test(lines[i].trim()) &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pLines.push(lines[i].trim());
        i += 1;
      }
      const pEl = el("p", { class: "md-para" });
      appendInlineMarkdown(pEl, pLines.join(" "));
      container.appendChild(pEl);
    }
  }

  // =========================================================================
  // 3. COHORT TELEMETRY & BACKGROUND CONTRAST ENGINE
  // =========================================================================
  function parseFirstNumber(str) {
    if (typeof str === "number") return isFinite(str) ? str : null;
    const s = String(str || "");
    const m = s.match(/[-+]?\d+(?:\.\d+)?/);
    if (!m) return null;
    const v = parseFloat(m[0]);
    return isFinite(v) ? v : null;
  }

  function summarizePopulation(list) {
    if (!list || !list.length) {
      return { count: 0, groups: [], centroid3D: [0, 0, 0], rmsSpread3D: 0, numericMetrics: {} };
    }
    const gMap = {};
    let sx = 0, sy = 0, sz = 0;
    const numBuckets = {};

    for (let i = 0; i < list.length; i++) {
      const pr = list[i];
      const gName = pr.group || pr.badge || "Point";
      gMap[gName] = (gMap[gName] || 0) + 1;
      sx += pr.x || 0;
      sy += pr.y || 0;
      sz += pr.z || 0;
      const dets = pr.details || [];
      for (let j = 0; j < dets.length; j++) {
        const k = dets[j].k;
        const v = dets[j].v;
        // Skip categorical / identifier labels and bracketed vector arrays from scalar averages
        if (/^(block|pole|layer|axis|status|verdict|state|mode|context|suite|duel|pulse sequence|nearest|toroid|spiral|cutoff region|slice status|idea group|idea corner|group|corner|checkup description|comparison|current view|what this shows|reliability check|height scale|brain layer|shared lane|outcome|active view|active mode|filter region|clue group|slot status|clutter protection|overlap|smart memory result|standard slot result|key clue outcome|space directions|fair length|depth position|timeline spot|measured track)/i.test(String(k || ""))) continue;
        if (String(v || "").trim().startsWith("[") || String(v || "").trim().startsWith("(")) continue;
        const num = parseFirstNumber(v);
        if (num !== null) {
          if (!numBuckets[k]) numBuckets[k] = [];
          numBuckets[k].push(num);
        }
      }
    }

    const n = list.length;
    const cx = sx / n, cy = sy / n, cz = sz / n;
    let sqDist = 0;
    for (let i = 0; i < n; i++) {
      const dx = (list[i].x || 0) - cx;
      const dy = (list[i].y || 0) - cy;
      const dz = (list[i].z || 0) - cz;
      sqDist += dx * dx + dy * dy + dz * dz;
    }
    const rms = Math.sqrt(sqDist / n);

    const groups = Object.keys(gMap)
      .map(function (k) {
        return { name: k, count: gMap[k], pct: Number(((100 * gMap[k]) / n).toFixed(1)) };
      })
      .sort(function (a, b) { return b.count - a.count; });

    const numericMetrics = {};
    for (const [k, vals] of Object.entries(numBuckets)) {
      if (vals.length === 0) continue;
      let mn = Infinity, mx = -Infinity, sum = 0;
      for (let i = 0; i < vals.length; i++) {
        const v = vals[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
      }
      numericMetrics[k] = {
        count: vals.length,
        mean: Number((sum / vals.length).toFixed(4)),
        min: Number(mn.toFixed(4)),
        max: Number(mx.toFixed(4)),
      };
    }

    return {
      count: n,
      groups: groups,
      centroid3D: [Number(cx.toFixed(4)), Number(cy.toFixed(4)), Number(cz.toFixed(4))],
      rmsSpread3D: Number(rms.toFixed(4)),
      numericMetrics: numericMetrics,
    };
  }

  function computeCohortTelemetry(selected, allProbes) {
    const selIds = new Set(selected.map(function (p) { return p.id; }));
    const unselected = (allProbes || []).filter(function (p) { return !selIds.has(p.id); });
    const selSum = summarizePopulation(selected);
    const unselSum = summarizePopulation(unselected);
    const fullSum = summarizePopulation(allProbes || []);

    // Percentile ranks of selected numeric metric means within full view
    const percentilesVsView = {};
    if (selected.length > 0 && allProbes && allProbes.length > 1) {
      for (const [k, stat] of Object.entries(selSum.numericMetrics)) {
        const allVals = [];
        for (let i = 0; i < allProbes.length; i++) {
          const dets = allProbes[i].details || [];
          for (let j = 0; j < dets.length; j++) {
            if (dets[j].k === k) {
              const nv = parseFirstNumber(dets[j].v);
              if (nv !== null) allVals.push(nv);
              break;
            }
          }
        }
        if (allVals.length >= 2) {
          let below = 0;
          for (let i = 0; i < allVals.length; i++) {
            if (allVals[i] <= stat.mean) below += 1;
          }
          percentilesVsView[k] = Number(((100 * below) / allVals.length).toFixed(1));
        }
      }
    }

    // Top 3 nearest unselected 3D neighbors to selected centroid
    const nearestUnselected = [];
    if (selected.length > 0 && unselected.length > 0) {
      const c = selSum.centroid3D;
      const dists = unselected.map(function (u) {
        const d = Math.hypot((u.x || 0) - c[0], (u.y || 0) - c[1], (u.z || 0) - c[2]);
        return { id: u.id, label: u.label, group: u.group || "", dist3D: Number(d.toFixed(4)) };
      });
      dists.sort(function (a, b) { return a.dist3D - b.dist3D; });
      for (let i = 0; i < Math.min(3, dists.length); i++) {
        nearestUnselected.push(dists[i]);
      }
    }

    return {
      cohortSummary: Object.assign({}, selSum, {
        percentilesVsView: percentilesVsView,
        nearestUnselected: nearestUnselected,
      }),
      unselectedSummary: unselSum,
      fullSummary: fullSum,
    };
  }

  // =========================================================================
  // 4. MAXIMAL INTERACTIVE WEBGL2 THEATER CONTROLLER
  // =========================================================================
  const Theater = {
    mounted: false,
    openFlag: false,
    glInst: null,
    currentSlug: null,
    stageState: {},
    dockCollapsed: false,
    cinemaMode: false,
    selectionMode: false,
    analystOpen: false,
    hoveredHit: null,
    pinnedProbe: null,
    selectedProbes: [],
    rafId: 0,
    lastTs: 0,
    dom: {},
    controlNodes: {},
    neon: {
      healthChecked: false,
      online: null,
      agyAvailable: false,
      model: "gemini-4-neon-medium",
      effort: "medium",
      conversationId: null,
      lastContextSig: "",
      messages: [],
      pendingAbort: null,
      busy: false,
      timerId: 0,
      startTs: 0,
    },
  };

  function syncPinnedAlias() {
    Theater.pinnedProbe = Theater.selectedProbes.length > 0 ? Theater.selectedProbes[0] : null;
  }

  function updateAskNeonBadge() {
    const btn = Theater.dom.askNeonBtn;
    if (!btn) return;
    const k = Theater.selectedProbes.length;
    btn.textContent = k > 0 ? "✦ Ask AI (" + k + ")" : "✦ Ask AI";
    btn.classList.toggle("has-selection", k > 0);
    btn.classList.toggle("active", Theater.analystOpen);
    btn.setAttribute("aria-pressed", Theater.analystOpen ? "true" : "false");
    updateAnalystContextUI();
  }

  function setSelectionMode(on) {
    Theater.selectionMode = Boolean(on);
    if (Theater.glInst) {
      Theater.glInst.selectionMode = Theater.selectionMode;
    }
    if (Theater.dom.selectBtn) {
      Theater.dom.selectBtn.classList.toggle("active", Theater.selectionMode);
      Theater.dom.selectBtn.setAttribute("aria-pressed", Theater.selectionMode ? "true" : "false");
    }
    if (Theater.dom.root) {
      Theater.dom.root.classList.toggle("select-mode", Theater.selectionMode);
    }
    if (Theater.dom.glCanvas) {
      Theater.dom.glCanvas.style.cursor = Theater.selectionMode ? "crosshair" : "grab";
    }
  }

  function toggleSelectionMode() {
    setSelectionMode(!Theater.selectionMode);
  }

  function setSelectedProbes(nextList) {
    const seen = new Set();
    const clean = [];
    for (const pr of nextList || []) {
      if (!pr || !pr.id || seen.has(pr.id)) continue;
      seen.add(pr.id);
      clean.push(pr);
    }
    Theater.selectedProbes = clean;
    syncPinnedAlias();
    updateAskNeonBadge();
    renderProbeCard();
    if (Theater.glInst) Theater.glInst.renderNow();
  }

  function toggleSingleProbeAdditive(probe) {
    if (!probe || !probe.id) return;
    const exists = Theater.selectedProbes.some(function (p) { return p.id === probe.id; });
    if (exists) {
      setSelectedProbes(Theater.selectedProbes.filter(function (p) { return p.id !== probe.id; }));
    } else {
      setSelectedProbes(Theater.selectedProbes.concat([probe]));
    }
  }

  function clearSelection() {
    setSelectedProbes([]);
  }

  function expandNearestNeighbors(extraCount) {
    const allProbes = (Theater.glInst && Theater.glInst.state && Theater.glInst.state.probes) || [];
    if (!allProbes.length || !Theater.selectedProbes.length) return;
    const anchor = Theater.selectedProbes[0];
    const selIds = new Set(Theater.selectedProbes.map(function (p) { return p.id; }));
    const candidates = allProbes
      .filter(function (p) { return !selIds.has(p.id); })
      .map(function (p) {
        return {
          probe: p,
          d: Math.hypot((p.x || 0) - (anchor.x || 0), (p.y || 0) - (anchor.y || 0), (p.z || 0) - (anchor.z || 0)),
        };
      });
    candidates.sort(function (a, b) { return a.d - b.d; });
    const add = candidates.slice(0, extraCount || 8).map(function (c) { return c.probe; });
    setSelectedProbes(Theater.selectedProbes.concat(add));
  }

  function getClusterSampleInfo(allProbes) {
    if (!allProbes || allProbes.length < 2) return null;
    const byGroup = {};
    for (let i = 0; i < allProbes.length; i++) {
      const g = allProbes[i].group || "Cluster";
      if (!byGroup[g]) byGroup[g] = [];
      byGroup[g].push(allProbes[i]);
    }
    const sortedGroups = Object.entries(byGroup).sort(function (a, b) { return b[1].length - a[1].length; });
    const topGroup = sortedGroups[0];
    if (topGroup && topGroup[1].length >= 4) {
      const pts = topGroup[1].slice(0, 18);
      return { label: "✦ Select " + topGroup[0] + " (" + pts.length + ")", probes: pts };
    }
    const pts = allProbes.slice(0, Math.min(12, allProbes.length));
    return { label: "✦ Select Top Cluster (" + pts.length + ")", probes: pts };
  }

  function ensureShellMounted() {
    if (Theater.mounted) return;
    let root = document.getElementById("theater-root");
    if (!root) {
      root = el("div", {
        id: "theater-root",
        class: isStandalone ? "theater-root standalone" : "theater-root modal",
        role: isStandalone ? "main" : "dialog",
        "aria-label": "Full-Screen Interactive 3D Viewer",
      });
      if (!isStandalone) {
        root.setAttribute("aria-modal", "true");
        root.hidden = true;
      }
      document.body.appendChild(root);
    }
    root.replaceChildren();

    // Full-viewport WebGL2 stage wrapper
    const viewport = el("div", { class: "theater-viewport", id: "theater-viewport" });
    const glCanvas = el("canvas", {
      id: "theater-gl-canvas",
      class: "theater-gl-canvas",
      "aria-label": "Interactive 3D AI brain scan visualization",
    });
    viewport.appendChild(glCanvas);
    root.appendChild(viewport);

    // Top translucent Command Bar (50px, auto-hidden in Full Screen Mode)
    const topBar = el("header", { class: "theater-topbar", id: "theater-topbar" });

    const leftNav = el("div", { class: "theater-top-left" });
    const backBtn = isStandalone
      ? el("a", { class: "t-btn t-btn-back", id: "theater-back-btn", href: "../index.html" }, "← Story")
      : el("button", { type: "button", class: "t-btn t-btn-back", id: "theater-back-btn" }, "← Story");
    if (!isStandalone) {
      backBtn.addEventListener("click", function () { Theater.close(); });
    }
    leftNav.appendChild(backBtn);

    const galleryLink = el(
      "a",
      {
        class: "t-btn t-btn-gallery",
        id: "theater-gallery-link",
        href: isStandalone ? "./index.html" : "./views/index.html",
      },
      "All 12 Views"
    );
    leftNav.appendChild(galleryLink);

    const stepper = el("div", { class: "theater-stepper" });
    const prevBtn = el("button", { type: "button", class: "t-icon-btn", id: "theater-prev-btn", title: "Previous View (←)", "aria-label": "Previous view" }, "←");
    const stageIdxPill = el("span", { class: "theater-step-count", id: "theater-step-count" }, "01 / 12");
    const nextBtn = el("button", { type: "button", class: "t-icon-btn", id: "theater-next-btn", title: "Next View (→)", "aria-label": "Next view" }, "→");
    prevBtn.addEventListener("click", function () { stepStage(-1); });
    nextBtn.addEventListener("click", function () { stepStage(1); });
    stepper.appendChild(prevBtn);
    stepper.appendChild(stageIdxPill);
    stepper.appendChild(nextBtn);
    leftNav.appendChild(stepper);

    const viewSelect = el("select", { id: "theater-view-select", class: "theater-view-select", "aria-label": "Jump to any of the 12 interactive 3D views" });
    ORDER.forEach(function (slug) {
      const def = STAGES[slug];
      viewSelect.appendChild(el("option", { value: slug }, def.num + " · " + def.shortTitle));
    });
    viewSelect.addEventListener("change", function () {
      loadStage(viewSelect.value, null);
    });
    leftNav.appendChild(viewSelect);
    topBar.appendChild(leftNav);

    const rightBar = el("div", { class: "theater-top-right" });
    const presetGroup = el("div", { class: "theater-preset-group", role: "group", "aria-label": "Camera angle presets" });
    const presets = [
      { id: "iso", label: "3D" },
      { id: "top", label: "Top" },
      { id: "front", label: "Front" },
      { id: "side", label: "Side" },
      { id: "reset", label: "Reset" },
    ];
    for (const pr of presets) {
      const b = el("button", {
        type: "button",
        class: "t-btn t-btn-preset",
        "data-cam-preset": pr.id,
        title: "Camera view: " + pr.label,
      }, pr.label);
      b.addEventListener("click", function () {
        if (Theater.glInst) Theater.glInst.setCameraPreset(pr.id);
      });
      presetGroup.appendChild(b);
    }
    rightBar.appendChild(presetGroup);

    const orbitBtn = el("button", { type: "button", class: "t-btn", id: "theater-orbit-btn", "aria-pressed": "false", title: "Toggle Auto-Spin (Space)" }, "Spin");
    orbitBtn.addEventListener("click", function () { toggleAutoOrbit(); });
    rightBar.appendChild(orbitBtn);

    const selectBtn = el(
      "button",
      {
        type: "button",
        class: "t-btn t-btn-select",
        id: "theater-select-mode-btn",
        "aria-pressed": "false",
        title: "Circle and Select Points (S) — or hold Option/Alt + Drag anytime",
      },
      "Select (S)"
    );
    selectBtn.addEventListener("click", function () { toggleSelectionMode(); });
    rightBar.appendChild(selectBtn);

    const askNeonBtn = el(
      "button",
      {
        type: "button",
        class: "t-btn t-btn-neon",
        id: "theater-ask-neon-btn",
        "aria-pressed": "false",
        title: "Ask the AI Visual Guide in plain English about what you selected (A)",
      },
      "✦ Ask AI"
    );
    askNeonBtn.addEventListener("click", function () { toggleAnalyst(); });
    rightBar.appendChild(askNeonBtn);

    const dockToggleBtn = el("button", { type: "button", class: "t-btn active", id: "theater-dock-btn", "aria-pressed": "true", title: "Show or Hide Side Controls" }, "Controls");
    dockToggleBtn.addEventListener("click", function () { toggleDock(); });
    rightBar.appendChild(dockToggleBtn);

    const cinemaBtn = el("button", { type: "button", class: "t-btn", id: "theater-cinema-btn", title: "Toggle Full Screen View (H)" }, "Full (H)");
    cinemaBtn.addEventListener("click", function () { toggleCinema(); });
    rightBar.appendChild(cinemaBtn);

    const snapBtn = el("button", { type: "button", class: "t-btn t-btn-accent", id: "theater-snap-btn", title: "Save a crisp 4K picture of this view" }, "Save 4K");
    snapBtn.addEventListener("click", function () { export4K(); });
    rightBar.appendChild(snapBtn);

    topBar.appendChild(rightBar);
    root.appendChild(topBar);

    // Discreet Exit Full Screen pill (visible only on pointer hover in Full Screen Mode)
    const exitCinemaBtn = el(
      "button",
      { type: "button", class: "theater-exit-cinema", id: "theater-exit-cinema" },
      "Exit Full Screen (H)"
    );
    exitCinemaBtn.addEventListener("click", function () { setCinemaMode(false); });
    root.appendChild(exitCinemaBtn);

    // =========================================================================
    // FLOATING DARK-GLASS LEFT AI VISUAL GUIDE DRAWER (#neon-analyst-panel)
    // =========================================================================
    const analystPanel = el("aside", {
      class: "neon-analyst-panel",
      id: "neon-analyst-panel",
      "aria-label": "AI Visual Guide powered by Gemini 4 Neon",
    });
    analystPanel.hidden = true;

    const aHead = el("div", { class: "neon-head" });
    const aHeadTop = el("div", { class: "neon-head-top" });
    const aBadge = el("div", { class: "neon-model-badge" });
    const healthDot = el("span", { class: "neon-health-dot checking", id: "neon-health-dot", title: "Checking live AI Visual Guide connection..." });
    aBadge.appendChild(healthDot);
    aBadge.appendChild(el("span", null, "AI VISUAL GUIDE · GEMINI 4 NEON"));
    aHeadTop.appendChild(aBadge);

    const aHeadActions = el("div", { class: "neon-head-actions" });
    const newThreadBtn = el("button", { type: "button", class: "neon-mini-btn", id: "neon-new-thread-btn", title: "Start a fresh conversation" }, "New Chat");
    newThreadBtn.addEventListener("click", function () { resetNeonThread(); });
    const closeAnalystBtn = el("button", { type: "button", class: "neon-close-btn", id: "neon-close-btn", "aria-label": "Close AI Visual Guide", title: "Close (A / Esc)" }, "×");
    closeAnalystBtn.addEventListener("click", function () { closeAnalyst(); });
    aHeadActions.appendChild(newThreadBtn);
    aHeadActions.appendChild(closeAnalystBtn);
    aHeadTop.appendChild(aHeadActions);
    aHead.appendChild(aHeadTop);

    const ctxPill = el("div", { class: "neon-context-pill", id: "neon-context-pill" }, "View 01 · Whole Picture");
    aHead.appendChild(ctxPill);
    analystPanel.appendChild(aHead);

    // Graceful Offline Banner (shown only when local Python server is unavailable)
    const offlineBanner = el("div", { class: "neon-offline-banner", id: "neon-offline-banner" });
    offlineBanner.hidden = true;
    offlineBanner.appendChild(
      el("p", { class: "neon-offline-msg" }, "Live AI Guide server isn't running yet. Start the local preview server to chat live:")
    );
    offlineBanner.appendChild(
      el("code", { class: "neon-offline-cmd" }, "python3 scripts/serve_brain_imaging_observatory.py --port 8190")
    );
    const copyPromptBtn = el("button", { type: "button", class: "neon-copy-btn", id: "neon-copy-prompt-btn" }, "Copy Data & Question");
    copyPromptBtn.addEventListener("click", function () { copyGroundedPrompt(); });
    offlineBanner.appendChild(copyPromptBtn);
    analystPanel.appendChild(offlineBanner);

    // Context-aware one-click starter chips
    const chipsHost = el("div", { class: "neon-prompt-chips", id: "neon-prompt-chips" });
    analystPanel.appendChild(chipsHost);

    // Scrollable Conversation Thread
    const chatMessages = el("div", { class: "neon-chat-messages", id: "neon-chat-messages", role: "log", "aria-live": "polite" });
    analystPanel.appendChild(chatMessages);

    // Live Streaming Status Bar (shown while awaiting Gemini 4 Neon)
    const statusRow = el("div", { class: "neon-status-row", id: "neon-status-row" });
    statusRow.hidden = true;
    const statusLeft = el("div", { class: "neon-status-left" });
    statusLeft.appendChild(el("span", { class: "neon-orb", "aria-hidden": "true" }));
    const statusText = el("span", { class: "neon-status-text", id: "neon-status-text" }, "AI Guide is reading your selection…");
    statusLeft.appendChild(statusText);
    const cancelBtn = el("button", { type: "button", class: "neon-cancel-btn", id: "neon-cancel-btn" }, "Cancel");
    cancelBtn.addEventListener("click", function () { abortPendingQuery(); });
    statusRow.appendChild(statusLeft);
    statusRow.appendChild(cancelBtn);
    analystPanel.appendChild(statusRow);

    // Composer Footer
    const composer = el("div", { class: "neon-composer" });
    const chatInput = el("textarea", {
      id: "neon-chat-input",
      class: "neon-chat-input",
      rows: "2",
      placeholder: "Ask anything in plain English about what you highlighted…",
      "aria-label": "Ask the AI Visual Guide",
    });
    chatInput.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendNeonQuestion(chatInput.value);
      }
    });
    const sendBtn = el("button", { type: "button", class: "neon-send-btn", id: "neon-chat-send" }, "Send ↵");
    sendBtn.addEventListener("click", function () {
      sendNeonQuestion(chatInput.value);
    });
    composer.appendChild(chatInput);
    composer.appendChild(sendBtn);
    analystPanel.appendChild(composer);

    root.appendChild(analystPanel);

    // =========================================================================
    // RIGHT-HAND FLOATING TRANSLUCENT GLASS CONTROLS PANEL (#theater-dock)
    // =========================================================================
    const dock = el("aside", { class: "theater-dock", id: "theater-dock", "aria-label": "Interactive controls and live numbers" });

    const dockHead = el("div", { class: "dock-header" });
    const dockMetaRow = el("div", { class: "dock-meta-row" });
    const dockBadge = el("span", { class: "dock-stage-badge", id: "dock-stage-badge" }, "VIEW 01 / 12");
    const dockPtsBadge = el("span", { class: "dock-pts-badge", id: "dock-pts-badge" }, "80,000 glowing dots");
    dockMetaRow.appendChild(dockBadge);
    dockMetaRow.appendChild(dockPtsBadge);
    dockHead.appendChild(dockMetaRow);
    const dockTitle = el("h1", { class: "dock-title", id: "dock-title" }, "Loading View");
    const dockTakeaway = el("p", { class: "dock-takeaway", id: "dock-takeaway" }, "");
    dockHead.appendChild(dockTitle);
    dockHead.appendChild(dockTakeaway);
    dock.appendChild(dockHead);

    // Stage-Specific Interactive Controls
    const ctrlSec = el("section", { class: "dock-section" });
    ctrlSec.appendChild(el("h2", { class: "dock-sec-title" }, "Interactive Controls"));
    const ctrlHost = el("div", { class: "dock-controls", id: "theater-controls" });
    ctrlSec.appendChild(ctrlHost);
    dock.appendChild(ctrlSec);

    // Clicked Point or Highlighted Group Card
    const probeSec = el("section", { class: "dock-section" });
    probeSec.appendChild(el("h2", { class: "dock-sec-title" }, "Clicked Point or Highlighted Group"));
    const probeCard = el("div", { class: "theater-probe-card", id: "theater-probe-card" });
    probeSec.appendChild(probeCard);
    dock.appendChild(probeSec);

    // 4-Cell Key Numbers Grid
    const metSec = el("section", { class: "dock-section" });
    metSec.appendChild(el("h2", { class: "dock-sec-title" }, "Key Numbers"));
    const metGrid = el("div", { class: "metrics-strip dock-metrics", id: "theater-metrics" });
    metSec.appendChild(metGrid);
    dock.appendChild(metSec);

    // Compact Collapsible Brightness, Glow & Navigation Subsection
    const optSec = el("details", { class: "dock-details", id: "theater-optical-details" });
    const optSum = el("summary", { class: "dock-details-sum" }, "Brightness, Glow & How to Move Around");
    const optZoomPill = el("span", { class: "dock-zoom-readout", id: "theater-zoom-readout" }, "Zoom 1.00x");
    optSum.appendChild(optZoomPill);
    optSec.appendChild(optSum);

    const optBody = el("div", { class: "dock-optical-body" });
    function addOptSlider(id, label, min, max, step, initVal, onInput) {
      const grp = el("div", { class: "control-group dock-ctrl-group" });
      const valSpan = el("span", { class: "control-val", id: id + "-val" }, initVal.toFixed(2) + "x");
      const lbl = el("label", { for: id }, label);
      lbl.appendChild(valSpan);
      const inp = el("input", { id: id, type: "range", min: String(min), max: String(max), step: String(step), value: String(initVal) });
      inp.addEventListener("input", function () {
        const v = parseFloat(inp.value);
        valSpan.textContent = v.toFixed(2) + "x";
        onInput(v);
      });
      grp.appendChild(lbl);
      grp.appendChild(inp);
      optBody.appendChild(grp);
      return { inp: inp, valSpan: valSpan };
    }
    const bloomCtrl = addOptSlider("opt-bloom", "Glow Strength", 0.2, 2.2, 0.05, 1.0, function (v) {
      if (Theater.glInst) { Theater.glInst.bloomMult = v; Theater.glInst.renderNow(); }
    });
    const expCtrl = addOptSlider("opt-exposure", "Brightness", 0.7, 1.8, 0.05, 1.0, function (v) {
      if (Theater.glInst) { Theater.glInst.exposureMult = v; Theater.glInst.renderNow(); }
    });
    const ptCtrl = addOptSlider("opt-ptscale", "Dot Size", 0.6, 1.8, 0.05, 1.0, function (v) {
      if (Theater.glInst) { Theater.glInst.pointScaleMult = v; Theater.glInst.renderNow(); }
    });
    optBody.appendChild(
      el("p", { class: "dock-nav-hint" }, "Drag: Rotate · S or Option+Drag: Circle Points · Cmd/Shift+Click: Add/Remove · C: Clear · A: Ask AI Guide · Scroll: Zoom · Shift+Drag: Move · R: Reset · H: Full Screen")
    );
    optSec.appendChild(optBody);
    dock.appendChild(optSec);

    root.appendChild(dock);

    Theater.dom = {
      root: root,
      viewport: viewport,
      glCanvas: glCanvas,
      topBar: topBar,
      backBtn: backBtn,
      stepCount: stageIdxPill,
      viewSelect: viewSelect,
      orbitBtn: orbitBtn,
      selectBtn: selectBtn,
      askNeonBtn: askNeonBtn,
      dockToggleBtn: dockToggleBtn,
      cinemaBtn: cinemaBtn,
      snapBtn: snapBtn,
      dock: dock,
      dockBadge: dockBadge,
      dockPtsBadge: dockPtsBadge,
      dockTitle: dockTitle,
      dockTakeaway: dockTakeaway,
      ctrlHost: ctrlHost,
      probeCard: probeCard,
      metGrid: metGrid,
      zoomReadout: optZoomPill,
      bloomCtrl: bloomCtrl,
      expCtrl: expCtrl,
      ptCtrl: ptCtrl,
      analystPanel: analystPanel,
      healthDot: healthDot,
      ctxPill: ctxPill,
      offlineBanner: offlineBanner,
      copyPromptBtn: copyPromptBtn,
      chipsHost: chipsHost,
      chatMessages: chatMessages,
      statusRow: statusRow,
      statusText: statusText,
      cancelBtn: cancelBtn,
      chatInput: chatInput,
      sendBtn: sendBtn,
    };

    // Global keyboard shortcuts when Theater is active
    window.addEventListener("keydown", function (ev) {
      if (!Theater.openFlag) return;
      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
        if (ev.key === "Escape") document.activeElement.blur();
        return;
      }
      if (ev.key === "ArrowLeft" || ev.key === "[") {
        ev.preventDefault();
        stepStage(-1);
      } else if (ev.key === "ArrowRight" || ev.key === "]") {
        ev.preventDefault();
        stepStage(1);
      } else if (ev.key === "s" || ev.key === "S") {
        ev.preventDefault();
        toggleSelectionMode();
      } else if (ev.key === "a" || ev.key === "A") {
        ev.preventDefault();
        toggleAnalyst();
      } else if ((ev.key === "c" || ev.key === "C") && !ev.metaKey && !ev.ctrlKey) {
        if (Theater.selectedProbes.length > 0) {
          ev.preventDefault();
          clearSelection();
        }
      } else if (ev.key === "h" || ev.key === "H") {
        ev.preventDefault();
        toggleCinema();
      } else if (ev.key === "r" || ev.key === "R") {
        ev.preventDefault();
        if (Theater.glInst) Theater.glInst.setCameraPreset("reset");
      } else if (ev.key === " ") {
        ev.preventDefault();
        toggleAutoOrbit();
      } else if (ev.key === "Escape") {
        if (Theater.cinemaMode) {
          ev.preventDefault();
          setCinemaMode(false);
        } else if (Theater.analystOpen) {
          ev.preventDefault();
          closeAnalyst();
        } else if (!isStandalone) {
          ev.preventDefault();
          Theater.close();
        }
      }
    });

    window.addEventListener("resize", function () {
      if (!Theater.openFlag || !Theater.glInst) return;
      Theater.glInst.resize();
      updateFraming(true);
      Theater.glInst.renderNow();
    }, { passive: true });

    renderWelcomeMessage();
    Theater.mounted = true;
  }

  function ensureGLInitialized() {
    if (Theater.glInst) return Theater.glInst;
    const glInst = new C.ManifoldGL(Theater.dom.glCanvas, {
      isTheater: true,
      maximalPrealloc: true,
      enableZoomPan: true,
      hud: true,
      onCameraChange: function (inst) {
        updateZoomReadout(inst);
      },
      onHoverProbe: function (hit) {
        const prevId = Theater.hoveredHit ? Theater.hoveredHit.probe.id : null;
        const nextId = hit ? hit.probe.id : null;
        Theater.hoveredHit = hit;
        if (Theater.selectionMode) {
          Theater.dom.glCanvas.style.cursor = "crosshair";
        } else {
          Theater.dom.glCanvas.style.cursor = hit ? "crosshair" : "grab";
        }
        if (prevId !== nextId) {
          if (Theater.selectedProbes.length === 0) {
            renderProbeCard();
          }
          if (Theater.glInst) Theater.glInst.renderNow();
        }
      },
      onClickProbe: function (hit, ev) {
        const additive = Boolean(ev && (ev.shiftKey || ev.metaKey || ev.ctrlKey));
        if (hit && hit.probe) {
          if (additive) {
            toggleSingleProbeAdditive(hit.probe);
          } else {
            setSelectedProbes([hit.probe]);
          }
        } else if (!additive && Theater.selectionMode) {
          // Clean click on empty background in Select mode clears selection
          clearSelection();
        }
      },
      onLassoComplete: function (hits, meta) {
        const captured = (hits || []).map(function (h) { return h.probe; });
        if (meta && meta.additive) {
          if (captured.length > 0) {
            setSelectedProbes(Theater.selectedProbes.concat(captured));
          }
        } else {
          setSelectedProbes(captured);
        }
      },
      onPostHud: function (ctx, inst) {
        const selected = Theater.selectedProbes;
        const hovered = Theater.hoveredHit ? Theater.hoveredHit.probe : null;

        // 1. Render single-point reticle OR multi-point collection rings + convex hull
        if (selected.length === 1) {
          const p0 = selected[0];
          const pt0 = inst.project(p0.x, p0.y, p0.z);
          C.HUD.probeReticle(ctx, pt0, p0, true, inst.time * 3.0);
        } else if (selected.length >= 2) {
          const vis = [];
          for (let i = 0; i < selected.length; i++) {
            const pr = selected[i];
            const pt = inst.project(pr.x, pr.y, pr.z);
            if (pt.visible && pt.x >= -20 && pt.x <= inst.cssW + 20 && pt.y >= -20 && pt.y <= inst.cssH + 20) {
              vis.push({ pt: pt, probe: pr });
            }
          }
          if (vis.length > 0) {
            C.HUD.multiSelectCluster(ctx, vis, selected.length, inst.time * 3.0);
          }
        }

        // 2. Render live hover reticle if hovering a non-selected probe (and not dragging lasso)
        if (!inst.isLassoActive && hovered) {
          const alreadySel = selected.some(function (s) { return s.id === hovered.id; });
          if (!alreadySel) {
            const ptH = inst.project(hovered.x, hovered.y, hovered.z);
            C.HUD.probeReticle(ctx, ptH, hovered, false, inst.time * 3.6);
          }
        }

        // 3. Render active freehand lasso polygon + preview rings + cursor count pill
        if (inst.isLassoActive && inst.lassoPoints.length >= 2) {
          C.HUD.lassoOverlay(ctx, inst.lassoPoints, inst.lassoPreviewHits, inst.lassoCursor, inst.lassoAdditive);
        }
      },
    });
    glInst.selectionMode = Theater.selectionMode;
    Theater.glInst = glInst;
    window.__THEATER_GL__ = glInst;
    if (isStandalone && !C.ALL_GL_INSTANCES.includes(glInst)) {
      C.ALL_GL_INSTANCES.push(glInst);
    }
    return glInst;
  }

  function updateZoomReadout(inst) {
    if (!Theater.dom.zoomReadout || !inst) return;
    const zRatio = inst.defaultDist / Math.max(0.2, inst.targetDist);
    Theater.dom.zoomReadout.textContent = "Zoom " + zRatio.toFixed(2) + "x";
  }

  // Exact Unoccluded Off-Center Projection Shift balancing Right Dock & Left Neon Analyst Drawer!
  function updateFraming(immediate) {
    const inst = Theater.glInst;
    if (!inst) return;
    const vw = window.innerWidth || 1440;
    const vh = window.innerHeight || 900;
    const isMobile = vw < 900;

    let shiftX = 0;
    let shiftY = 0;
    let safeRect;

    if (Theater.cinemaMode) {
      shiftX = 0;
      shiftY = 0;
      safeRect = { left: 16, right: vw - 16, top: 16, bottom: vh - 16 };
    } else if (!isMobile) {
      const topH = 50;
      const dockOcc = Theater.dockCollapsed ? 0 : 364;
      const analystOcc = Theater.analystOpen ? Math.min(430, Math.round(vw * 0.34)) + 20 : 0;

      if (vw >= 1220) {
        shiftX = (dockOcc - analystOcc) / Math.max(1, vw);
        shiftY = topH / Math.max(1, vh);
        const safeL = Math.max(14, analystOcc + 10);
        const safeR = Math.max(safeL + 220, vw - dockOcc - 10);
        safeRect = { left: safeL, right: safeR, top: topH + 10, bottom: vh - 14 };
      } else {
        shiftX = (dockOcc - analystOcc * 0.5) / Math.max(1, vw);
        shiftY = topH / Math.max(1, vh);
        safeRect = { left: 14, right: Math.max(220, vw - dockOcc - 10), top: topH + 10, bottom: vh - 14 };
      }
    } else {
      const topH = 50;
      if (!Theater.dockCollapsed) {
        const sheetH = Math.min(Math.round(vh * 0.36), 312);
        shiftX = 0;
        shiftY = (topH - sheetH) / Math.max(1, vh);
        safeRect = { left: 10, right: vw - 10, top: topH + 8, bottom: Math.max(180, vh - sheetH - 10) };
      } else {
        shiftX = 0;
        shiftY = topH / Math.max(1, vh);
        safeRect = { left: 10, right: vw - 10, top: topH + 8, bottom: vh - 12 };
      }
    }

    inst.setViewportFraming(shiftX, shiftY, safeRect, immediate);
  }

  // =========================================================================
  // 5. UPGRADED SELECTION INSPECTOR CARD (#theater-probe-card)
  // =========================================================================
  function renderProbeCard() {
    const host = Theater.dom.probeCard;
    if (!host) return;
    host.replaceChildren();

    const selected = Theater.selectedProbes;
    const allProbes = (Theater.glInst && Theater.glInst.state && Theater.glInst.state.probes) || [];

    // CASE 1: MULTI-POINT COLLECTION (K >= 2)
    if (selected.length >= 2) {
      const k = selected.length;
      const stats = computeCohortTelemetry(selected, allProbes);
      const coh = stats.cohortSummary;
      const bg = stats.unselectedSummary;

      const head = el("div", { class: "probe-card-head" });
      head.appendChild(el("span", { class: "probe-status-tag collection" }, "HIGHLIGHTED GROUP · " + k + " POINTS"));
      const clrBtn = el("button", { type: "button", class: "probe-unpin-btn", id: "theater-unpin-btn" }, "Clear");
      clrBtn.addEventListener("click", function () { clearSelection(); });
      head.appendChild(clrBtn);
      host.appendChild(head);

      // Group Breakdown
      if (coh.groups.length > 0) {
        const gRow = el("div", { class: "cohort-groups" });
        const shownGroups = coh.groups.slice(0, 4);
        for (const g of shownGroups) {
          gRow.appendChild(
            el("span", { class: "cohort-group-pill" }, g.name + ": " + g.count + " (" + g.pct.toFixed(0) + "%)")
          );
        }
        host.appendChild(gRow);
      }

      // Center, Spread & Automatic Numeric Summary vs Rest of View
      const kv = el("div", { class: "probe-kv-grid" });
      const c3 = coh.centroid3D;
      const addKV = function (kLbl, vLbl) {
        const cell = el("div", { class: "probe-kv-item" });
        cell.appendChild(el("span", { class: "probe-k" }, kLbl));
        cell.appendChild(el("span", { class: "probe-v" }, vLbl));
        kv.appendChild(cell);
      };
      addKV("3D Center", "(" + c3[0].toFixed(2) + ", " + c3[1].toFixed(2) + ", " + c3[2].toFixed(2) + ")");
      addKV("How Spread Out", coh.rmsSpread3D.toFixed(3) + (bg.count > 0 ? " (rest " + bg.rmsSpread3D.toFixed(3) + ")" : ""));

      const metricKeys = Object.keys(coh.numericMetrics).slice(0, 3);
      for (const mk of metricKeys) {
        const sm = coh.numericMetrics[mk];
        const bm = bg.numericMetrics ? bg.numericMetrics[mk] : null;
        const valTxt =
          sm.mean.toFixed(3) +
          " [" + sm.min.toFixed(2) + "–" + sm.max.toFixed(2) + "]" +
          (bm ? " vs " + bm.mean.toFixed(2) : "");
        addKV(mk, valTxt);
      }
      host.appendChild(kv);

      // Compact scrollable chip strip (up to 12 removable chips + overflow pill)
      const chipStrip = el("div", { class: "selected-chip-strip" });
      const maxChips = Math.min(12, k);
      for (let i = 0; i < maxChips; i++) {
        const pr = selected[i];
        const chip = el("span", { class: "sel-point-chip", title: pr.label });
        chip.appendChild(el("span", { class: "sel-chip-dot", style: "background:" + (pr.color || "#38bdf8") }));
        chip.appendChild(el("span", { class: "sel-chip-lbl" }, pr.label));
        const rm = el("button", { type: "button", class: "sel-chip-rm", "aria-label": "Remove " + pr.label }, "×");
        rm.addEventListener("click", function () {
          setSelectedProbes(Theater.selectedProbes.filter(function (x) { return x.id !== pr.id; }));
        });
        chip.appendChild(rm);
        chipStrip.appendChild(chip);
      }
      if (k > maxChips) {
        chipStrip.appendChild(el("span", { class: "sel-chip-more" }, "+ " + (k - maxChips) + " more"));
      }
      host.appendChild(chipStrip);

      // Prominent glowing CTA button
      const cta = el(
        "button",
        { type: "button", class: "probe-ask-neon-cta", id: "probe-ask-neon-cta" },
        "✦ Ask AI About These " + k + " Points"
      );
      cta.addEventListener("click", function () { openAnalyst({ focusInput: true }); });
      host.appendChild(cta);
      return;
    }

    // CASE 2: SINGLE POINT SELECTED OR HOVERED
    const activeProbe = selected.length === 1 ? selected[0] : (Theater.hoveredHit ? Theater.hoveredHit.probe : null);
    const isPinned = selected.length === 1;

    if (!activeProbe) {
      host.appendChild(
        el(
          "p",
          { class: "probe-empty" },
          "Click any point, Cmd/Shift+Click to pick several, or press S (or Option+Drag) to circle a group (" +
            allProbes.length +
            " clickable points) — then ask the AI Guide."
        )
      );
      if (allProbes.length > 0) {
        const quickRow = el("div", { class: "probe-quick-row" });
        const maxQuick = Math.min(2, allProbes.length);
        for (let i = 0; i < maxQuick; i++) {
          const pr = allProbes[i];
          const qb = el("button", { type: "button", class: "probe-quick-btn", "data-probe-idx": String(i), title: pr.label }, pr.label);
          qb.addEventListener("click", function () {
            setSelectedProbes([pr]);
          });
          quickRow.appendChild(qb);
        }
        const clusterSample = getClusterSampleInfo(allProbes);
        if (clusterSample) {
          const cb = el("button", { type: "button", class: "probe-quick-btn probe-cluster-btn", id: "theater-select-cluster-btn" }, clusterSample.label);
          cb.addEventListener("click", function () {
            setSelectedProbes(clusterSample.probes);
          });
          quickRow.appendChild(cb);
        }
        host.appendChild(quickRow);
      }
      return;
    }

    const head = el("div", { class: "probe-card-head" });
    head.appendChild(
      el(
        "span",
        { class: "probe-status-tag" + (isPinned ? " pinned" : "") },
        isPinned ? "SELECTED POINT (1)" : "HOVERING OVER POINT"
      )
    );
    if (isPinned) {
      const actGrp = el("div", { class: "probe-head-actions" });
      if (allProbes.length > 1) {
        const nearBtn = el(
          "button",
          { type: "button", class: "probe-nearby-btn", id: "theater-expand-nearby-btn", title: "Also select the 8 closest neighboring points" },
          "+ Add 8 Nearby"
        );
        nearBtn.addEventListener("click", function () { expandNearestNeighbors(8); });
        actGrp.appendChild(nearBtn);
      }
      const unpin = el("button", { type: "button", class: "probe-unpin-btn", id: "theater-unpin-btn" }, "Clear");
      unpin.addEventListener("click", function () { clearSelection(); });
      actGrp.appendChild(unpin);
      head.appendChild(actGrp);
    }
    host.appendChild(head);

    host.appendChild(el("div", { class: "probe-title" }, activeProbe.label));
    if (activeProbe.subtitle) {
      host.appendChild(el("div", { class: "probe-subtitle" }, activeProbe.subtitle));
    }

    const kv = el("div", { class: "probe-kv-grid" });
    for (const row of activeProbe.details || []) {
      const cell = el("div", { class: "probe-kv-item" });
      cell.appendChild(el("span", { class: "probe-k" }, row.k));
      cell.appendChild(el("span", { class: "probe-v" }, row.v));
      kv.appendChild(cell);
    }
    host.appendChild(kv);

    if (isPinned) {
      const cta = el(
        "button",
        { type: "button", class: "probe-ask-neon-cta", id: "probe-ask-neon-cta" },
        "✦ Ask AI About This Point"
      );
      cta.addEventListener("click", function () { openAnalyst({ focusInput: true }); });
      host.appendChild(cta);
    }
  }

  // =========================================================================
  // 6. GEMINI 4 NEON (MEDIUM) LIVE ANALYST DRAWER & STREAMING CLIENT
  // =========================================================================
  function isHttpOrigin() {
    return window.location.protocol === "http:" || window.location.protocol === "https:";
  }

  function isStaticPagesHost() {
    const h = (window.location.hostname || "").toLowerCase();
    return !isHttpOrigin() || h.endsWith(".github.io");
  }

  function checkNeonHealth(force) {
    if (!Theater.dom.healthDot) return;
    if (isStaticPagesHost()) {
      Theater.neon.healthChecked = true;
      Theater.neon.online = false;
      Theater.neon.agyAvailable = false;
      syncHealthUI();
      return;
    }
    if (Theater.neon.healthChecked && !force) return;
    Theater.neon.healthChecked = true;
    window
      .fetch("/api/ask-neon/health", { method: "GET", cache: "no-store" })
      .then(function (resp) {
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.json();
      })
      .then(function (data) {
        Theater.neon.online = Boolean(data && data.ok);
        Theater.neon.agyAvailable = Boolean(data && data.agy_available);
        syncHealthUI();
      })
      .catch(function () {
        Theater.neon.online = false;
        Theater.neon.agyAvailable = false;
        syncHealthUI();
      });
  }

  function syncHealthUI() {
    const dot = Theater.dom.healthDot;
    const banner = Theater.dom.offlineBanner;
    if (!dot) return;
    dot.classList.remove("checking", "online", "offline");
    if (Theater.neon.online && Theater.neon.agyAvailable) {
      dot.classList.add("online");
      dot.title = "Live AI Visual Guide ready";
      if (banner) banner.hidden = true;
    } else if (Theater.neon.online === false) {
      dot.classList.add("offline");
      dot.title = "Live AI Guide server not running (offline preview mode)";
      if (banner) banner.hidden = false;
    } else {
      dot.classList.add("checking");
      if (banner) banner.hidden = true;
    }
  }

  function buildSelectionContextPayload() {
    const def = STAGES[Theater.currentSlug] || {};
    const glInst = Theater.glInst;
    const allProbes = (glInst && glInst.state && glInst.state.probes) || [];
    const selected = Theater.selectedProbes;
    const stats = computeCohortTelemetry(selected, allProbes);
    const stageMetrics = def.metrics ? def.metrics(B, Theater.stageState, glInst) : [];

    // Compact serializable stage state (exclude large arrays/objects)
    const cleanStageState = {};
    for (const [k, v] of Object.entries(Theater.stageState || {})) {
      if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
        cleanStageState[k] = v;
      }
    }

    const selIds = selected.map(function (p) { return p.id; });
    const sig = Theater.currentSlug + "|" + JSON.stringify(cleanStageState) + "|" + selIds.join(",");
    const selectionChanged = sig !== Theater.neon.lastContextSig;

    const selectedPoints = selected.slice(0, 60).map(function (pr) {
      const detObj = {};
      for (const row of pr.details || []) {
        detObj[row.k] = row.v;
      }
      return {
        id: pr.id,
        label: pr.label,
        subtitle: pr.subtitle || "",
        group: pr.group || "",
        badge: pr.badge || "",
        xyz: [Number((pr.x || 0).toFixed(4)), Number((pr.y || 0).toFixed(4)), Number((pr.z || 0).toFixed(4))],
        details: detObj,
      };
    });

    return {
      signature: sig,
      context: {
        viewSlug: Theater.currentSlug,
        viewNum: def.num || "",
        viewTitle: def.title || "",
        chapterTag: def.chapterTag || "",
        takeaway: def.takeaway || "",
        stageState: cleanStageState,
        stageMetrics: stageMetrics.map(function (m) { return { label: m.label, value: m.value }; }),
        totalProbesInView: allProbes.length,
        selectedCount: selected.length,
        selectionChanged: selectionChanged,
        cohortSummary: stats.cohortSummary,
        selectedPoints: selectedPoints,
        unselectedSummary: stats.unselectedSummary,
      },
    };
  }

  function updateAnalystContextUI() {
    const def = STAGES[Theater.currentSlug];
    if (!def || !Theater.dom.ctxPill) return;
    const sel = Theater.selectedProbes;
    const k = sel.length;
    if (k === 0) {
      Theater.dom.ctxPill.textContent = "View " + def.num + " · Whole Picture (" + def.shortTitle + ")";
    } else if (k === 1) {
      Theater.dom.ctxPill.textContent = "View " + def.num + " · " + sel[0].label;
    } else {
      Theater.dom.ctxPill.textContent = "View " + def.num + " · " + k + " highlighted points (" + def.shortTitle + ")";
    }
    renderPromptChips();
  }

  function renderPromptChips() {
    const host = Theater.dom.chipsHost;
    if (!host) return;
    host.replaceChildren();
    const sel = Theater.selectedProbes;
    const k = sel.length;
    const def = STAGES[Theater.currentSlug] || { shortTitle: "this view" };

    let prompts;
    if (k === 1) {
      prompts = [
        "What does this point mean in plain English?",
        "How is this point different from the rest of the picture?",
        "Why would a normal flat chart miss what we see here?",
      ];
    } else if (k >= 2) {
      prompts = [
        "What do these " + k + " highlighted points have in common?",
        "How is this highlighted group different from the rest?",
        "What real-world problem or test does this region show?",
      ];
    } else {
      prompts = [
        "Explain what I'm looking at in " + def.shortTitle + " in plain English",
        "Which parts of this 3D picture should I click or circle to compare?",
        "What honest tests confirmed (or ruled out) what this picture shows?",
      ];
    }

    for (const q of prompts) {
      const chip = el("button", { type: "button", class: "neon-prompt-chip", title: q }, q);
      chip.addEventListener("click", function () {
        if (Theater.neon.busy) return;
        sendNeonQuestion(q);
      });
      host.appendChild(chip);
    }
  }

  function renderWelcomeMessage() {
    const host = Theater.dom.chatMessages;
    if (!host) return;
    host.replaceChildren();
    const box = el("div", { class: "neon-welcome" });
    box.appendChild(el("div", { class: "neon-welcome-title" }, "Ask the AI Visual Guide"));
    box.appendChild(
      el(
        "p",
        { class: "neon-welcome-body" },
        "Click any glowing point or circle a group of points (press S or Option+Drag). The exact measurements for what you picked go straight to Gemini 4 Neon, which explains what you're seeing in clear, everyday English."
      )
    );
    host.appendChild(box);
  }

  function appendUserBubble(question, attachmentLabel) {
    const host = Theater.dom.chatMessages;
    if (!host) return;
    const welcome = host.querySelector(".neon-welcome");
    if (welcome) welcome.remove();
    if (Theater.dom.analystPanel) Theater.dom.analystPanel.classList.add("has-messages");

    const msg = el("div", { class: "neon-msg neon-msg-user" });
    if (attachmentLabel) {
      msg.appendChild(el("div", { class: "neon-msg-attach" }, attachmentLabel));
    }
    msg.appendChild(el("div", { class: "neon-msg-text" }, question));
    host.appendChild(msg);
    host.scrollTop = host.scrollHeight;
  }

  function createAssistantBubble() {
    const host = Theater.dom.chatMessages;
    const msg = el("div", { class: "neon-msg neon-msg-assistant" });
    const body = el("div", { class: "neon-msg-md" });
    const meta = el("div", { class: "neon-msg-meta" });
    msg.appendChild(body);
    msg.appendChild(meta);
    host.appendChild(msg);
    host.scrollTop = host.scrollHeight;
    return { msg: msg, body: body, meta: meta };
  }

  function setBusyState(busy, initialMsg) {
    Theater.neon.busy = busy;
    if (Theater.dom.sendBtn) Theater.dom.sendBtn.disabled = busy;
    if (Theater.dom.statusRow) Theater.dom.statusRow.hidden = !busy;
    if (Theater.neon.timerId) {
      window.clearInterval(Theater.neon.timerId);
      Theater.neon.timerId = 0;
    }
    if (busy) {
      Theater.neon.startTs = Date.now();
      const baseMsg = initialMsg || "AI Guide is reading your selection…";
      Theater.neon._baseStatus = baseMsg;
      if (Theater.dom.statusText) Theater.dom.statusText.textContent = baseMsg + " (0.0s)";
      Theater.neon.timerId = window.setInterval(function () {
        const sec = ((Date.now() - Theater.neon.startTs) / 1000).toFixed(1);
        if (Theater.dom.statusText) {
          Theater.dom.statusText.textContent = (Theater.neon._baseStatus || baseMsg) + " (" + sec + "s)";
        }
      }, 200);
    }
  }

  function abortPendingQuery() {
    if (Theater.neon.pendingAbort) {
      try {
        Theater.neon.pendingAbort.abort();
      } catch (_e) {
        // Ignore abort errors
      }
      Theater.neon.pendingAbort = null;
    }
    setBusyState(false);
  }

  function resetNeonThread() {
    abortPendingQuery();
    Theater.neon.conversationId = null;
    Theater.neon.lastContextSig = "";
    Theater.neon.messages = [];
    if (Theater.dom.analystPanel) Theater.dom.analystPanel.classList.remove("has-messages");
    renderWelcomeMessage();
  }

  function copyGroundedPrompt() {
    const pack = buildSelectionContextPayload();
    const q = (Theater.dom.chatInput && Theater.dom.chatInput.value.trim()) || "Explain the highlighted point(s) in plain English.";
    const txt =
      "Inside an AI's Mind — Selected Points & Data\n" +
      JSON.stringify(pack.context, null, 2) +
      "\n\nQuestion: " +
      q;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(function () {
        if (Theater.dom.copyPromptBtn) {
          Theater.dom.copyPromptBtn.textContent = "Copied ✓";
          window.setTimeout(function () {
            Theater.dom.copyPromptBtn.textContent = "Copy Data & Question";
          }, 1800);
        }
      });
    }
  }

  function sendNeonQuestion(rawQ) {
    const question = String(rawQ || "").trim();
    if (!question || Theater.neon.busy) return;
    if (Theater.dom.chatInput) Theater.dom.chatInput.value = "";

    const def = STAGES[Theater.currentSlug] || { num: "01", shortTitle: "View" };
    const pack = buildSelectionContextPayload();
    const k = pack.context.selectedCount;
    const attachLbl =
      k === 0
        ? "Looking at: Whole Picture in " + def.num + " · " + def.shortTitle
        : k === 1
        ? "Looking at: " + Theater.selectedProbes[0].label + " in " + def.num + " · " + def.shortTitle
        : "Looking at: " + k + " selected points in " + def.num + " · " + def.shortTitle;

    appendUserBubble(question, attachLbl);

    if (isStaticPagesHost()) {
      Theater.neon.online = false;
      syncHealthUI();
      if (Theater.dom.chatInput) Theater.dom.chatInput.value = question;
      copyGroundedPrompt();
      if (Theater.dom.chatInput) Theater.dom.chatInput.value = "";
      const b = createAssistantBubble();
      const cs = pack.context.cohortSummary || {};
      let quickFacts = "";
      if (k === 1 && Theater.selectedProbes[0]) {
        const p0 = Theater.selectedProbes[0];
        const kvTxt = (p0.details || []).slice(0, 4).map(function (r) { return "- **" + r.k + ":** " + r.v; }).join("\n");
        quickFacts = "\n\n### Instant Snapshot of Your Selected Point\n- **Point:** " + p0.label + (p0.group ? " (" + p0.group + ")" : "") + "\n" + kvTxt;
      } else if (k >= 2 && cs.groups) {
        const grpTxt = cs.groups.slice(0, 4).map(function (g) { return g.name + ": **" + g.count + "** (" + g.pct + "%)"; }).join(" · ");
        quickFacts =
          "\n\n### Instant Snapshot of Your " + k + " Highlighted Points\n" +
          "- **Group Mix:** " + grpTxt + "\n" +
          (cs.centroid3D ? "- **3D Center:** `(" + cs.centroid3D.join(", ") + ")` · **How Spread Out:** `" + cs.rmsSpread3D + "`" : "");
      }
      renderSafeMarkdown(
        b.body,
        "**Copied your selected points & question to your clipboard!**\n\n" +
          "GitHub Pages hosts this 3D explorer as a static website—paste what was just copied into Gemini, ChatGPT, or Claude for a full explanation, or run `python3 scripts/serve_brain_imaging_observatory.py --port 8190` locally for live built-in **Gemini 4 Neon** answers." +
          quickFacts
      );
      return;
    }

    const bubble = createAssistantBubble();
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    Theater.neon.pendingAbort = ctrl;
    setBusyState(true, "AI Guide is reading your selection…");

    let streamAccum = "";
    let finalReceived = false;

    const payload = {
      question: question,
      conversationId: Theater.neon.conversationId || undefined,
      stream: true,
      context: pack.context,
    };

    window
      .fetch("/api/ask-neon", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ctrl ? ctrl.signal : undefined,
      })
      .then(function (resp) {
        if (!resp.ok) {
          return resp.text().then(function (t) {
            throw new Error("Server returned HTTP " + resp.status + ": " + t.slice(0, 180));
          });
        }
        Theater.neon.online = true;
        Theater.neon.agyAvailable = true;
        syncHealthUI();

        const reader = resp.body && resp.body.getReader ? resp.body.getReader() : null;
        if (!reader) {
          return resp.text().then(function (txt) {
            handleNdjsonChunk(txt, bubble);
          });
        }
        const decoder = new TextDecoder("utf-8");
        let buf = "";

        function pump() {
          return reader.read().then(function (chunk) {
            if (chunk.done) {
              if (buf.trim()) handleNdjsonChunk(buf, bubble);
              return;
            }
            buf += decoder.decode(chunk.value, { stream: true });
            const lines = buf.split("\n");
            buf = lines.pop() || "";
            for (const line of lines) {
              if (line.trim()) handleNdjsonLine(line.trim(), bubble);
            }
            return pump();
          });
        }
        return pump();
      })
      .then(function () {
        setBusyState(false);
        Theater.neon.pendingAbort = null;
        if (!finalReceived && streamAccum.trim()) {
          renderSafeMarkdown(bubble.body, streamAccum.trim());
          Theater.neon.lastContextSig = pack.signature;
        }
      })
      .catch(function (err) {
        setBusyState(false);
        Theater.neon.pendingAbort = null;
        if (err && err.name === "AbortError") {
          renderSafeMarkdown(bubble.body, "*Request cancelled.*");
          return;
        }
        renderSafeMarkdown(
          bubble.body,
          "**Connection error:** " +
            String(err && err.message ? err.message : err) +
            "\n\nEnsure `scripts/serve_brain_imaging_observatory.py` is running locally."
        );
      });

    function handleNdjsonChunk(txt, bbl) {
      const parts = String(txt || "").split("\n");
      for (const ln of parts) {
        if (ln.trim()) handleNdjsonLine(ln.trim(), bbl);
      }
    }

    function handleNdjsonLine(line, bbl) {
      let ev;
      try {
        ev = JSON.parse(line);
      } catch (_e) {
        return;
      }
      if (ev.conversationId) {
        Theater.neon.conversationId = ev.conversationId;
      }
      if (ev.type === "status" && ev.message) {
        Theater.neon._baseStatus = ev.message;
      } else if (ev.type === "delta" && ev.delta) {
        streamAccum += ev.delta;
        renderSafeMarkdown(bbl.body, streamAccum);
        Theater.dom.chatMessages.scrollTop = Theater.dom.chatMessages.scrollHeight;
      } else if (ev.type === "result") {
        finalReceived = true;
        const ans = ev.answer || streamAccum;
        renderSafeMarkdown(bbl.body, ans);
        const dur = ev.durationSeconds ? ev.durationSeconds.toFixed(1) + "s" : "";
        bbl.meta.textContent = "Gemini 4 Neon" + (dur ? " · " + dur : "");
        Theater.neon.lastContextSig = pack.signature;
        Theater.neon.messages.push({ role: "user", text: question }, { role: "assistant", text: ans });
        Theater.dom.chatMessages.scrollTop = Theater.dom.chatMessages.scrollHeight;
      } else if (ev.type === "error") {
        finalReceived = true;
        renderSafeMarkdown(bbl.body, "**Error:** " + String(ev.error || "Unknown backend error"));
        Theater.dom.chatMessages.scrollTop = Theater.dom.chatMessages.scrollHeight;
      }
    }
  }

  function openAnalyst(opts) {
    if (!Theater.mounted) ensureShellMounted();
    Theater.analystOpen = true;
    Theater.dom.analystPanel.hidden = false;
    Theater.dom.root.classList.add("analyst-open");
    updateAskNeonBadge();
    checkNeonHealth(false);
    updateFraming(C.isScreenshot || C.forceReduced);
    if (Theater.glInst) Theater.glInst.renderNow();
    if (opts && opts.focusInput && Theater.dom.chatInput) {
      window.setTimeout(function () {
        if (Theater.dom.chatInput) Theater.dom.chatInput.focus();
      }, 60);
    }
  }

  function closeAnalyst() {
    Theater.analystOpen = false;
    if (Theater.dom.analystPanel) Theater.dom.analystPanel.hidden = true;
    if (Theater.dom.root) Theater.dom.root.classList.remove("analyst-open");
    updateAskNeonBadge();
    updateFraming(C.isScreenshot || C.forceReduced);
    if (Theater.glInst) Theater.glInst.renderNow();
  }

  function toggleAnalyst() {
    if (Theater.analystOpen) closeAnalyst();
    else openAnalyst({ focusInput: true });
  }

  // =========================================================================
  // 7. STAGE CONTROLS, REBUILD & LIFECYCLE
  // =========================================================================
  function renderStageControls(def) {
    const host = Theater.dom.ctrlHost;
    host.replaceChildren();
    Theater.controlNodes = {};
    const specs = def.controls ? def.controls(B, Theater.stageState) : [];

    for (const sp of specs) {
      const grp = el("div", { class: "control-group dock-ctrl-group" });
      if (sp.type === "range") {
        const curVal = Theater.stageState[sp.key];
        const valSpan = el("span", { class: "control-val", id: "tctrl-" + sp.key + "-val" }, sp.format ? sp.format(curVal) : String(curVal));
        const lbl = el("label", { for: "tctrl-" + sp.key }, sp.label);
        lbl.appendChild(valSpan);
        const inp = el("input", {
          id: "tctrl-" + sp.key,
          type: "range",
          min: String(sp.min),
          max: String(sp.max),
          step: String(sp.step),
          value: String(curVal),
        });
        inp.addEventListener("input", function () {
          const nv = parseFloat(inp.value);
          Theater.stageState[sp.key] = nv;
          valSpan.textContent = sp.format ? sp.format(nv) : String(nv);
          if (sp.onChangeState) sp.onChangeState(Theater.stageState, nv);
          if (sp.onUpdate && Theater.glInst) sp.onUpdate(Theater.glInst, nv);
          syncControlUI(def);
          rebuildActiveStage();
        });
        grp.appendChild(lbl);
        grp.appendChild(inp);
        Theater.controlNodes[sp.key] = { spec: sp, inp: inp, valSpan: valSpan };
      } else if (sp.type === "select") {
        grp.appendChild(el("label", { for: "tctrl-" + sp.key }, sp.label));
        const sel = el("select", { id: "tctrl-" + sp.key });
        for (const opt of sp.options) {
          const oEl = el("option", { value: opt.value }, opt.label);
          if (String(Theater.stageState[sp.key]) === String(opt.value)) oEl.selected = true;
          sel.appendChild(oEl);
        }
        sel.addEventListener("change", function () {
          Theater.stageState[sp.key] = sel.value;
          if (sp.onChangeState) sp.onChangeState(Theater.stageState, sel.value);
          syncControlUI(def);
          rebuildActiveStage();
        });
        grp.appendChild(sel);
        Theater.controlNodes[sp.key] = { spec: sp, sel: sel };
      } else if (sp.type === "segmented") {
        grp.appendChild(el("label", null, sp.label));
        const seg = el("div", {
          class: "segmented dock-segmented",
          style: sp.cols ? "grid-template-columns:repeat(" + sp.cols + ",minmax(0,1fr));" : "grid-template-columns:repeat(" + sp.options.length + ",minmax(0,1fr));",
        });
        const btns = [];
        for (const opt of sp.options) {
          const isOn = String(Theater.stageState[sp.key]) === String(opt.value);
          const b = el(
            "button",
            {
              type: "button",
              class: "seg-btn" + (isOn ? " active" : ""),
              "data-seg-val": opt.value,
              "aria-pressed": isOn ? "true" : "false",
            },
            opt.label
          );
          b.addEventListener("click", function () {
            const prevMode = Theater.stageState.mode;
            Theater.stageState[sp.key] = opt.value;
            if (sp.onChangeState) sp.onChangeState(Theater.stageState, opt.value);
            if (sp.key === "mode" && prevMode !== opt.value) {
              renderStageControls(def);
            } else {
              syncControlUI(def);
            }
            rebuildActiveStage();
          });
          seg.appendChild(b);
          btns.push(b);
        }
        grp.appendChild(seg);
        Theater.controlNodes[sp.key] = { spec: sp, btns: btns };
      } else if (sp.type === "toggle") {
        const isOn = Boolean(Theater.stageState[sp.key]);
        const b = el(
          "button",
          {
            type: "button",
            id: "tctrl-" + sp.key,
            class: "t-toggle-btn" + (isOn ? " active" : ""),
            "aria-pressed": isOn ? "true" : "false",
          },
          isOn ? sp.onText : sp.offText
        );
        b.addEventListener("click", function () {
          Theater.stageState[sp.key] = !Theater.stageState[sp.key];
          syncControlUI(def);
        });
        grp.appendChild(b);
        Theater.controlNodes[sp.key] = { spec: sp, btn: b };
      }
      host.appendChild(grp);
    }
  }

  function syncControlUI() {
    for (const [key, entry] of Object.entries(Theater.controlNodes)) {
      const sp = entry.spec;
      const val = Theater.stageState[key];
      if (sp.type === "range" && entry.inp) {
        entry.inp.value = String(val);
        if (entry.valSpan) entry.valSpan.textContent = sp.format ? sp.format(val) : String(val);
      } else if (sp.type === "select" && entry.sel) {
        entry.sel.value = String(val);
      } else if (sp.type === "segmented" && entry.btns) {
        for (const b of entry.btns) {
          const on = b.getAttribute("data-seg-val") === String(val);
          b.classList.toggle("active", on);
          b.setAttribute("aria-pressed", on ? "true" : "false");
        }
      } else if (sp.type === "toggle" && entry.btn) {
        const on = Boolean(val);
        entry.btn.classList.toggle("active", on);
        entry.btn.setAttribute("aria-pressed", on ? "true" : "false");
        entry.btn.textContent = on ? sp.onText : sp.offText;
      }
    }
  }

  function rebuildActiveStage() {
    const def = STAGES[Theater.currentSlug];
    const glInst = Theater.glInst;
    if (!def || !glInst) return;

    // Preserve ALL selected probe IDs across stage parameter rebuilds so coordinates/telemetry update live!
    const prevIds = Theater.selectedProbes.map(function (p) { return p.id; });
    const stateClone = Object.assign({}, Theater.stageState);
    glInst.rebuild(stateClone);

    if (prevIds.length > 0 && glInst.state && glInst.state.probes) {
      const byId = new Map();
      for (const pr of glInst.state.probes) {
        byId.set(pr.id, pr);
      }
      const refreshed = [];
      for (const id of prevIds) {
        if (byId.has(id)) refreshed.push(byId.get(id));
      }
      Theater.selectedProbes = refreshed;
      syncPinnedAlias();
      if (refreshed.length > 0) glInst.renderNow();
    }

    Theater.dom.dockPtsBadge.textContent = glInst.particleCount.toLocaleString() + " glowing dots";
    if (def.metrics) {
      C.setMetrics(Theater.dom.metGrid, def.metrics(B, Theater.stageState, glInst));
    }
    updateAskNeonBadge();
    renderProbeCard();
  }

  function loadStage(slug, seedState) {
    if (!STAGES[slug]) slug = ORDER[0];
    const def = STAGES[slug];
    Theater.currentSlug = slug;
    Theater.hoveredHit = null;
    Theater.selectedProbes = [];
    syncPinnedAlias();
    Theater.stageState = Object.assign({}, def.defaultState(B), seedState || {});

    const glInst = ensureGLInitialized();
    const aspect = (window.innerWidth || 1440) / Math.max(1, window.innerHeight || 900);
    const mobileDistBoost = aspect < 0.85 ? clamp(1.08 / Math.max(0.42, aspect), 1.0, 2.35) : 1.0;

    glInst.applyStageConfig(
      Object.assign({}, def.camera, {
        dist: def.camera.dist * mobileDistBoost,
        maxDist: Math.max(def.camera.maxDist || 9.5, def.camera.dist * mobileDistBoost * 1.8),
        fogFar: (def.camera.fogFar || 7.8) * Math.max(1.0, mobileDistBoost * 0.95),
        onBuild: function (geo, st, time) {
          def.build(geo, st, time, true);
        },
        onHud: function (ctx, inst, st) {
          def.hud(ctx, inst, st, true);
        },
      }),
      true
    );
    glInst.autoOrbitEnabled = Boolean(def.camera.autoSpin && !C.forceReduced && !C.isScreenshot);
    Theater.dom.orbitBtn.classList.toggle("active", glInst.autoOrbitEnabled);
    Theater.dom.orbitBtn.setAttribute("aria-pressed", glInst.autoOrbitEnabled ? "true" : "false");

    // Reset optical multipliers cleanly per stage
    glInst.bloomMult = 1.0;
    glInst.exposureMult = 1.0;
    glInst.pointScaleMult = 1.0;
    Theater.dom.bloomCtrl.inp.value = "1";
    Theater.dom.bloomCtrl.valSpan.textContent = "1.00x";
    Theater.dom.expCtrl.inp.value = "1";
    Theater.dom.expCtrl.valSpan.textContent = "1.00x";
    Theater.dom.ptCtrl.inp.value = "1";
    Theater.dom.ptCtrl.valSpan.textContent = "1.00x";

    // Update top bar & dock chrome
    Theater.dom.stepCount.textContent = def.num + " / 12";
    Theater.dom.viewSelect.value = slug;
    Theater.dom.dockBadge.textContent = "VIEW " + def.num + " / 12 · " + def.chapterTag;
    Theater.dom.dockTitle.textContent = def.title;
    Theater.dom.dockTakeaway.textContent = def.takeaway;
    if (isStandalone) {
      Theater.dom.backBtn.setAttribute("href", "../index.html#" + def.chapterId);
      document.title = def.num + " · " + def.title + " — Inside an AI's Mind";
      if (isHttpOrigin()) {
        try {
          window.history.replaceState(null, "", "./" + slug + ".html" + window.location.search);
        } catch (_e) {
          // Ignore restricted history updates
        }
      }
    } else if (isHttpOrigin()) {
      try {
        const u = new URL(window.location.href);
        u.searchParams.set("view", slug);
        window.history.replaceState(null, "", u.pathname + u.search + u.hash);
      } catch (_e) {
        // Ignore restricted history updates
      }
    }

    renderStageControls(def);
    glInst.resize();
    updateFraming(true);
    rebuildActiveStage();
    updateZoomReadout(glInst);
  }

  function stepStage(delta) {
    const idx = ORDER.indexOf(Theater.currentSlug);
    const nextIdx = (idx + delta + ORDER.length) % ORDER.length;
    loadStage(ORDER[nextIdx], null);
  }

  function toggleAutoOrbit() {
    if (!Theater.glInst) return;
    Theater.glInst.autoOrbitEnabled = !Theater.glInst.autoOrbitEnabled;
    if (Theater.glInst.autoOrbitEnabled && !Theater.glInst.opts.autoSpin) {
      Theater.glInst.opts.autoSpin = 0.065;
    }
    Theater.dom.orbitBtn.classList.toggle("active", Theater.glInst.autoOrbitEnabled);
    Theater.dom.orbitBtn.setAttribute("aria-pressed", Theater.glInst.autoOrbitEnabled ? "true" : "false");
  }

  function toggleDock() {
    Theater.dockCollapsed = !Theater.dockCollapsed;
    Theater.dom.root.classList.toggle("dock-collapsed", Theater.dockCollapsed);
    Theater.dom.dockToggleBtn.classList.toggle("active", !Theater.dockCollapsed);
    Theater.dom.dockToggleBtn.setAttribute("aria-pressed", Theater.dockCollapsed ? "false" : "true");
    updateFraming(C.isScreenshot || C.forceReduced);
    if (Theater.glInst) Theater.glInst.renderNow();
  }

  function setCinemaMode(on) {
    Theater.cinemaMode = Boolean(on);
    Theater.dom.root.classList.toggle("cinema-mode", Theater.cinemaMode);
    Theater.dom.cinemaBtn.classList.toggle("active", Theater.cinemaMode);
    if (Theater.glInst) {
      Theater.glInst.cinemaMode = Theater.cinemaMode;
    }
    updateFraming(C.isScreenshot || C.forceReduced);
    if (Theater.glInst) Theater.glInst.renderNow();
  }

  function toggleCinema() {
    setCinemaMode(!Theater.cinemaMode);
  }

  function export4K() {
    const def = STAGES[Theater.currentSlug];
    if (!Theater.glInst || !def) return;
    const btn = Theater.dom.snapBtn;
    btn.textContent = "Saving 4K…";
    btn.disabled = true;
    window.requestAnimationFrame(function () {
      Theater.glInst.capture4KSnapshot(def.slug + "-4k.png", def.title, function (ok) {
        btn.disabled = false;
        btn.textContent = ok ? "Saved 4K ✓" : "Save 4K";
        window.setTimeout(function () { btn.textContent = "Save 4K"; }, 1800);
      });
    });
  }

  function tickTheater(ts) {
    if (!Theater.openFlag) {
      Theater.rafId = 0;
      return;
    }
    const dt = Theater.lastTs ? Math.min(0.05, (ts - Theater.lastTs) * 0.001) : 0.016;
    Theater.lastTs = ts;
    const inst = Theater.glInst;
    if (inst && inst.gl) {
      let needsRebuild = false;
      if (inst.opts.autoSpin && inst.autoOrbitEnabled && !inst.isLassoActive && !C.forceReduced && !C.isScreenshot) {
        inst.targetYaw += inst.opts.autoSpin * dt;
      }
      inst.yaw += (inst.targetYaw - inst.yaw) * 0.14;
      inst.pitch += (inst.targetPitch - inst.pitch) * 0.14;
      inst.dist += (inst.targetDist - inst.dist) * 0.16;
      inst.pan[0] += (inst.targetPan[0] - inst.pan[0]) * 0.18;
      inst.pan[1] += (inst.targetPan[1] - inst.pan[1]) * 0.18;
      inst.pan[2] += (inst.targetPan[2] - inst.pan[2]) * 0.18;
      inst.viewShiftX += (inst.targetShiftX - inst.viewShiftX) * 0.18;
      inst.viewShiftY += (inst.targetShiftY - inst.viewShiftY) * 0.18;
      inst.time += dt;

      if (!C.forceReduced && !C.isScreenshot) {
        if (Theater.currentSlug === "07-so4-hopf-geodesic-bridge" && Theater.stageState.autoSweep) {
          Theater.stageState.tVal = 0.5 - 0.5 * Math.cos(inst.time * 0.9);
          syncControlUI();
          needsRebuild = true;
        } else if (Theater.currentSlug === "09-uncollapsed-sideband-chamber" && Theater.stageState.autoPlay) {
          Theater.stageState.p = (Theater.stageState.p + dt * 0.12) % 1.0;
          syncControlUI();
          needsRebuild = true;
        }
      }
      if (needsRebuild) {
        rebuildActiveStage();
      } else {
        inst.renderNow();
      }
    }
    Theater.rafId = window.requestAnimationFrame(tickTheater);
  }

  Theater.open = function (slug, seedState, openOpts) {
    ensureShellMounted();
    Theater.openFlag = true;
    Theater.dom.root.hidden = false;
    document.body.classList.add("theater-open");
    if (!isStandalone && window.__SET_ESSAY_GL_PAUSED__) {
      window.__SET_ESSAY_GL_PAUSED__(true);
    }
    loadStage(slug || ORDER[0], seedState || null);

    if (C.params.get("cinema") === "1") {
      setCinemaMode(true);
    }
    if (C.params.has("probe")) {
      const pIdx = parseInt(C.params.get("probe") || "0", 10);
      const probes = (Theater.glInst && Theater.glInst.state && Theater.glInst.state.probes) || [];
      if (probes[pIdx]) {
        setSelectedProbes([probes[pIdx]]);
      }
    }
    if (openOpts && openOpts.selectMode) {
      setSelectionMode(true);
    }
    if ((openOpts && openOpts.openAnalyst) || C.params.get("ask") === "1") {
      openAnalyst({ focusInput: false });
    }
    if (isHttpOrigin() && !C.isScreenshot) {
      checkNeonHealth(false);
    }

    if (!Theater.rafId && !C.forceReduced && !C.isScreenshot) {
      Theater.lastTs = 0;
      Theater.rafId = window.requestAnimationFrame(tickTheater);
    }
  };

  Theater.close = function () {
    if (isStandalone || !Theater.openFlag) return;
    abortPendingQuery();
    if (Theater.analystOpen) closeAnalyst();
    if (Theater.selectionMode) setSelectionMode(false);
    Theater.openFlag = false;
    if (Theater.cinemaMode) setCinemaMode(false);
    Theater.dom.root.hidden = true;
    document.body.classList.remove("theater-open");
    if (Theater.rafId) {
      window.cancelAnimationFrame(Theater.rafId);
      Theater.rafId = 0;
    }
    if (window.__SET_ESSAY_GL_PAUSED__) {
      window.__SET_ESSAY_GL_PAUSED__(false);
    }
    if (isHttpOrigin()) {
      try {
        const u = new URL(window.location.href);
        if (u.searchParams.has("view")) {
          u.searchParams.delete("view");
          window.history.replaceState(null, "", u.pathname + u.search + u.hash);
        }
      } catch (_e) {
        // Ignore history restrictions
      }
    }
  };

  Theater.isOpen = function () { return Theater.openFlag; };
  Theater.setCinemaMode = setCinemaMode;
  Theater.loadStage = loadStage;
  Theater.stepStage = stepStage;
  Theater.export4K = export4K;
  Theater.setSelectionMode = setSelectionMode;
  Theater.toggleSelectionMode = toggleSelectionMode;
  Theater.setSelectedProbes = setSelectedProbes;
  Theater.getSelectedProbes = function () { return Theater.selectedProbes.slice(); };
  Theater.clearSelection = clearSelection;
  Theater.expandNearestNeighbors = expandNearestNeighbors;
  Theater.openAnalyst = openAnalyst;
  Theater.closeAnalyst = closeAnalyst;
  Theater.toggleAnalyst = toggleAnalyst;
  Theater.sendNeonQuestion = sendNeonQuestion;
  Theater.resetNeonThread = resetNeonThread;
  Theater.renderSafeMarkdown = renderSafeMarkdown;
  Theater.pinProbeByIndex = function (idx) {
    const probes = (Theater.glInst && Theater.glInst.state && Theater.glInst.state.probes) || [];
    if (probes[idx]) {
      setSelectedProbes([probes[idx]]);
      return probes[idx];
    }
    return null;
  };

  window.__MAXIMAL_THEATER__ = Theater;
  window.__RENDER_THEATER_GL__ = function () {
    if (Theater.glInst) {
      Theater.glInst.resize();
      updateFraming(true);
      Theater.glInst.snapCamera();
      Theater.glInst.renderNow();
    }
  };

  // Auto-boot standalone views/<slug>.html immediately
  if (isStandalone) {
    const slug = document.body.getAttribute("data-theater-view");
    Theater.open(slug, null);
    if (C.isScreenshot) {
      window.requestAnimationFrame(function () {
        window.__RENDER_THEATER_GL__();
        window.requestAnimationFrame(function () {
          window.__RENDER_THEATER_GL__();
          document.body.id = "screenshot-ready";
          document.body.dataset.qaReady = "true";
        });
      });
    }
  }
})();
