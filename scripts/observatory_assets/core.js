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
