/* Lifted from topography/plate03/index.html by scripts/lift_relief_page.py; do not edit by hand. Bindings changed are listed in that script. */
"use strict";
const T = window.TOPO;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- theme-aware palette for canvases ---------- */
let P = {};
function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  const g = n => cs.getPropertyValue(n).trim();
  P = { paper: g("--paper"), paper2: g("--paper-2"), ink: g("--ink"), ink2: g("--ink-2"), rule: g("--rule"),
        contour: g("--contour"), water: g("--water"), revise: g("--revise"),
        s: [1, 2, 3, 4, 5, 6, 7, 8].map(i => g("--s" + i)) };
}
const draws = [];
function redrawAll() { readPalette(); draws.forEach(f => f()); }
function fit(cv) {
  const dpr = Math.min(2, window.devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`;
}

/* ---------- tooltip ---------- */
const tipEl = $("#tip");
function tip(html, e) {
  tipEl.innerHTML = html; tipEl.classList.add("on");
  const r = tipEl.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 12;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 12;
  tipEl.style.left = Math.max(6, x) + "px"; tipEl.style.top = Math.max(6, y) + "px";
}
const untip = () => tipEl.classList.remove("on");

function seg(el, onPick) {
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b));
    onPick(b.dataset.v);
  });
}

const A = T.table, C = A.cases, N = C.length, RL = A.relief;
const Qn = C.map(c => { const n = Math.hypot(...c.q); return c.q.map(v => v / n); });
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function twinsOf(i, k = 3) {
  const out = [];
  for (let j = 0; j < N; j++) if (C[j].d !== C[i].d) out.push([dot(Qn[i], Qn[j]), j]);
  return out.sort((a, b) => b[0] - a[0]).slice(0, k);
}

/* The relief has two halves. The model says where the cases stand and how high the land is; it is
   rebuilt only when the ground, the morph or the colouring changes. The view is a hand-written
   painter's projection of that model, redone on every turn of the camera. Canvas 2D only, so
   there is nothing to download and the flat sheet is the same model seen from straight above. */
const GXN = RL.grid[0], GYN = RL.grid[1], NODES = GXN * GYN, NCX = GXN - 1, NCY = GYN - 1, CELL = 1 / NCX, SH = NCY * CELL;
const BW = RL.bw, VS = RL.vscale, CONTOUR = RL.contour, INDEX = RL.index, PIN = 0.016, SLAB = 0.022, PERSP = 0.34;
const TILT_MIN = 0.21, TILT_MAX = Math.PI / 2, VIEW0 = { az: -0.36, tilt: 0.68, zoom: 1, tx: 0.5, ty: SH / 2, m: 0 };
const FIELD_SHORT = A.domains.map(d => /Software/.test(d) ? "Software" : /PowerGrid/.test(d) ? "Power grid" : d.split(" ")[0]);
const MECH_SHORT = A.elements.map(e => e.name.split(" ").pop());
const KEYNAME = { a: "mechanism", d: "field" };
const coarse = matchMedia("(pointer: coarse)").matches;   // a touch screen is the main pointer
const S3 = { t: 1, by: "a", iso: -1, sel: 0, hover: -1, el: 0, kind: "backfire", ground: "nb", plan: false, links: false, traps: false, bad: false,
             view: { ...VIEW0 }, saved: { ...VIEW0 }, perf: { model: 0, draw: 0 },
             hit: new Float32Array(2 * N), foot: new Float32Array(2 * N), dep: new Float32Array(N), vis: new Uint8Array(N), ord: Uint16Array.from({ length: N }, (_, i) => i) };
if (S3.plan) Object.assign(S3.view, { az: 0, tilt: TILT_MAX, m: 1 });
{ // open on an unseen engineering case whose three closest twins share its mechanism across three fields
  let pick = C.findIndex(c => c.sp === 2);
  for (let i = 0; i < N; i++) { if (C[i].sp !== 2) continue; const tw = twinsOf(i);
    if (tw.every(t => C[t[1]].a === C[i].a) && new Set(tw.map(t => C[t[1]].d)).size === 3) { pick = i; break; } }
  S3.sel = pick; S3.el = C[pick].a;
}

/* ---------- model: positions, heights, sea level ---------- */
function seaAt(g, t) {            // measured at five steps of the morph, straight lines between them
  const st = RL.steps, se = RL.sea[g];
  for (let i = 1; i < st.length; i++) if (t <= st[i]) return se[i - 1] + (se[i] - se[i - 1]) * (t - st[i - 1]) / (st[i] - st[i - 1]);
  return se[se.length - 1];
}
function densities(pos) {         // for every grid node and category: cases inside the sampling circle, nearer ones counting more
  const Dd = new Float32Array(8 * NODES), Da = new Float32Array(8 * NODES), r = 3 * BW, r2 = r * r, inv = 1 / (2 * BW * BW);
  for (let i = 0; i < N; i++) {
    const px = pos[2 * i], py = pos[2 * i + 1], od = C[i].d * NODES, oa = C[i].a * NODES;
    const i0 = Math.max(0, Math.ceil((px - r) / CELL)), i1 = Math.min(NCX, Math.floor((px + r) / CELL));
    const j0 = Math.max(0, Math.ceil((py - r) / CELL)), j1 = Math.min(NCY, Math.floor((py + r) / CELL));
    for (let j = j0; j <= j1; j++) {
      const dy = j * CELL - py, dy2 = dy * dy, row = j * GXN;
      for (let x = i0; x <= i1; x++) { const dx = x * CELL - px, d2 = dx * dx + dy2; if (d2 > r2) continue; const wt = Math.exp(-d2 * inv); Dd[od + row + x] += wt; Da[oa + row + x] += wt; }
    }
  }
  return { d: Dd, a: Da };
}
function surface(D, key, sea, pos) {
  const top = new Float32Array(NODES), win = new Int8Array(NODES), peak = Array.from({ length: 8 }, () => ({ h: 0, n: -1 }));
  for (let n = 0; n < NODES; n++) {     // height: the leading category's count
    let b = 0, bv = D[n];
    for (let c = 1; c < 8; c++) { const v = D[c * NODES + n]; if (v > bv) { bv = v; b = c; } }
    top[n] = bv; win[n] = b; if (bv > peak[b].h) { peak[b].h = bv; peak[b].n = n; }
  }
  const seen = new Uint8Array(NODES), stack = new Int32Array(NODES), isles = [];
  for (let s = 0; s < NODES; s++) {     // islands: land above the sea led by one category, joined edge to edge
    if (seen[s] || !(top[s] > sea)) continue;
    const c = win[s], isle = { c, n: s, h: top[s], size: 0 }; let sp = 0; stack[sp++] = s; seen[s] = 1;
    while (sp) {
      const n = stack[--sp], x = n % GXN; isle.size++; if (top[n] > isle.h) { isle.h = top[n]; isle.n = n; }
      for (let q = 0; q < 4; q++) {
        const m = q === 0 ? (x > 0 ? n - 1 : -1) : q === 1 ? (x < NCX ? n + 1 : -1) : q === 2 ? n - GXN : n + GXN;
        if (m >= 0 && m < NODES && !seen[m] && top[m] > sea && win[m] === c) { seen[m] = 1; stack[sp++] = m; }
      }
    }
    isles.push(isle);
  }
  let own = 0, max = 0;                 // cases standing on land that their own category leads
  for (let i = 0; i < N; i++) { const n = Math.round(pos[2 * i + 1] / CELL) * GXN + Math.round(pos[2 * i] / CELL); if (top[n] > sea && win[n] === C[i][key]) own++; }
  peak.forEach(p => { if (p.h > max) max = p.h; });
  const hills = isles.filter(o => o.h - sea >= CONTOUR);               // a hill is an island at least one contour high; anything lower is an islet
  return { key, sea, D, top, win, peak, isles, hills: hills.length, hillGroups: new Set(hills.map(o => o.c)).size, own: own / N, above: peak.filter(p => p.h > sea).length, max, zmax: Math.max(0, max - sea) * VS, geom: null, pz: null };
}
function groundZ(sf, x, y) {            // drawn height of the land at a point; the sea is zero
  const fx = Math.min(NCX - 1e-6, Math.max(0, x / CELL)), fy = Math.min(NCY - 1e-6, Math.max(0, y / CELL)), i = fx | 0, j = fy | 0, a = fx - i, b = fy - j, n = j * GXN + i, t = sf.top;
  const hgt = (t[n] * (1 - a) + t[n + 1] * a) * (1 - b) + (t[n + GXN] * (1 - a) + t[n + GXN + 1] * a) * b - sf.sea;
  return hgt > 0 ? hgt * VS : 0;
}
function geometry(sf) {                 // one facet per grid cell above the sea, cut at the coast, with its contour lines
  if (sf.geom) return sf.geom;
  const { D, top, sea } = sf, at = new Int32Array(NCX * NCY).fill(-1), cells = [], X4 = [0, 1, 1, 0], Y4 = [0, 0, 1, 1], r = [0, 0, 0, 0], nn = [0, 0, 0, 0];
  const sx = new Float32Array(NODES), sy = new Float32Array(NODES);       // slope of the drawn surface at every node
  for (let j = 0; j < GYN; j++) for (let i = 0; i < GXN; i++) { const n = j * GXN + i, i0 = Math.max(0, i - 1), i1 = Math.min(NCX, i + 1), j0 = Math.max(0, j - 1), j1 = Math.min(NCY, j + 1);
    sx[n] = (top[j * GXN + i1] - top[j * GXN + i0]) / ((i1 - i0) * CELL) * VS; sy[n] = (top[j1 * GXN + i] - top[j0 * GXN + i]) / ((j1 - j0) * CELL) * VS; }
  for (let j = 0; j < NCY; j++) for (let i = 0; i < NCX; i++) {
    const n0 = j * GXN + i; nn[0] = n0; nn[1] = n0 + 1; nn[2] = n0 + GXN + 1; nn[3] = n0 + GXN;
    for (let q = 0; q < 4; q++) r[q] = top[nn[q]] - sea;
    const hi = Math.max(r[0], r[1], r[2], r[3]), lo = Math.min(r[0], r[1], r[2], r[3]);
    if (hi <= 0) continue;
    const v = [], exits = [], lines = [];
    const edge = (q, f, z) => { const q2 = (q + 1) & 3; v.push((i + X4[q] + f * (X4[q2] - X4[q])) * CELL, (j + Y4[q] + f * (Y4[q2] - Y4[q])) * CELL, z); };
    for (let q = 0; q < 4; q++) {
      const a = r[q], b = r[(q + 1) & 3];
      if (a > 0) v.push((i + X4[q]) * CELL, (j + Y4[q]) * CELL, a * VS);
      if ((a > 0) !== (b > 0)) { if (a > 0) exits.push(v.length / 3); edge(q, a / (a - b), 0); }
    }
    const nv = v.length / 3;
    for (const e of exits) { const f = 3 * ((e + 1) % nv); lines.push(v[3 * e], v[3 * e + 1], 0, v[f], v[f + 1], 0, 2); }       // coast
    for (let lev = Math.ceil((sea + Math.max(lo, 0) + 1e-6) / CONTOUR) * CONTOUR; lev - sea < hi; lev += CONTOUR) {       // contours
      const l = lev - sea, z = l * VS, c = [], kind = lev % INDEX === 0 ? 1 : 0;
      for (let q = 0; q < 4; q++) { const a = r[q], b = r[(q + 1) & 3], q2 = (q + 1) & 3; if ((a > l) !== (b > l)) { const f = (a - l) / (a - b); c.push((i + X4[q] + f * (X4[q2] - X4[q])) * CELL, (j + Y4[q] + f * (Y4[q2] - Y4[q])) * CELL); } }
      if (c.length === 4) lines.push(c[0], c[1], z, c[2], c[3], z, kind);
      else if (c.length === 8) { const o = r[0] > l ? [6, 0, 2, 4] : [0, 2, 4, 6]; lines.push(c[o[0]], c[o[0] + 1], z, c[o[1]], c[o[1] + 1], z, kind, c[o[2]], c[o[2] + 1], z, c[o[3]], c[o[3] + 1], z, kind); }
    }
    let cat = 0, cb = -1, cat2 = 0, cb2 = -1;                               // the leading category in this cell, and the runner-up
    for (let c = 0; c < 8; c++) { const o = c * NODES, s = D[o + nn[0]] + D[o + nn[1]] + D[o + nn[2]] + D[o + nn[3]]; if (s > cb) { cb2 = cb; cat2 = cat; cb = s; cat = c; } else if (s > cb2) { cb2 = s; cat2 = c; } }
    const q4 = Math.pow(cb2 / cb, 4), blend = q4 / (1 + q4);                // 0 where one category leads clearly, one half where two tie
    const gx = (sx[nn[0]] + sx[nn[1]] + sx[nn[2]] + sx[nn[3]]) / 4, gy = (sy[nn[0]] + sy[nn[1]] + sy[nn[2]] + sy[nn[3]]) / 4;
    const lit = (0.653 * gx - 0.271 * gy + Math.SQRT1_2) / Math.sqrt(gx * gx + gy * gy + 1) / Math.SQRT1_2;   // light from the sheet's west-north-west, 45 degrees up
    at[j * NCX + i] = cells.length;
    cells.push({ v: Float32Array.from(v), n: nv, lines: lines.length ? Float32Array.from(lines) : null, cat, cat2, blend, lit, lift: Math.min(1, Math.max(0, (r[0] + r[1] + r[2] + r[3]) / 4) / RL.maxRise) });
  }
  return sf.geom = { cells, at };
}
function pinFeet(sf, pos) {
  if (!sf.pz) { sf.pz = new Float32Array(N); for (let i = 0; i < N; i++) sf.pz[i] = groundZ(sf, pos[2 * i], pos[2 * i + 1]); }
  return sf.pz;
}
const ENDS = {};
let M3 = null;
function modelAt(g, t) {
  const P0 = RL.pos[g][0], P1 = RL.pos[g][1], pos = new Float32Array(2 * N);
  for (let i = 0; i < N; i++) { pos[2 * i] = P0[i][0] + (P1[i][0] - P0[i][0]) * t; pos[2 * i + 1] = P0[i][1] + (P1[i][1] - P0[i][1]) * t; }
  const D = densities(pos), sea = seaAt(g, t);
  return { g, t, pos, sea, d: surface(D.d, "d", sea, pos), a: surface(D.a, "a", sea, pos) };
}
function endsOf(g) {                    // the two surveyed ends, checked against the figures the build script printed
  if (ENDS[g]) return ENDS[g];
  ENDS[g] = [modelAt(g, 0), modelAt(g, 1)];
  ENDS[g].forEach((mo, e) => ["d", "a"].forEach(k => {
    const b = RL.ends[g][e][k], s = mo[k];
    if (s.above !== b.above || s.isles.length !== b.islands || s.hills !== b.hills || s.hillGroups !== b.hillGroups || Math.abs(s.own - b.own) > 1e-3 || s.peak.some((p, c) => Math.abs(p.h - b.summits[c]) > 0.06)) {
      S3.bad = true; console.warn("relief: page and build disagree", g, e, k, s.above, b.above, s.isles.length, b.islands, s.own, b.own);
    }
  }));
  return ENDS[g];
}
function model() {
  if (!M3 || M3.g !== S3.ground || M3.t !== S3.t) {
    const t0 = performance.now();
    M3 = S3.t === 0 || S3.t === 1 ? endsOf(S3.ground)[S3.t] : modelAt(S3.ground, S3.t);
    S3.perf.model = performance.now() - t0;
  }
  return M3;
}

const hex3 = hx => { const n = parseInt(hx.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
const mix3 = (a, b, f) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
const css3 = c => `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;
let K3 = null;
function inks() {
  const sig = P.paper + P.ink + P.water + P.s.join("");
  if (K3 && K3.sig === sig) return K3;
  const paper = hex3(P.paper), ink = hex3(P.ink), dark = paper[0] + paper[1] + paper[2] < 380;
  return K3 = { sig, dark, paper, cat: P.s.map(hex3), grey: mix3(paper, hex3(P.ink2), 0.55), sea: css3(mix3(paper, hex3(P.water), dark ? 0.2 : 0.13)),
                shade: dark ? [3, 6, 8] : ink, glint: dark ? mix3(paper, [255, 255, 255], 0.8) : [255, 255, 255],
                slab: [css3(mix3(paper, ink, dark ? 0.1 : 0.12)), css3(mix3(paper, ink, dark ? 0.18 : 0.22))] };
}
function landColour(K, cell, iso) {     // tint by the leading category (blended where two run close), deeper with height, then lit or shaded
  const ink = c => iso >= 0 && c !== iso ? K.grey : K.cat[c], hue = cell.blend > 0.02 ? mix3(ink(cell.cat), ink(cell.cat2), cell.blend) : ink(cell.cat);
  const base = mix3(K.paper, hue, (iso >= 0 && cell.cat !== iso ? 0.3 : 0.36) + 0.4 * cell.lift);
  return css3(cell.lit < 1 ? mix3(base, K.shade, Math.min(0.5, (1 - cell.lit) * 0.62)) : mix3(base, K.glint, Math.min(0.45, (cell.lit - 1) * 0.8)));
}
function paint(G, K, iso) {
  const slot = iso < 0 ? "plain" : "iso", sig = K.sig + iso;
  if (!G[slot] || G[slot].sig !== sig) G[slot] = { sig, col: G.cells.map(c => landColour(K, c, iso)) };
  return G[slot].col;
}

function camOf(w, h) {            // the map is framed inside the part of the window that no panel covers
  const v = S3.view, g = S3.stage || [0, 0, w, h], sw = g[2], sh = g[3];
  const rel = Math.min((sw < 480 ? 1.02 : 0.74) * sw, 1.3 * sh), pl = Math.min(sw - 44, (sh - 44) / SH);
  return { ca: Math.cos(v.az), sa: Math.sin(v.az), st: Math.sin(v.tilt), ct: Math.cos(v.tilt), k: PERSP * (1 - v.m),
           S: ((1 - v.m) * rel + v.m * pl) * v.zoom, cx: g[0] + sw / 2, cy: g[1] + sh * (0.54 - 0.04 * v.m), tx: v.tx, ty: v.ty };
}
function groundAt(c, sx, sy) {          // the point of the sea plane under a screen position
  const a = (sx - c.cx) / c.S, b = (c.cy - sy) / c.S, den = c.st - b * c.k * c.ct;
  if (den < 0.05) return null;
  const v = b / den, u = a * (1 + c.k * v * c.ct);
  return [c.tx + u * c.ca - v * c.sa, c.ty + u * c.sa + v * c.ca];
}
function occluded(sf, x, y, z, ex, ey, ez) {   // does land stand between this point and the eye?
  let dx = ex - x, dy = ey - y, dz = ez - z; const len = Math.hypot(dx, dy, dz); dx /= len; dy /= len; dz /= len;
  if (dz < 0.03) return false;
  const lid = sf.zmax + 1e-4, ds = CELL * 0.8;
  for (let s = ds * 2; ; s += ds) {
    const px = x + dx * s, py = y + dy * s, pz = z + dz * s;
    if (pz > lid || px <= 0 || px >= 1 || py <= 0 || py >= SH) return false;
    if (groundZ(sf, px, py) > pz + 0.0015) return true;
  }
}
const niceStep = r => { const p = Math.pow(10, Math.floor(Math.log10(r))), f = r / p; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p; };

function lay(sf, brief) {               // plain words for what stands above the sea
  const low = sf.isles.length - sf.hills, kind = KEYNAME[sf.key], islets = low ? `${low} islet${low > 1 ? "s" : ""}` : "";
  if (!sf.hills) return low ? `no hills, ${islets}` + (brief ? "" : " under one contour high") : "no land above the sea";
  const hills = `${sf.hills} hill${sf.hills > 1 ? "s" : ""}` + (sf.hills === 8 && sf.hillGroups === 8 ? `, one per ${kind}` : brief ? `, ${sf.hillGroups} of 8 ${kind}s` : ` for ${sf.hillGroups} of 8 ${kind}s`);
  return brief ? hills : hills + `, highest ${Math.round(sf.max)}` + (low ? `, and ${islets} under one contour` : "");
}
