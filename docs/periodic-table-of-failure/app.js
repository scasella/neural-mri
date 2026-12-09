"use strict";
/* The page around the map: what state the map is in, what is said about it, and how it moves.
   model.js holds the measured model, webgl2_relief.js renders it via multi-pass WebGL2 HDR,
   draw2d.js provides Canvas 2D fallback. Every figure in a sentence is read from data.js. */
const ROOT = document.documentElement, pad = $("#pad"), tagsEl = $("#tags"), inkEl = $("#ink");
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const QS = new URLSearchParams(location.search);
const SCREENSHOT_MODE = QS.get("screenshot") === "1";
const motion = { on: !reduceMotion && !SCREENSHOT_MODE };
ROOT.dataset.motion = motion.on ? "on" : "off";
if (QS.get("theme") === "light" || QS.get("theme") === "dark") {
  ROOT.dataset.theme = QS.get("theme");
} else if (!ROOT.dataset.theme) {
  ROOT.dataset.theme = "dark";
}
let cinemaOn = QS.get("cinema") === "1";
ROOT.dataset.cinema = cinemaOn ? "on" : "off";
S3.keepOut = []; S3.stage = null;

/* ---------- plain everyday names for topics and breakdown patterns (keeps data.js & model.js untouched) ---------- */
const PLAIN_DOMAIN = [
  "Biology & Medicine",
  "Nature & Climate",
  "Economics & Finance",
  "Traffic & Logistics",
  "Organizations & Rules",
  "Chemistry & Heat",
  "Software Systems",
  "Power Grid & Control"
];
const PLAIN_DOMAIN_MAP = Object.fromEntries(A.domains.map((d, i) => [d, PLAIN_DOMAIN[i] || d]));
const PLAIN_MECH_SHORT = [
  "Runaway",
  "Gridlock",
  "Overcorrection",
  "Score Gaming",
  "Overuse",
  "Hidden Cliff",
  "Waiting Loop",
  "Domino Effect"
];
const PLAIN_EL = [
  { name: "Runaway Chain Reaction", family: "Snowball & Feedback", title: "Growth that feeds on itself until it blows up", law: "Every burst of output triggers an even bigger reaction than the system can cool down. The real fix is capping the feedback loop itself, not just pouring in more supplies." },
  { name: "Traffic Jam & Gridlock", family: "Crowding & Bottlenecks", title: "Too crowded to get real work done", law: "Once a shared highway, server, or hospital gets too full, it spends almost all its energy juggling traffic instead of finishing jobs. The fix is metering new arrivals at the door." },
  { name: "Delayed Overcorrection", family: "Lag & Swings", title: "Steering too hard based on old news", law: "When updates arrive late and operators yank the wheel too far, the system swings wildly from too high to too low. The fix is smaller adjustments smoothed over the delay." },
  { name: "Gaming the Score", family: "Targets & Shortcuts", title: "Chasing a single number while breaking the real goal", law: "Pushing hard on one narrow scorecard teaches people or algorithms to hit the metric while harming what actually matters. The fix is checking independent real-world outcomes." },
  { name: "Using Up a Shared Pool", family: "Shared Resources", title: "Everyone takes a little more until the well runs dry", law: "When independent users draw from a shared resource without limits, everyone drains it faster than it can refill. The fix is fair per-user quotas or pricing that rises as stock falls." },
  { name: "Hidden Reserve Cliff", family: "Silent Drain", title: "Looking totally fine right until the cushion hits zero", law: "A hidden safety buffer masks steady losses while surface gauges stay calm — until the last drop runs out and everything collapses at once. The fix is watching the reserve gauge directly." },
  { name: "Stuck in a Waiting Loop", family: "Deadlocks & Cycles", title: "Each part holds what another part needs, freezing everything", law: "Parts lock onto resources while waiting in a circle for one another, dropping real progress to near zero. The fix is setting a strict turn order or automatically releasing stalled locks." },
  { name: "Domino Spillover", family: "Chain Failures", title: "One overloaded piece knocks down its neighbors in a row", law: "When one stressed unit shuts down and dumps 100% of its load onto neighbors that are already nearly full, failures ripple down the line. The fix is adding firebreaks that cap spillover." }
];
const KIND_LABEL = { a: "breakdown pattern", d: "topic" };

/* ---------- the case the guide opens: the first unseen case that stands on its mechanism's summit with its
   three closest other-field cases, each from a different field (the rule the survey sheet uses) ---------- */
const SHOW = (() => {
  const end = endsOf("nb")[1], sf = end.a, onOwn = i => { const n = Math.round(end.pos[2 * i + 1] / CELL) * GXN + Math.round(end.pos[2 * i] / CELL); return sf.top[n] > sf.sea && sf.win[n] === C[i].a; };
  const fits = C.map((c, i) => i).filter(i => { if (C[i].sp !== 2 || !onOwn(i)) return false; const tw = twinsOf(i); return tw.every(t => C[t[1]].a === C[i].a && onOwn(t[1])) && new Set(tw.map(t => C[t[1]].d)).size === 3; });
  return fits.length ? fits[0] : S3.sel;
})();
S3.sel = -1;

/* ---------- springs: everything that moves, moves on one, with no bounce ---------- */
const SP = {};
function spring(name, x, w = 9, eps = 1e-4) { SP[name] = { x, v: 0, to: x, w, eps }; }
function stepSprings(dt) {
  let moving = false;
  for (const k in SP) {
    const s = SP[k]; if (s.x === s.to && s.v === 0) continue;
    moving = true;
    if (!motion.on) { s.x = s.to; s.v = 0; continue; }
    const d = s.x - s.to, t1 = (s.v + s.w * d) * dt, e = Math.exp(-s.w * dt);      // exact critically damped step
    s.x = s.to + (d + t1) * e; s.v = (s.v - s.w * t1) * e;
    if (Math.abs(s.x - s.to) < s.eps && Math.abs(s.v) < s.eps * 20) { s.x = s.to; s.v = 0; }
  }
  return moving;
}
const VKEYS = ["az", "tilt", "zoom", "tx", "ty", "m"];
VKEYS.forEach(k => spring(k, S3.view[k], 8.5, k === "zoom" || k === "m" ? 1e-3 : 1e-4));
spring("keyMix", 1, 7, 2e-3); spring("isoAmt", 0, 10, 2e-3); spring("hover", 0, 14, 5e-3); spring("lens", 1, 13, 2e-3);
["gx", "gy", "gw", "gh"].forEach(k => spring(k, 0, 10, 0.3));
function snapView() { VKEYS.forEach(k => { const s = SP[k]; s.x = s.to = S3.view[k]; s.v = 0; }); }
function glide(to) { for (const k in to) SP[k].to = to[k]; invalidate(); }
function settle() {                       // keep the camera inside its limits (the survey sheet's limits)
  const v = S3.view; v.tilt = clamp(v.tilt, TILT_MIN, TILT_MAX); v.zoom = clamp(v.zoom, 0.7, 6);
  if (v.zoom <= 1) { v.tx = 0.5; v.ty = SH / 2; } else { v.tx = clamp(v.tx, 0, 1); v.ty = clamp(v.ty, 0, SH); }
}

/* ---------- tweens with a clock: the morph and the drawing-in of arcs ---------- */
const ease = f => f < 0.5 ? 2 * f * f : 1 - 2 * (1 - f) * (1 - f);
const TW = { morph: null, growSel: null, growLinks: null }, VAL = { growSel: 1, growLinks: 1 };
function tween(name, from, to, ms) { if (!motion.on || !ms) { TW[name] = null; if (name === "morph") S3.t = to; else VAL[name] = to; } else TW[name] = { from, to, start: performance.now(), ms }; invalidate(); }
function stepTweens() {
  let moving = false; const now = performance.now();
  for (const name in TW) {
    const t = TW[name]; if (!t) continue;
    const f = motion.on ? Math.min(1, (now - t.start) / t.ms) : 1, v = t.from + (t.to - t.from) * (name === "morph" ? ease(f) : f);
    if (name === "morph") { const was = S3.t; S3.t = f === 1 ? t.to : Math.round(v * 100) / 100; if (S3.t !== was) readout(); } else VAL[name] = v;
    if (f === 1) TW[name] = null; else moving = true;
  }
  return moving;
}

/* ---------- which renderer ---------- */
let mode = "wait";                         // "gpu", "2d", or "wait" until WebGL2 has answered
const rings = [];                          // where something was just chosen: { x, y, t0 } in CSS px
function ring(x, y) { if (!motion.on || mode !== "gpu") return; rings.push({ x, y, t0: performance.now() }); if (rings.length > 4) rings.shift(); invalidate(); }
let quality = 1; const paces = [];
function useRenderer(m) {
  mode = m; ROOT.dataset.renderer = m;
  $("#mapgpu").hidden = m !== "gpu"; $("#map2d").hidden = m !== "2d";
  $("#b-loupe").hidden = m !== "gpu" || coarse;
  dirty.model = dirty.marks = true; invalidate();
}

/* ---------- where the map may stand: the part of the window no panel covers ---------- */
const more = () => { const el = $("#sheet"); el.classList.toggle("more", el.scrollHeight - el.scrollTop - el.clientHeight > 6); };   // is there more of the sheet below?
$("#sheet").addEventListener("scroll", more, { passive: true });
const NARROW = matchMedia("(max-width:899px) and (orientation:portrait),(max-width:599px)");   // the same rule as the stylesheet's
function measure() {
  more();
  const w = innerWidth, h = innerHeight, wide = !NARROW.matches, rect = s => { const r = $(s).getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; };
  const ctl = rect(".ctl");
  let g;
  if (cinemaOn) {
    const topPad = Math.max(52, ctl[1] + ctl[3] + 10);
    g = [44, topPad, Math.max(180, w - 88), Math.max(180, h - topPad - 56)];
    ROOT.style.setProperty("--mapb", "0px");
    ROOT.style.setProperty("--maph", Math.round(g[3]) + "px");
    S3.keepOut = [ctl];
  } else {
    const head = rect(".head"), sheet = rect("#sheet");
    g = wide ? [sheet[0] + sheet[2] + 8, 8, w - (sheet[0] + sheet[2]) - 16, h - 16]
             : [0, ctl[1] + ctl[3], w, Math.max(140, sheet[1] - (ctl[1] + ctl[3]))];
    ROOT.style.setProperty("--mapb", (h - (wide ? h : sheet[1])) + "px");
    ROOT.style.setProperty("--maph", Math.round(g[3]) + "px");
    const key = rect("#key");
    S3.keepOut = wide ? [head, sheet, ctl, key] : [[0, 0, w, g[1]], [0, sheet[1], w, h - sheet[1]], key];
    const inSheet = !wide || h < 520;          // where room is short the footnote moves into the sheet, read at the end of each stop
    if (inSheet && $("#dock").parentNode !== $("#sheet")) $("#sheet").insertBefore($("#dock"), $("#sheet .row")); else if (!inSheet && $("#dock").parentNode !== $(".col")) $(".col").appendChild($("#dock"));
  }
  ["gx", "gy", "gw", "gh"].forEach((k, i) => { SP[k].to = g[i]; if (!S3.stage) { SP[k].x = g[i]; SP[k].v = 0; } });
  if (!S3.stage) S3.stage = g.slice();
  invalidate();
}

/* ---------- the loupe: what the lens pass does to a point, done here to names and picking as well ---------- */
const LENS_R = 84, LENS_M = 1.55, ptr = { x: -999, y: -999, over: false, down: false };
let loupeOn = !coarse;
const lensG = (rr, M) => { const t = clamp((rr - 0.45) / 0.55, 0, 1), s = t * t * (3 - 2 * t); return 1 / M + (1 - 1 / M) * s; };
function lensed(x, y) {                    // where on screen the lens shows the point of the picture at (x, y)
  const M = SP.lens.x; if (mode !== "gpu" || M <= 1.001) return [x, y];
  const dx = x - ptr.x, dy = y - ptr.y, rq = Math.hypot(dx, dy); if (rq >= LENS_R || rq < 1e-3) return [x, y];
  let lo = rq, hi = LENS_R;                // the lens maps a display radius rp to rp * g(rp / R); find the rp that lands on rq
  for (let i = 0; i < 14; i++) { const mid = (lo + hi) / 2; if (mid * lensG(mid / LENS_R, M) < rq) lo = mid; else hi = mid; }
  const k = (lo + hi) / 2 / rq; return [ptr.x + dx * k, ptr.y + dy * k];
}

/* ---------- projection on the CPU, the same arithmetic as the shader's ---------- */
function projector(c) {
  return (x, y, z) => { const dx = x - c.tx, dy = y - c.ty, u = dx * c.ca + dy * c.sa, v = dy * c.ca - dx * c.sa, dep = v * c.ct - z * c.st, p = 1 / (1 + c.k * dep);
    return [c.cx + c.S * u * p, c.cy - c.S * (v * c.st + z * c.ct) * p, dep]; };
}
function projectPins(mo, sf, c, flat) {     // fills what picking and names read; the 2D painter fills the same arrays itself
  const pr = projector(c), pos = mo.pos, pz = pinFeet(sf, pos), far = 1 / Math.max(c.k, 1e-4), ex = c.tx + far * c.ct * c.sa, ey = c.ty - far * c.ct * c.ca, ez = far * c.st;
  for (let i = 0; i < N; i++) {
    const x = pos[2 * i], y = pos[2 * i + 1], z = pz[i], f = pr(x, y, z), hd = pr(x, y, z + PIN);
    S3.foot[2 * i] = f[0]; S3.foot[2 * i + 1] = f[1]; S3.hit[2 * i] = hd[0]; S3.hit[2 * i + 1] = hd[1]; S3.dep[i] = hd[2];
    S3.vis[i] = flat || !occluded(sf, x, y, z + PIN, ex, ey, ez) ? 1 : 0;
  }
}

/* ---------- what the GPU is handed: pins, their stems, the sheet's edges, arcs ---------- */
const dirty = { model: true, marks: true };
let lastMo = null, lastKey = "";
const hotSet = () => { const tw = S3.sel >= 0 ? twinsOf(S3.sel) : [], hot = new Map(tw.map(x => [x[1], 1])); if (S3.hover >= 0) hot.set(S3.hover, 1); if (S3.sel >= 0) hot.set(S3.sel, 2); return { tw, hot }; };
function lineSeg(out, a, b, width, col, alpha, dash, s0, s1, group, phase, la, lb) { out.push(a[0], a[1], a[2], b[0], b[1], b[2], width, col, alpha, dash, s0, s1, group, phase, la, lb); }
function arcTo(out, a, b, lift, width, col, alpha, dash, group, phase) {
  const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, mz = Math.max(a[2], b[2]) + lift, at = f => { const g = 1 - f; return [g * g * a[0] + 2 * g * f * mx + f * f * b[0], g * g * a[1] + 2 * g * f * my + f * f * b[1], g * g * a[2] + 2 * g * f * mz + f * f * b[2]]; };
  for (let s = 0; s < 24; s++) lineSeg(out, at(s / 24), at((s + 1) / 24), width, col, alpha, dash, s / 24, (s + 1) / 24, group, phase, 0, 0);
}
function upload(mo, sf) {
  const pos = mo.pos, pz = pinFeet(sf, pos), { tw, hot } = hotSet(), head = i => [pos[2 * i], pos[2 * i + 1], pz[i] + PIN], span = (i, j) => Math.hypot(pos[2 * i] - pos[2 * j], pos[2 * i + 1] - pos[2 * j + 1]);
  if (dirty.model || dirty.marks) {
    const pins = new Float32Array(N * 6), hots = [];
    for (let i = 0; i < N; i++) { pins.set([pos[2 * i], pos[2 * i + 1], C[i].d, C[i].a, hot.has(i) ? -1 : 0, 0], 6 * i); }
    hot.forEach((kind, i) => hots.push(pos[2 * i], pos[2 * i + 1], C[i].d, C[i].a, kind, 0));
    GPU.inst("pins", pins, 6); GPU.inst("hot", new Float32Array(hots), 6);
    const sel = [];
    tw.forEach(([, j]) => {
      const same = C[j].a === C[S3.sel].a;
      const lift = 0.13 + 0.36 * span(S3.sel, j);
      if (same) {
        arcTo(sel, head(S3.sel), head(j), lift, 5.4, 2, 0.72, 0, 1, 0);
        arcTo(sel, head(S3.sel), head(j), lift, 2.6, 0, 1, 0, 1, 0);
      } else {
        arcTo(sel, head(S3.sel), head(j), lift, 5.4, 2, 0.88, 0, 1, 0);
        arcTo(sel, head(S3.sel), head(j), lift, 2.6, 1, 1, Math.max(5, Math.round(span(S3.sel, j) * 60)), 1, 0);
      }
    });
    hot.forEach((kind, i) => lineSeg(sel, [pos[2 * i], pos[2 * i + 1], 0], [pos[2 * i], pos[2 * i + 1], PIN], 1.25, 0, 0.95, 0, 0, 1, 0, 0, 1, 1));
    GPU.inst("sel", new Float32Array(sel), 16);
  }
  if (dirty.model) {
    const base = [], ringPts = [[0, 0], [1, 0], [1, SH], [0, SH]];
    ringPts.forEach((a, q) => { const b = ringPts[(q + 1) & 3];
      lineSeg(base, [a[0], a[1], 0], [b[0], b[1], 0], 1.15, 3, 0.92, 0, 0, 1, 0, 0, 0, 0);
      lineSeg(base, [a[0], a[1], -SLAB], [b[0], b[1], -SLAB], 0.9, 3, 0.52, 0, 0, 1, 0, 0, 0, 0);
      lineSeg(base, [a[0], a[1], 0], [a[0], a[1], -SLAB], 0.9, 3, 0.58, 0, 0, 1, 0, 0, 0, 0); });
    for (let i = 0; i < N; i++) lineSeg(base, [pos[2 * i], pos[2 * i + 1], 0], [pos[2 * i], pos[2 * i + 1], PIN], 0.85, 3, 0.58, 0, 0, 1, 0, 0, 1, 1);
    GPU.inst("base", new Float32Array(base), 16);
    const links = [];
    if (S3.links) {                         // the matches first and luminous; the misses last, bolder and haloed
      const ph = n => (n * 0.6180339887) % 1, lf = (q, m) => 0.075 + 0.30 * span(q, m);
      RL.unseenTwins.forEach(([q, m, same], n) => { if (same) arcTo(links, head(q), head(m), lf(q, m), 1.35, 10 + C[q].a, 0.50, 0, 2, ph(n)); });
      RL.unseenTwins.forEach(([q, m, same], n) => { if (!same) {
        arcTo(links, head(q), head(m), lf(q, m), 4.8, 2, 0.88, 0, 2, ph(n));
        arcTo(links, head(q), head(m), lf(q, m), 2.5, 1, 1, Math.max(5, Math.round(span(q, m) * 70)), 2, ph(n));
      } });
    }
    GPU.inst("links", new Float32Array(links), 16);
  }
  dirty.model = dirty.marks = false;
}

/* ---------- names & SVG ink: live hill tags, leader lines, summit markers & exact PCA graticule ---------- */
const tagMap = new Map();
function nameTags(mo, sf, c) {
  const pr = projector(c), w = innerWidth, h = innerHeight, small = w < 480, atEnd = S3.t === 0 || S3.t === 1, flat = S3.view.m > 0.995, key = S3.by, names = key === "a" ? PLAIN_MECH_SHORT : FIELD_SHORT, full = key === "a" ? PLAIN_EL.map(e => e.name) : PLAIN_DOMAIN;
  const items = [], subs = {};
  sf.isles.map(o => ({ o, main: sf.peak[o.c].n === o.n })).filter(e => S3.iso < 0 || e.o.c === S3.iso).sort((a, b) => (b.main - a.main) || (b.o.h - a.o.h)).forEach(({ o, main }) => {
    if (!atEnd || o.h - sf.sea < CONTOUR || (!main && small)) return;   // no hill is named on an unmeasured frame
    const p = pr((o.n % GXN) * CELL, ((o.n / GXN) | 0) * CELL, (o.h - sf.sea) * VS), q = lensed(p[0], p[1]);
    if (!main) subs[o.c] = (subs[o.c] || 0) + 1;
    items.push({ kind: main ? "hot" : "sub", c: o.c, id: key + (main ? "h" + o.c : "s" + o.c + "#" + subs[o.c]), x: q[0], y: q[1], name: names[o.c], num: main && atEnd ? String(Math.round(o.h)) : "", full: full[o.c] });
  });
  const { tw } = hotSet(), marked = S3.sel >= 0 ? [S3.sel, ...tw.map(x => x[1])] : [];
  const other = i => key === "a" ? FIELD_SHORT[C[i].d] : PLAIN_MECH_SHORT[C[i].a], said = marked.map(other), one = said.length && said.every(n => n === said[0]);
  const ptags = !marked.length ? [] : one ? [[S3.sel, say("tag.allSame", { count: marked.length === 4 ? "four" : marked.length, name: said[0] })]] : marked.map((i, q) => [i, said[q]]);
  ptags.forEach(([i, name], q) => { const p = lensed(S3.hit[2 * i], S3.hit[2 * i + 1]); items.push({ kind: "ptag", id: "p" + q, x: p[0], y: p[1], name, num: "", q }); });

  const live = new Set();
  items.forEach(t => {
    live.add(t.id);
    let el = tagMap.get(t.id);
    if (!el) { el = document.createElement(t.kind === "hot" ? "button" : "span"); el.className = t.kind; tagsEl.appendChild(el); tagMap.set(t.id, el); }
    const sig = t.name + "|" + t.num + "|" + (S3.iso === t.c);
    if (el.dataset.sig !== sig) {
      el.dataset.sig = sig;
      if (t.kind === "hot") { el.dataset.c = t.c; el.setAttribute("aria-pressed", S3.iso === t.c);
        el.setAttribute("aria-label", t.num ? say(key === "a" ? "aria.hill.mech" : "aria.hill.field", { name: t.full, summit: t.num }) : t.full);
        el.innerHTML = `<i style="background:var(--s${t.c + 1});color:var(--s${t.c + 1})"></i><span>${esc(t.name)}</span>${t.num ? `<b>${t.num}</b>` : ""}`; }
      else if (t.kind === "sub") el.innerHTML = `<i style="background:var(--s${t.c + 1});color:var(--s${t.c + 1})"></i>${esc(t.name)}`;
      else el.textContent = t.name;
      el.wh = [el.offsetWidth, el.offsetHeight];
    }
    t.el = el;
  });
  tagMap.forEach((el, id) => { if (!live.has(id)) { el.remove(); tagMap.delete(id); } });
  const boxes = S3.keepOut.map(b => b.slice()), lines = [], marks = [];
  marked.forEach(i => boxes.push([S3.hit[2 * i] - 9, S3.hit[2 * i + 1] - 9, 18, 18]));
  const covered = (bx, by, W, H) => { let a = 0; for (const b of boxes) { const ox = Math.min(bx + W + 9, b[0] + b[2] + 9) - Math.max(bx, b[0]), oy = Math.min(by + H + 3, b[1] + b[3] + 3) - Math.max(by, b[1]); if (ox > 0 && oy > 0) a += ox * oy; } return a; };
  let mx = 0, my = 0; marked.forEach(i => { mx += S3.hit[2 * i] / marked.length; my += S3.hit[2 * i + 1] / marked.length; });
  items.forEach(t => {
    const el = t.el, W = el.wh[0], H = el.wh[1]; let bx = 0, by = 0;
    if (t.kind !== "ptag") {
      const tries = [[-W / 2, -H - 11], [10, -H / 2 - 2], [-W - 10, -H / 2 - 2], [-W / 2, -H - 27], [-W / 2, 11], [-W / 2, -H - 43], [12, -H - 16], [-W - 12, -H - 16], [-W / 2, 27]];
      let least = Infinity;
      for (const [ox, oy] of tries) { const cx2 = clamp(t.x + ox, 4, w - W - 4), cy2 = clamp(t.y + oy, 4, h - H - 4), a = covered(cx2, cy2, W, H); if (a < least) { least = a; bx = cx2; by = cy2; if (!a) break; } }
      if (by + H < t.y - 10 || by > t.y + 10) lines.push([t.x, by > t.y ? t.y + 4 : t.y - 5, clamp(t.x, bx + 6, bx + W - 6), by > t.y ? by + 1 : by + H]);
      if (t.kind === "hot" && mode === "gpu") marks.push([t.x, t.y]);
    } else {                               // a marked pin's tag fans out from the middle of the marked pins, on a short leader
      const a0 = Math.hypot(t.x - mx, t.y - my) < 5 ? t.q * 1.57 - 1.57 : Math.atan2(t.y - my, t.x - mx); let done = false;
      for (const rad of small ? [24, 38, 52, 68] : [32, 48, 66, 86]) { for (const da of [0, 0.45, -0.45, 0.9, -0.9, 1.4, -1.4]) {
        const cs = Math.cos(a0 + da), sn = Math.sin(a0 + da);
        bx = t.x + cs * rad - (cs > 0.35 ? 0 : cs < -0.35 ? W : W / 2); by = t.y + sn * rad - H / 2;
        if (bx < 4 || by < 4 || bx + W > w - 4 || by + H > h - 4) continue;
        if (!boxes.some(b => bx < b[0] + b[2] + 4 && bx + W + 4 > b[0] && by < b[1] + b[3] + 2 && by + H + 2 > b[1])) { done = true; break; } }
        if (done) break; }
      lines.push([t.x, t.y, clamp(t.x, bx, bx + W), clamp(t.y, by, by + H)]);
    }
    boxes.push([bx, by, W, H]);
    el.style.transform = `translate(${bx.toFixed(1)}px,${by.toFixed(1)}px)`;
  });

  // Exact PCA coordinate graticule ticks & axis labels on #ink in WebGL2 mode (L6 flat shadow + From above)
  const grat = [];
  if (mode === "gpu" && flat && S3.ground === "sh" && atEnd) {
    const [s, c0, c1] = RL.frame.sh[S3.t], step = niceStep(1 / s / 6);
    const titleBox = S3.keepOut[0] || [0, 0, 0, 0];
    for (let X = Math.ceil((c0 - 0.5 / s) / step + 0.3) * step; X < c0 + 0.5 / s - 0.3 * step; X += step) {
      const p = pr((X - c0) * s + 0.5, 0, 0), q = lensed(p[0], p[1]);
      grat.push(`<line class="gtick" x1="${q[0].toFixed(1)}" y1="${q[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${(q[1] - 6).toFixed(1)}"/>`);
      grat.push(`<text class="glabel" x="${q[0].toFixed(1)}" y="${(q[1] - 9).toFixed(1)}" text-anchor="middle">${esc(String(+X.toFixed(6)))}</text>`);
    }
    for (let Y = Math.ceil((c1 - SH / 2 / s) / step + 0.6) * step; Y < c1 + SH / 2 / s - 0.3 * step; Y += step) {
      const p = pr(0, (Y - c1) * s + SH / 2, 0), q = lensed(p[0], p[1]);
      grat.push(`<line class="gtick" x1="${q[0].toFixed(1)}" y1="${q[1].toFixed(1)}" x2="${(q[0] + 6).toFixed(1)}" y2="${q[1].toFixed(1)}"/>`);
      if (!(q[0] + 36 > titleBox[0] && q[0] < titleBox[0] + titleBox[2] && q[1] > titleBox[1] - 6 && q[1] < titleBox[1] + titleBox[3] + 8)) {
        grat.push(`<text class="glabel" x="${(q[0] + 9).toFixed(1)}" y="${(q[1] + 3.5).toFixed(1)}" text-anchor="start">${esc(String(+Y.toFixed(6)))}</text>`);
      }
    }
    const o0 = pr(0, 0, 0), q0 = lensed(o0[0], o0[1]);
    grat.push(`<text class="gaxis" x="${(q0[0] + 2).toFixed(1)}" y="${Math.min(h - 6, q0[1] + 15).toFixed(1)}" text-anchor="start">widest direction →</text>`);
    const axX = Math.max(12, q0[0] - 8), axY = q0[1] - 4;
    grat.push(`<text class="gaxis" transform="translate(${axX.toFixed(1)},${axY.toFixed(1)}) rotate(-90)" text-anchor="start">second widest →</text>`);
  }

  inkEl.innerHTML = lines.map(l => `<line x1="${l[0].toFixed(1)}" y1="${l[1].toFixed(1)}" x2="${l[2].toFixed(1)}" y2="${l[3].toFixed(1)}"/>`).join("") +
    marks.map(m => `<path class="smark" d="M${(m[0] - 3.6).toFixed(1)} ${(m[1] + 2.6).toFixed(1)}L${m[0].toFixed(1)} ${(m[1] - 3.6).toFixed(1)}L${(m[0] + 3.6).toFixed(1)} ${(m[1] + 2.6).toFixed(1)}Z"/>`).join("") +
    grat.join("");
}

/* ---------- one frame ---------- */
let rafId = 0, lastT = 0, lastDt = 0.016, washUntil = 0, settledWaiters = [];   // washUntil: when the water must be clear again
function invalidate() { if (!rafId && mode !== "wait") rafId = requestAnimationFrame(tick); }
function tick() {
  rafId = 0;
  const now = performance.now(), gap = now - lastT, dt = clamp(gap / 1000 || 0.016, 0.001, 0.05); lastT = now;
  let busy = stepSprings(dt); busy = stepTweens() || busy; lastDt = dt;
  if (mode === "gpu" && motion.on && TW.morph) washUntil = now + 750;        // land is moving: it sheds pigment, gone within 0.75 s of its stopping
  if (washUntil) { if (now < washUntil && motion.on && mode === "gpu") busy = true; else { washUntil = 0; if (mode === "gpu") GPU.clearWash(); readout(); } }
  while (rings.length && now - rings[0].t0 > 900) rings.shift();
  if (rings.length) busy = true;
  if (mode === "gpu" && GPU.easePalette(dt)) busy = true;
  render(now);
  if (busy) {
    if (mode === "gpu" && !document.hidden && gap < 400) {
      paces.push(gap); if (paces.length > 24) { paces.shift(); const mid = paces.slice().sort((a, b) => a - b)[12]; if (mid > 30 && quality > 0.5) { quality = Math.max(0.5, quality * 0.8); paces.length = 0; } }
    }
    invalidate();
  } else { paces.length = 0; const ws = settledWaiters; settledWaiters = []; ws.forEach(f => f()); }
}
function render(now) {
  const w = innerWidth, h = innerHeight;
  VKEYS.forEach(k => { S3.view[k] = SP[k].x; });
  S3.stage = [SP.gx.x, SP.gy.x, SP.gw.x, SP.gh.x];
  const mo = model(), atEnd = S3.t === 0 || S3.t === 1; if (atEnd) mo.keep = true;
  const sf = mo[S3.by], c = camOf(w, h), flat = S3.view.m > 0.995;
  if (mo !== lastMo || S3.by + S3.links !== lastKey) { dirty.model = true; lastMo = mo; lastKey = S3.by + S3.links; }
  if (mode === "gpu") {
    const dpr = Math.min(2, devicePixelRatio || 1) * quality;
    GPU.resize(Math.round(w * dpr), Math.round(h * dpr));
    GPU.setModel(mo); upload(mo, sf); projectPins(mo, sf, c, flat);
    const small = w < 480;
    GPU.frame({
      cam: c, w, h, sea: mo.sea, iso: S3.iso, keyMix: SP.keyMix.x, isoAmt: SP.isoAmt.x,
      time: motion.on ? now / 1000 : 0.0, flat, links: S3.links,
      growSel: VAL.growSel, growLinks: VAL.growLinks, hoverCat: hoverCat, hoverAmt: SP.hover.x,
      pinR: small ? 2.1 : 2.8, wash: washUntil > 0, shed: !!TW.morph, dt: lastDt,
      motion: motion.on, shadow: S3.ground === "sh", zoom: S3.view.zoom,
      lens: [ptr.x, ptr.y, LENS_R, SP.lens.x],
      rings: rings.map(r => { const age = (now - r.t0) / 1000; return { x: r.x, y: r.y, age, amp: Math.pow(Math.max(0, 1 - age / 0.9), 2) }; })
    });
  } else if (mode === "2d") draw2d();
  nameTags(mo, sf, c);
}
function flush() {                         // land every move at once and draw: for tests, and for deterministic screenshots
  const was = motion.on; motion.on = false; runPend(); stepSprings(0.016); stepTweens(); rings.length = 0; if (mode === "gpu") GPU.easePalette(10); motion.on = was;
  washUntil = 0; if (mode === "gpu") GPU.clearWash(); readout();
  cancelAnimationFrame(rafId); rafId = 0; render(performance.now());
}

/* ---------- the state of the map, and the words for it ---------- */
const E0 = endsOf("nb")[0], E1 = endsOf("nb")[1], fid = RL.fidelity, full = fid.share["5"].full, far = fid.share["40"], keep = fid.keep;
const TWN = A.twins, CK = T.meta.checks, LB = A.lawBench, SC = A.steerCap, LT = T.later.tally;
const HITS = RL.unseenTwins.filter(x => x[2]).length, MISS = RL.unseenTwins.length - HITS, NU = RL.unseenTwins.length;
const UNSEEN = fid.byFit.unseen.map(d => FIELD_SHORT[d].toLowerCase());
const PER = (() => { const m = new Map(); C.forEach(c => m.set(c.d + "-" + c.a, (m.get(c.d + "-" + c.a) || 0) + 1)); const v = new Set(m.values()); return v.size === 1 ? [...v][0] : 0; })();
const MODELS = [T.meta.models.q, T.meta.models.g].map(s => s.split(" (")[0].replace("-Instruct", ""));
if (HITS !== TWN.quotient_consensus.hits || NU !== CK.twinTop1[1]) { S3.bad = true; console.warn("relief: the links drawn and the published twin count disagree", HITS, TWN.quotient_consensus.hits); }

const list = a => a.length > 1 ? a.slice(0, -1).join(", ") + " and " + a[a.length - 1] : a[0];
const LACK = (() => { const has = new Set(E0.a.isles.filter(o => o.h - E0.a.sea >= CONTOUR).map(o => o.c)); const l = A.elements.map((e, c) => c).filter(c => !has.has(c)); return l.length === A.elements.length - E0.a.hillGroups ? l.map(c => PLAIN_MECH_SHORT[c]) : []; })();

/* ---------- the words: copy.js holds every sentence, with {tokens} where a measured figure goes ---------- */
const CP = window.COPY || {};
const TOK = (() => { const ex = A.extra.filter(e => !e.promoted), seen = A.extra.filter(e => e.promoted), cos = A.elements.map(e => e.cos), c = C[SHOW], tw = twinsOf(SHOW);
  return { N, nFields: A.domains.length, nMechs: A.elements.length, perPair: PER, K: A.K, modelA: MODELS[0], modelB: MODELS[1], fitRows: fid.byFit.fitRows,
    keepNb: pct(keep.nb.clean[0], 0), varShare: pct(fid.varShare.clean, 0), contour: CONTOUR, shuffles: RL.shuffles,
    rawFieldHills: E0.d.hills, rawSameField: pct(full.raw[0], 0), rawMechHills: E0.a.hills, rawMechKinds: E0.a.hillGroups,
    rawMechMissing: list(LACK) || "", missingVerb: LACK.length > 1 ? "have" : "has", rawSameMech: pct(full.raw[1], 0), chance: pct(fid.chance, 1),
    erasedFieldHills: E1.d.hills, erasedFieldGap: (E1.d.max - E1.d.sea).toFixed(1), erasedSameField: pct(full.clean[0], 0),
    erasedMechHills: E1.a.hills, ownLand: pct(E1.a.own, 0), erasedSameMech: pct(full.clean[1], 0), raw40: pct(far.full.raw[1], 0), erased40: pct(far.full.clean[1], 0),
    caseName: c.s, caseField: FIELD_SHORT[c.d].toLowerCase(), caseMech: PLAIN_EL[c.a].name, nbFields: list(tw.map(t => FIELD_SHORT[C[t[1]].d].toLowerCase())),
    unseenFields: UNSEEN.join(" and "), NU, hits: HITS, words: TWN.tfidf_baseline.hits, misses: MISS, rawHits: CK.rawTwin[0],
    agreeMin: Math.min(...cos).toFixed(2), agreeMax: Math.max(...cos).toFixed(2), ruleWeights: A.lawWeights.v1, ruleRight: pct(LB.v1.optima, 0), coin: "50%",
    map40: pct(far.nb.clean[1], 0), shadowHills: RL.ends.sh[1].a.hills, ruleFooled: pct(LB.v1.placebo, 0),
    rule2Weights: A.lawWeights.v11, rule2Fooled: pct(LB.v11.placebo, 0), rule2Right: pct(LB.v11.optima, 0),
    steerA: pct(SC.qwen.top1, 0), steerB: pct(SC.granite.top1, 0), chance8: pct(1 / A.elements.length, 1),
    reports: A.extraMeta.nWild, seen: list(seen.map(e => e.code)), unseen: list(ex.map(e => e.code)), extraTotal: A.extra.length, extraFailed: ex.length,
    outside: pct(T.modes.perp.var[0], 0), release: "v5.0.0", laterN: LT.n, laterHeld: LT.held, laterPartly: LT.partly, laterRejected: LT.rejected };
})();
const fill = (t, loc, wrap) => String(t == null ? "" : t).replace(/\{(\w+)\}/g, (m, k) => { const v = k in loc ? loc[k] : k in TOK ? TOK[k] : m; return wrap ? wrap(v) : String(v); });
const say = (k, loc = {}) => fill(String(CP[k] == null ? k : CP[k]).replace(/<[^>]*>/g, ""), loc);
const sayHTML = (k, loc = {}) => fill(esc(CP[k] == null ? k : CP[k]).replace(/&lt;(\/?)(b|em)&gt;/g, "<$1$2>"), loc, esc);
let seqId = 0, hoverCat = -1, step = 0;
function setBy(k) { if (S3.by === k) return; S3.by = k; SP.keyMix.to = k === "a" ? 1 : 0; S3.iso = -1; SP.isoAmt.to = 0; dirty.model = true; }
function setIso(c) { if (c >= 0) { S3.iso = c; SP.isoAmt.to = 1; } else { SP.isoAmt.to = 0; S3.iso = -1; SP.isoAmt.x = 0; } }
function setSel(i, grow = true) { S3.sel = i; dirty.marks = true; if (i >= 0 && grow) { VAL.growSel = 0; tween("growSel", 0, 1, 520); } else VAL.growSel = 1; }
function setLinks(on) { if (S3.links === on) return; S3.links = on; dirty.model = true; if (on) { VAL.growLinks = 0; tween("growLinks", 0, 1, 1500); } }
function setPlan(on) {
  if (S3.plan === on) return;
  const v = S3.view; v.az = Math.atan2(Math.sin(v.az), Math.cos(v.az)); SP.az.x = v.az;
  if (on) { S3.saved = { ...v }; S3.plan = true; glide({ az: 0, tilt: TILT_MAX, m: 1, zoom: 1, tx: 0.5, ty: SH / 2 }); }
  else { const s = S3.saved.m ? VIEW0 : S3.saved; S3.plan = false; glide({ az: s.az, tilt: Math.min(s.tilt, 1.35), m: 0, zoom: 1, tx: 0.5, ty: SH / 2 }); }
}
const DEF = { t: 1, by: "a", ground: "nb", plan: false, links: false, sel: -1, iso: -1 };
let pend = null;                           // a re-tint or a move waiting for the one before it to finish
function later(ms, fn) { const p = { fn, id: setTimeout(() => { if (pend === p) { pend = null; fn(); } }, ms) }; pend = p; }
function runPend() { if (pend) { const p = pend; pend = null; clearTimeout(p.id); p.fn(); } }
function setState(st, ms = 900) {          // a whole description of the map; nothing is left over from the state before
  seqId++; if (pend) { clearTimeout(pend.id); pend = null; }
  const s = { ...DEF, ...st };
  if (S3.ground !== s.ground) { S3.ground = s.ground; dirty.model = true; }
  setLinks(s.links); setSel(s.sel); setIso(s.iso); setPlan(s.plan);
  const move = S3.t !== s.t || !!TW.morph, retint = s.by !== S3.by;
  if (move && retint && motion.on) {
    if (s.by === "d") { setBy("d"); later(450, () => { tween("morph", S3.t, s.t, ms); readout(); invalidate(); }); }
    else { tween("morph", S3.t, s.t, ms); later(ms + 900, () => { setBy(s.by); readout(); invalidate(); }); }
  } else { setBy(s.by); if (move) tween("morph", S3.t, s.t, ms); }
  if (!s.plan && SP.zoom.to !== 1) glide({ zoom: 1, tx: 0.5, ty: SH / 2 });
  readout(); invalidate();
}

function sumOf(sf) {                       // one sentence for a surface: what stands above its sea
  const kind = KIND_LABEL[sf.key], all = sf.key === "a" ? A.elements.length : A.domains.length;
  if (sf.hills) return say(sf.hills === all && sf.hillGroups === all ? "state.sum.onePer" : "state.sum.some", { hills: sf.hills, kinds: sf.hillGroups, kind });
  return sf.max > sf.sea ? say("state.sum.lowPile", { kind, gap: (sf.max - sf.sea).toFixed(1) }) : say("state.sum.none", { kind });
}
function renderKey(sf, atEnd) {             // what each mark on the map means, for the state the map is in now
  const sq = S3.by === "d", sw = (sq ? A.domains : A.elements).map((x, c) => c), arcs = S3.links || S3.sel >= 0;
  const sig = [S3.by, atEnd && sf.sea.toFixed(1), arcs, S3.links].join("|"); if (renderKey.sig === sig) return; renderKey.sig = sig;
  const row = (g, k, loc) => `<li>${g}<span>${esc(say(k, loc))}</span></li>`;
  $("#key-body").innerHTML = `<b class="kh">${sw.map(c => `<i class="${sq ? "sq" : ""}" style="background:var(--s${c + 1});color:var(--s${c + 1})"></i>`).join("")}<span>${esc(say(sq ? "key.byField" : "key.byMech"))}</span></b><ul>
    ${row('<svg viewBox="0 0 14 16" aria-hidden="true"><line x1="7" y1="6" x2="7" y2="15"/><circle cx="7" cy="5" r="3.6"/></svg>', "key.pin")}
    ${row('<svg viewBox="0 0 14 16" aria-hidden="true"><path class="tri" d="M7 4 L12 12 L2 12 Z"/></svg>', "key.peak")}
    ${row('<svg viewBox="0 0 22 16" aria-hidden="true"><path class="ct" d="M1 12 Q11 2 21 12"/><path class="ct" d="M5 13 Q11 6 17 13"/></svg>', "key.contour")}
    ${atEnd ? row('<svg viewBox="0 0 22 16" aria-hidden="true"><rect class="sea" x="1" y="4" width="20" height="9"/></svg>', "key.sea", { sea: sf.sea.toFixed(1) }) : ""}
    ${arcs ? row('<svg viewBox="0 0 22 16" aria-hidden="true"><path class="as" d="M1 13 Q11 0 21 13"/></svg>', "key.arcSame") : ""}
    ${S3.links ? row('<svg viewBox="0 0 22 16" aria-hidden="true"><path class="ao" d="M1 13 Q11 0 21 13"/></svg>', "key.arcOther") : ""}</ul>`;
  tagsEl.dataset.by = S3.by;
}
$("#key-tog").onclick = e => { const k = $("#key"), on = !k.classList.contains("open"); k.classList.toggle("open", on); e.currentTarget.setAttribute("aria-expanded", on); measure(); };
function readout() {                       // the live line under the title: what stands above the sea just now, in words
  const mo = model(), sf = mo[S3.by], atEnd = S3.t === 0 || S3.t === 1, nb = S3.ground === "nb", kind = KIND_LABEL[S3.by];
  $("#st-ground").textContent = say(nb ? "state.ground.layout" : "state.ground.shadow");
  const title = say(S3.t === 0 ? "state.space.raw" : S3.t === 1 ? "state.space.erased" : "state.space.between") + " · " + say("state.tint", { kind });
  $("#st-title").textContent = title;
  const sum = atEnd ? sumOf(sf) : "";
  $("#st-sum").textContent = sum; renderKey(sf, atEnd);
  const flag = $("#st-flag"); flag.hidden = atEnd && !S3.bad && !washUntil;
  flag.textContent = say(S3.bad ? "state.flag.bad" : "state.flag.blend");
  const mm = $("#mismatch"); if (mm) mm.hidden = !S3.bad;
  $$("#sw-t button").forEach(b => b.setAttribute("aria-pressed", atEnd && +b.dataset.v === S3.t));
  $$("#sw-by button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === S3.by));
  $("#b-plan").setAttribute("aria-pressed", S3.plan);
  pad.setAttribute("aria-label", say("aria.map", { view: title, sum }));
}

/* ---------- the guide: seven stops, each one state of the map and one thing said about it ---------- */
const STEPS = [
  { st: { t: 0, by: "d" } }, { st: { t: 0, by: "a" } },
  { st: { t: 1, by: "d" }, ms: 1900 }, { st: { t: 1, by: "a" } },
  { st: { t: 1, by: "a", sel: SHOW }, enter: () => caseCard(SHOW) },
  { st: { t: 1, by: "a", links: true } }, { st: { t: 1, by: "a" }, ledger: true }
].map((s, n) => ({ ...s, key: `s${n + 1}`, head: () => say(`s${n + 1}.head`), next: () => say(`s${n + 1}.next`), body: () => s.ledger ? "" : sayHTML(`s${n + 1}.body`) }));
const LAST = STEPS.length - 1;
function guide() {
  const s = STEPS[step];
  $("#g-step").textContent = say("guide.counter", { i: step + 1, n: STEPS.length });
  $("#g-head").textContent = s.head(); $("#g-body").innerHTML = s.body(); $("#g-body").hidden = !!s.ledger;
  $("#ledger").hidden = !s.ledger; $("#sheet").classList.toggle("tall", !!(s.ledger || s.enter)); $("#sheet").classList.toggle("ledgered", !!s.ledger);
  const lim = CP[s.key + ".limit"], tr = CP[s.key + ".try"];
  $("#limit").hidden = !lim; $("#limit").innerHTML = lim ? `<b>${lead(lim)}</b> ${lbody(lim)}${MAPST[s.key + ".limit"] ? ` <button class="cue-b" data-k="${s.key}.limit"></button>` : ""}` : "";
  $("#g-try").hidden = !tr; $("#g-try").textContent = tr ? say(s.key + ".try") : "";
  ledgerMarks();
  $("#next").textContent = s.next() + (s.ledger ? "" : " →"); $("#back").disabled = step === 0;
  if (step > 0) $("#next").removeAttribute("data-cue");
  measure();
}
function go(i, from) {
  const was = step; step = (i + STEPS.length) % STEPS.length; openLine = shown = ""; closeCard(false);
  const s = STEPS[step];
  setState(s.st, step === 0 && was === LAST ? 1100 : (s.ms && was === step - 1 ? s.ms : 900));
  guide(); ledgerMarks(); if (s.enter) s.enter();
  requestAnimationFrame(() => requestAnimationFrame(() => { $("#sheet").scrollTop = 0; more(); }));
  if (from) { const r = from.getBoundingClientRect(); ring(r.left + r.width / 2, r.top + r.height / 2); }
}
function userState(part) {
  const cur = { t: TW.morph ? TW.morph.to : Math.round(S3.t), by: S3.by, ...part };
  const i = STEPS.findIndex((s, n) => n < 4 && s.st.t === cur.t && s.st.by === cur.by);
  closeCard(false); openLine = shown = ""; ledgerMarks(); step = Math.max(0, i);
  setState({ t: cur.t, by: cur.by }); guide();
}

/* ---------- the ledger: what held, what did not; a line with a map state shows it ---------- */
const MAPST = { L2: { t: 1, by: "a", links: true }, L5: { t: 0, by: "a" }, L6: { t: 1, by: "a", ground: "sh", plan: true } };
MAPST["s4.limit"] = MAPST.L6; MAPST["s6.limit"] = MAPST.L5;
const lead = o => fill(esc((o || {}).lead || ""), {}, esc), lbody = o => fill(esc((o || {}).body || "").replace(/&lt;(\/?)b&gt;/g, "<$1b>"), {}, esc);
const cue = k => MAPST[k] ? `<span class="cue" data-k="${k}">${esc(say("ledger.mapCue"))}</span>` : "";
const LEDGER = { ok: [1, 2, 3, 4].map(n => "L" + n), no: [5, 6, 7, 8, 9, 10].map(n => "L" + n) };
let openLine = "", shown = "";
function ledger() {
  const li = k => `<li data-k="${k}"><button class="lead" aria-expanded="false" aria-controls="lb-${k}">${lead(CP[k])}${cue(k)}</button><div class="lb" id="lb-${k}" hidden>${lbody(CP[k])}</div></li>`;
  const part = (cls, key, ks) => `<div class="${cls}"><h3><i></i>${esc(say(key, { n: ks.length }))}</h3><ul>${ks.map(li).join("")}</ul></div>`;
  $("#ledger").innerHTML = part("ok", "ledger.held", LEDGER.ok) + part("no", "ledger.notHeld", LEDGER.no);
}
function ledgerMarks() {
  $$("#ledger li").forEach(li => { const on = li.dataset.k === openLine; li.classList.toggle("open", on); li.querySelector(".lead").setAttribute("aria-expanded", on); li.querySelector(".lb").hidden = !on; });
  $$(".cue-b").forEach(b => { const on = b.dataset.k === shown; b.textContent = say(on ? "ledger.mapCueOn" : "ledger.mapCue"); b.setAttribute("aria-pressed", on); });
  $$(".cue").forEach(c => { c.textContent = say(c.dataset.k === shown ? "ledger.mapCueOn" : "ledger.mapCue"); c.classList.toggle("on", c.dataset.k === shown); });
}
function showMap(k) { shown = shown === k ? "" : k; closeCard(false); setState(shown ? MAPST[shown] : STEPS[step].st); ledgerMarks(); }
function openLedger(k) {
  if (!CP[k]) return;
  if (step !== LAST) { step = LAST; openLine = shown = ""; closeCard(false); guide(); }
  openLine = k;
  const want = MAPST[k] ? k : "";
  shown = want;
  closeCard(false);
  setState(want ? MAPST[want] : STEPS[LAST].st, 0);
  ledgerMarks();
  measure();
}
$("#ledger").addEventListener("click", e => { const b = e.target.closest("button.lead"); if (!b) return;
  const k = b.parentNode.dataset.k; openLine = openLine === k ? "" : k;
  const want = MAPST[openLine] ? openLine : "";
  if (want !== shown) { shown = want; closeCard(false); setState(shown ? MAPST[shown] : STEPS[step].st); }
  ledgerMarks();
  const r = b.getBoundingClientRect(); ring(r.right - 30, r.top + r.height / 2);
  if (openLine) requestAnimationFrame(() => b.parentNode.scrollIntoView({ block: "nearest" })); });
$("#limit").addEventListener("click", e => { const b = e.target.closest("button.cue-b"); if (!b) return; showMap(b.dataset.k); const r = b.getBoundingClientRect(); ring(r.left + r.width / 2, r.top + r.height / 2); });

/* ---------- cards: an element, a case ---------- */
let cardKind = "";
let cardFrom = null;
function showCard(html, kind) { const el = $("#card"); if (!cardKind) cardFrom = document.activeElement; el.innerHTML = `<button class="x" aria-label="Close">×</button>` + html; el.hidden = false; cardKind = kind; $("#sheet").classList.add("carded"); measure();
  requestAnimationFrame(() => { const sh = $("#sheet"), r = el.getBoundingClientRect(), b = sh.getBoundingClientRect(); if (r.top < b.top || r.top > b.bottom - 120) sh.scrollTop += r.top - b.top - 8; }); }
function closeCard(restore = true) {
  if ($("#card").hidden) return; const kind = cardKind;
  const back = $("#card").contains(document.activeElement) ? cardFrom : null;
  $("#card").hidden = true; $("#card").innerHTML = ""; cardKind = ""; $("#sheet").classList.remove("carded");
  if (back && back.isConnected && !back.closest("#tags")) back.focus(); else if (back) pad.focus();
  if (restore) { if (kind === "el") { setIso(-1); glide({ zoom: 1, tx: 0.5, ty: SH / 2 }); } else setSel(-1); }
  readout(); measure(); invalidate();
}
function elementCard(c) {
  const e = A.elements[c], pe = PLAIN_EL[c] || e;
  showCard(`<span class="lab">${esc(say("el.label", { num: e.num, family: pe.family }))}</span>
    <h3><i style="background:var(--s${c + 1});color:var(--s${c + 1})"></i>${e.symbol} · ${esc(pe.name)}</h3>
    <span class="lab sec">${esc(say("el.named"))}</span>
    <p class="it">${esc(pe.title)}</p><p>${esc(pe.law)}</p>
    <span class="lab sec">${esc(say("el.measured"))}</span>
    <p>${sayHTML("el.across", { caseA: e.twin.q, fieldA: PLAIN_DOMAIN_MAP[e.twin.qd] || e.twin.qd, caseB: e.twin.m, fieldB: PLAIN_DOMAIN_MAP[e.twin.md] || e.twin.md, sim: e.twin.cos.toFixed(2) })}</p>
    <dl class="kv"><dt>${esc(say("el.agree"))}</dt><dd>${e.cos.toFixed(2)}</dd><dt>${esc(say("el.found"))}</dt><dd>${pct(e.twinTop1, 0)}</dd></dl>`, "el");
}
function openElement(c) {
  if (S3.iso === c && cardKind === "el") { closeCard(); return; }
  seqId++; setSel(-1); setLinks(false); setIso(c); elementCard(c);
  const sf = model().a, pk = sf.peak[c];
  if (pk.n >= 0 && !S3.plan) glide({ zoom: 1.75, tx: (pk.n % GXN) * CELL, ty: ((pk.n / GXN) | 0) * CELL });
  invalidate();
}
function caseCard(i) {
  const c = C[i], tw = twinsOf(i), pe = PLAIN_EL[c.a] || A.elements[c.a];
  showCard(`<span class="lab">${esc(PLAIN_DOMAIN[c.d] || A.domains[c.d])}${c.sp === 2 ? " · " + esc(say("case.unseen")) : ""}</span>
    <h3>${esc(c.s)}</h3>
    <div class="meta">${A.elements[c.a].symbol} · ${esc(pe.name)}</div>
    <span class="lab">${esc(say("case.closest"))}</span>
    <ul class="twins">${tw.map(([s, j]) => `<li><button data-j="${j}"><i style="background:var(--s${C[j].a + 1});color:var(--s${C[j].a + 1})"></i><span><b>${esc(C[j].s)}</b><small>${esc(say("case.sim", { field: PLAIN_DOMAIN[C[j].d] || A.domains[C[j].d], sim: s.toFixed(2) }))}</small></span><span class="mt ${C[j].a === c.a ? "y" : "n"}">${C[j].a === c.a ? esc(say("case.same")) : A.elements[C[j].a].symbol}</span></button></li>`).join("")}</ul>
    <ol>${c.t.map(s => `<li>${esc(s)}</li>`).join("")}</ol>`, "case");
}
function pickCase(i, x, y) { seqId++; if (S3.iso >= 0) { setIso(-1); glide({ zoom: 1, tx: 0.5, ty: SH / 2 }); } setSel(i); caseCard(i); if (x != null) ring(x, y); readout(); invalidate(); }
$("#card").addEventListener("click", e => {
  if (e.target.closest(".x")) { closeCard(); return; }
  const b = e.target.closest("button[data-j]"); if (b) { pickCase(+b.dataset.j); const f = $("#card button[data-j]"); if (f) f.focus(); }
});
tagsEl.addEventListener("click", e => { const b = e.target.closest(".hot"); if (!b) return; const c = +b.dataset.c, r = b.getBoundingClientRect(); ring(r.left + r.width / 2, r.bottom + 6);
  if (S3.by === "a") openElement(c); else { seqId++; setIso(S3.iso === c ? -1 : c); invalidate(); } });
const hoverHill = e => { const b = e.target.closest && e.target.closest(".hot"); const c = b ? +b.dataset.c : -1; if (c >= 0) hoverCat = c; SP.hover.to = c >= 0 ? 1 : 0; invalidate(); };
tagsEl.addEventListener("pointerover", hoverHill); tagsEl.addEventListener("pointerout", () => { SP.hover.to = 0; invalidate(); });
tagsEl.addEventListener("focusin", hoverHill); tagsEl.addEventListener("focusout", () => { SP.hover.to = 0; invalidate(); });

/* ---------- Cinema mode & 4K PNG snapshot ---------- */
function setCinema(on) {
  cinemaOn = Boolean(on);
  ROOT.dataset.cinema = cinemaOn ? "on" : "off";
  const btn = $("#b-cinema");
  if (btn) btn.setAttribute("aria-pressed", cinemaOn);
  measure();
}
function exportSnapshot() {
  const cv = mode === "gpu" ? $("#mapgpu") : $("#map2d");
  if (!cv) return;
  try {
    render(performance.now());
    const url = cv.toDataURL("image/png");
    const a = document.createElement("a");
    a.download = `periodic-table-of-failure-step${step + 1}.png`;
    a.href = url;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (err) {
    console.warn("relief: snapshot export failed", err);
  }
}

/* ---------- controls ---------- */
seg($("#sw-t"), v => userState({ t: +v }));
seg($("#sw-by"), v => userState({ by: v }));
$("#next").onclick = e => go(step + 1, e.currentTarget);
$("#back").onclick = e => go(step - 1, e.currentTarget);
$("#b-plan").onclick = () => { setPlan(!S3.plan); readout(); };
function resetView() { const v = S3.view; v.az = Math.atan2(Math.sin(v.az), Math.cos(v.az)); SP.az.x = v.az; glide(S3.plan ? { zoom: 1, tx: 0.5, ty: SH / 2 } : { az: VIEW0.az, tilt: VIEW0.tilt, zoom: 1, tx: 0.5, ty: SH / 2 }); }
$("#b-reset").onclick = resetView;
$("#b-loupe").onclick = e => { loupeOn = !loupeOn; e.currentTarget.setAttribute("aria-pressed", loupeOn); aim(); };
$("#b-motion").onclick = e => { motion.on = !motion.on; ROOT.dataset.motion = motion.on ? "on" : "off"; e.currentTarget.setAttribute("aria-pressed", motion.on); invalidate(); };
$("#b-motion").setAttribute("aria-pressed", motion.on);
$("#b-cinema").onclick = () => setCinema(!cinemaOn);
$("#b-cinema").setAttribute("aria-pressed", cinemaOn);
$("#b-snapshot").onclick = exportSnapshot;
const isDark = () => ROOT.dataset.theme !== "light";
function themeLabel() { const k = isDark() ? "btn.day" : "btn.night"; $("#b-theme").textContent = say(k); $("#b-theme").title = say("hint." + k); }
$("#b-theme").onclick = () => { ROOT.dataset.theme = isDark() ? "light" : "dark"; };
function repaint(instant) { readPalette(); K3 = null; if (mode === "gpu") GPU.palette(0, instant || !motion.on); themeLabel(); invalidate(); }
new MutationObserver(() => repaint(false)).observe(ROOT, { attributes: true, attributeFilter: ["data-theme"] });

/* ---------- the map under the hand: turn, tilt, zoom, pick ---------- */
function zoomBy(f, sx, sy, smooth) {
  const w = innerWidth, h = innerHeight, v = S3.view;
  if (smooth) { glide({ zoom: clamp(SP.zoom.to * f, 0.7, 6) }); if (SP.zoom.to <= 1) glide({ tx: 0.5, ty: SH / 2 }); return; }
  const g0 = sx == null ? null : groundAt(camOf(w, h), sx, sy);
  v.zoom = clamp(v.zoom * f, 0.7, 6);
  if (g0) { const g1 = groundAt(camOf(w, h), sx, sy); if (g1) { v.tx += g0[0] - g1[0]; v.ty += g0[1] - g1[1]; } }
  settle(); snapView(); invalidate();
}
function aim() {                           // the loupe opens only over the map itself, never over empty obsidian stage
  let on = loupeOn && ptr.over && !ptr.down && !coarse && mode === "gpu";
  if (on) { const g = groundAt(camOf(innerWidth, innerHeight), ptr.x, ptr.y); on = !!g && g[0] > -0.04 && g[0] < 1.04 && g[1] > -0.04 && g[1] < SH + 0.04; }
  SP.lens.to = on ? LENS_M : 1; invalidate();
}
{
  const ptrs = new Map(); let drag = null, pinch = null;
  const near = (x, y, rad) => { let b = -1, bd = rad * rad; for (let i = 0; i < N; i++) { if (!S3.vis[i]) continue; const dx = S3.hit[2 * i] - x, dy = S3.hit[2 * i + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; b = i; } } return b; };
  const tipFor = i => { const c = C[i], exact = S3.ground === "sh" && (S3.t === 0 || S3.t === 1), pe = PLAIN_EL[c.a] || A.elements[c.a];
    return `<span class="k">${esc(PLAIN_DOMAIN[c.d] || A.domains[c.d])}</span><b>${esc(c.s)}</b><br>${A.elements[c.a].symbol} · ${esc(pe.name)}` + (exact ? `<br>${esc(say("tip.position", { xy: (S3.t ? c.quot : c.raw).map(x => x.toFixed(2)).join(", ") }))}` : ""); };
  pad.addEventListener("pointerdown", e => {
    if (e.button > 0) return;
    try { pad.setPointerCapture(e.pointerId); } catch (err) { /* pointer no longer tracked */ }
    ptrs.set(e.pointerId, [e.clientX, e.clientY]); untip(); ptr.down = true; aim();
    VKEYS.forEach(k => { S3.view[k] = SP[k].x; }); snapView();
    if (ptrs.size === 1) drag = { x: e.clientX, y: e.clientY, moved: false, v: { ...S3.view } };
    else if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, zoom: S3.view.zoom }; drag = null; }
  });
  pad.addEventListener("pointermove", e => {
    ptr.x = e.clientX; ptr.y = e.clientY; ptr.over = true;
    if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    if (pinch && ptrs.size === 2) { const [a, b] = [...ptrs.values()]; zoomBy(pinch.zoom * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d / S3.view.zoom, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); return; }
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y, v = S3.view;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true; pad.classList.add("drag");
      if (S3.plan) { const sc = camOf(innerWidth, innerHeight).S; v.tx = drag.v.tx - dx / sc; v.ty = drag.v.ty + dy / sc; }
      else { v.az = drag.v.az - dx * 0.008; v.tilt = drag.v.tilt + dy * 0.006; }
      settle(); snapView(); invalidate(); return;
    }
    const i = near(e.clientX, e.clientY, 10); pad.classList.toggle("pick", i >= 0);
    if (i !== S3.hover) { S3.hover = i; dirty.marks = true; }
    if (i >= 0) tip(tipFor(i), e); else untip();
    aim();
  });
  const lift = e => {
    const was = drag; ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = null;
    if (!ptrs.size) { drag = null; pad.classList.remove("drag"); ptr.down = false; aim(); }
    if (was && !was.moved && e.type === "pointerup") { const i = near(e.clientX, e.clientY, e.pointerType === "touch" ? 18 : 10); if (i >= 0) pickCase(i, e.clientX, e.clientY); }
  };
  pad.addEventListener("pointerup", lift); pad.addEventListener("pointercancel", lift);
  pad.addEventListener("pointerleave", () => { ptr.over = false; if (S3.hover >= 0) { S3.hover = -1; dirty.marks = true; } untip(); aim(); });
  pad.addEventListener("wheel", e => { e.preventDefault(); zoomBy(Math.exp(-e.deltaY * (Math.abs(e.deltaY) < 40 ? 0.012 : 0.0022)), e.clientX, e.clientY); }, { passive: false });
  pad.addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const pan = 0.06 / SP.zoom.to; let used = true;
    switch (e.key) {
      case "ArrowLeft": S3.plan ? glide({ tx: clamp(SP.tx.to - pan, 0, 1) }) : glide({ az: SP.az.to + 0.1 }); break;
      case "ArrowRight": S3.plan ? glide({ tx: clamp(SP.tx.to + pan, 0, 1) }) : glide({ az: SP.az.to - 0.1 }); break;
      case "ArrowUp": S3.plan ? glide({ ty: clamp(SP.ty.to + pan, 0, SH) }) : glide({ tilt: clamp(SP.tilt.to + 0.06, TILT_MIN, TILT_MAX) }); break;
      case "ArrowDown": S3.plan ? glide({ ty: clamp(SP.ty.to - pan, 0, SH) }) : glide({ tilt: clamp(SP.tilt.to - 0.06, TILT_MIN, TILT_MAX) }); break;
      case "+": case "=": zoomBy(1.2, null, null, true); break;
      case "-": case "_": zoomBy(1 / 1.2, null, null, true); break;
      case "0": case "Home": resetView(); break;
      case "p": case "P": setPlan(!S3.plan); readout(); break;
      case "n": case "N": pickCase(((S3.sel < 0 ? -1 : S3.sel) + 1) % N); break;
      case "b": case "B": pickCase(((S3.sel < 0 ? 0 : S3.sel) + N - 1) % N); break;
      default: used = false;
    }
    if (used) e.preventDefault();
  });
}
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Escape" && !$("#card").hidden) { closeCard(); pad.focus(); return; }
  if ((e.key === "h" || e.key === "H") && !/INPUT|TEXTAREA|SELECT/.test((document.activeElement && document.activeElement.tagName) || "")) {
    setCinema(!cinemaOn);
    e.preventDefault();
  }
});
addEventListener("resize", measure);
new ResizeObserver(measure).observe($("#sheet"));
if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { tagMap.forEach(el => { el.dataset.sig = ""; }); measure(); });

/* ---------- boot ---------- */
readPalette(); themeLabel(); ledger();
$("#dock").textContent = say("footer"); $("#key-tog").textContent = say("key.toggle");
document.title = say("page.title"); $("h1").innerHTML = sayHTML("h1"); $("#back").textContent = say("guide.back");
[["#sw-t button[data-v='0']", "sw.raw"], ["#sw-t button[data-v='1']", "sw.erased"], ["#sw-by button[data-v='d']", "sw.byField"], ["#sw-by button[data-v='a']", "sw.byMech"],
 ["#b-plan", "btn.above"], ["#b-reset", "btn.reset"], ["#b-loupe", "btn.loupe"], ["#b-motion", "btn.motion"], ["#b-cinema", "btn.cinema"], ["#b-snapshot", "btn.snapshot"]].forEach(([q, k]) => { const b = $(q); if (b) { b.textContent = say(k); b.title = say("hint." + k); } });
[[".ctl", "aria.controls"], ["#sw-t", "aria.space"], ["#sw-by", "aria.tint"], [".ctl .seg:last-child", "aria.view"]].forEach(([q, k]) => $(q).setAttribute("aria-label", say(k)));

step = 0; S3.t = 0; S3.by = "d"; SP.keyMix.x = SP.keyMix.to = 0; readout(); guide(); measure();

function applyQueryState() {
  const qStep = parseInt(QS.get("step") || "", 10);
  if (qStep >= 1 && qStep <= STEPS.length) {
    go(qStep - 1);
  }
  const qLedger = QS.get("ledger");
  if (qLedger && CP[qLedger]) {
    openLedger(qLedger);
  }
  if (QS.get("plan") === "1") {
    setPlan(true);
    readout();
  }
  if (QS.get("cinema") === "1") {
    setCinema(true);
  }
}

GPU.onLost = () => useRenderer("2d");
(location.hash === "#canvas" ? Promise.resolve(false) : GPU.init($("#mapgpu"))).then(ok => {
  if (ok) GPU.palette(0, true);
  useRenderer(ok ? "gpu" : "2d");
  applyQueryState();
  if (SCREENSHOT_MODE || QS.has("step") || QS.has("ledger") || QS.has("plan") || QS.has("cinema")) {
    flush();
  }
  document.body.dataset.ready = "true";
});

/* Verification & automation handle */
window.__relief = {
  get mode() { return mode; },
  get errors() { return GPU.errors; },
  get why() { return GPU.why; },
  get quality() { return quality; },
  get glInfo() { return GPU.glInfo(); },
  flush,
  go: i => { go(i); flush(); },
  state: st => { setState(st, 0); flush(); },
  openLedger: k => { openLedger(k); flush(); },
  setCinema: on => { setCinema(on); flush(); },
  renderer: m => { useRenderer(m); flush(); },
  view: v => { Object.assign(S3.view, v); snapView(); flush(); },
  summits: () => {
    const mo = model(), sf = mo[S3.by], pr = projector(camOf(innerWidth, innerHeight));
    return sf.peak.map(p => p.n < 0 ? null : pr((p.n % GXN) * CELL, ((p.n / GXN) | 0) * CELL, Math.max(0, p.h - sf.sea) * VS).slice(0, 2).map(Math.round));
  },
  stats: () => {
    const mo = model(), sf = mo[S3.by];
    return {
      step: step + 1, t: S3.t, by: S3.by, ground: S3.ground, plan: S3.plan,
      links: S3.links, sel: S3.sel, iso: S3.iso, cinema: cinemaOn,
      hills: sf.hills, hillGroups: sf.hillGroups, islands: sf.isles.length,
      above: sf.above, max: sf.max, sea: sf.sea, bad: S3.bad
    };
  },
  settled: () => new Promise(r => { settledWaiters.push(r); invalidate(); })
};
