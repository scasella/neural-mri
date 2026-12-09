/* Lifted from topography/plate03/index.html by scripts/lift_relief_page.py; do not edit by hand. Bindings changed are listed in that script. */
"use strict";
let PX = 0, PY = 0, PD = 0;
function draw2d() {
  const t0 = performance.now(), cv = $("#map2d"), { ctx, w, h } = fit(cv);
  const titleBox = S3.keepOut[0] || [0, 0, 0, 0];
  const mo = model(), key = S3.by, sf = mo[key], G = geometry(sf), K = inks(), col = paint(G, K, S3.iso), small = w < 480;
  const { ca, sa, st, ct, k, S, cx, cy, tx, ty } = camOf(w, h), flat = S3.view.m > 0.995;
  const pr = (x, y, z) => { const dx = x - tx, dy = y - ty, u = dx * ca + dy * sa, v = dy * ca - dx * sa, dep = v * ct - z * st, p = 1 / (1 + k * dep);
    PX = cx + S * u * p; PY = cy - S * (v * st + z * ct) * p; PD = dep; };
  const far = 1 / Math.max(k, 1e-4), ex = tx + far * ct * sa, ey = ty - far * ct * ca, ez = far * st;     // where the eye is
  ctx.lineJoin = "round"; ctx.lineCap = "round";

  // the slab the model stands on, then the sea
  const ring = [[0, 0], [1, 0], [1, SH], [0, SH]];
  if (!flat) ring.forEach((a, q) => {
    const b = ring[(q + 1) & 3];
    if ((ex - a[0]) * (b[1] - a[1]) + (ey - a[1]) * (a[0] - b[0]) <= 0) return;                             // side faces away from the eye
    ctx.beginPath(); pr(a[0], a[1], 0); ctx.moveTo(PX, PY); pr(b[0], b[1], 0); ctx.lineTo(PX, PY); pr(b[0], b[1], -SLAB); ctx.lineTo(PX, PY); pr(a[0], a[1], -SLAB); ctx.lineTo(PX, PY); ctx.closePath();
    ctx.fillStyle = K.slab[q & 1]; ctx.fill(); ctx.strokeStyle = P.ink; ctx.lineWidth = 1; ctx.stroke();
  });
  ctx.beginPath(); ring.forEach((a, q) => { pr(a[0], a[1], 0); q ? ctx.lineTo(PX, PY) : ctx.moveTo(PX, PY); }); ctx.closePath();
  ctx.fillStyle = K.sea; ctx.fill(); ctx.strokeStyle = P.ink; ctx.lineWidth = 1; ctx.stroke();

  // land, farthest facet first; each facet carries its own coast and contour lines
  const order = (n, e) => Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.abs(b + 0.5 - e) - Math.abs(a + 0.5 - e));
  const io = order(NCX, ex / CELL), jo = order(NCY, ey / CELL), cells = G.cells, at = G.at;
  const lineInk = [rgba(P.ink, K.dark ? 0.36 : 0.3), rgba(P.ink, K.dark ? 0.66 : 0.6), rgba(P.ink, 0.82)], lineW = [0.6, 1.1, 1.1];
  for (let a = 0; a < NCY; a++) {
    const row = jo[a] * NCX;
    for (let b = 0; b < NCX; b++) {
      const id = at[row + io[b]]; if (id < 0) continue;
      const c = cells[id], v = c.v;
      ctx.beginPath(); for (let q = 0, o = 0; q < c.n; q++, o += 3) { pr(v[o], v[o + 1], v[o + 2]); q ? ctx.lineTo(PX, PY) : ctx.moveTo(PX, PY); } ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle = col[id]; ctx.lineWidth = 0.7; ctx.fill(); ctx.stroke();
      const ln = c.lines; if (!ln) continue;
      for (let o = 0; o < ln.length; o += 7) {
        const kind = ln[o + 6]; ctx.beginPath(); pr(ln[o], ln[o + 1], ln[o + 2]); ctx.moveTo(PX, PY); pr(ln[o + 3], ln[o + 4], ln[o + 5]); ctx.lineTo(PX, PY);
        ctx.strokeStyle = lineInk[kind]; ctx.lineWidth = lineW[kind]; ctx.stroke();
      }
    }
  }

  // graticule of the stored coordinates: only where positions can be read exactly
  const atEnd = S3.t === 0 || S3.t === 1;
  if (flat && S3.ground === "sh" && atEnd) {
    const [s, c0, c1] = RL.frame.sh[S3.t], step = niceStep(1 / s / 6);
    ctx.strokeStyle = P.ink; ctx.fillStyle = P.ink2; ctx.lineWidth = 1; ctx.font = "10px 'IBM Plex Mono',ui-monospace,monospace"; ctx.textBaseline = "alphabetic";
    ctx.textAlign = "center";
    for (let X = Math.ceil((c0 - 0.5 / s) / step + 0.3) * step; X < c0 + 0.5 / s - 0.3 * step; X += step) {
      pr((X - c0) * s + 0.5, 0, 0); ctx.beginPath(); ctx.moveTo(PX, PY); ctx.lineTo(PX, PY - 5); ctx.stroke(); ctx.fillText(String(+X.toFixed(6)), PX, PY - 8); }
    ctx.textAlign = "left";
    for (let Y = Math.ceil((c1 - SH / 2 / s) / step + 0.6) * step; Y < c1 + SH / 2 / s - 0.3 * step; Y += step) {
      pr(0, (Y - c1) * s + SH / 2, 0); ctx.beginPath(); ctx.moveTo(PX, PY); ctx.lineTo(PX + 5, PY); ctx.stroke();
      if (PX + 34 > titleBox[0] && PY > titleBox[1] - 6 && PY < titleBox[1] + titleBox[3] + 8) continue;        // the number would sit under the title block
      ctx.fillText(String(+Y.toFixed(6)), PX + 8, PY + 3.5); }
    pr(0, 0, 0); ctx.fillText("widest direction →", PX + 2, Math.min(h - 4, PY + 13));
    ctx.save(); ctx.translate(Math.max(10, PX - 6), PY - 2); ctx.rotate(-Math.PI / 2); ctx.fillText("second widest →", 0, 0); ctx.restore();
  }

  // pins: one per case, standing on the land or in the water
  const pos = mo.pos, pz = pinFeet(sf, pos), hit = S3.hit, foot = S3.foot, dep = S3.dep, vis = S3.vis, ord = S3.ord;
  for (let i = 0; i < N; i++) {
    const x = pos[2 * i], y = pos[2 * i + 1], z = pz[i];
    pr(x, y, z); foot[2 * i] = PX; foot[2 * i + 1] = PY;
    pr(x, y, z + PIN); hit[2 * i] = PX; hit[2 * i + 1] = PY; dep[i] = PD;
    vis[i] = flat || !occluded(sf, x, y, z + PIN, ex, ey, ez) ? 1 : 0;
  }
  ord.sort((a, b) => dep[b] - dep[a]);
  const tw = S3.sel >= 0 ? twinsOf(S3.sel) : [], hot = new Set(tw.map(x => x[1])); if (S3.sel >= 0) hot.add(S3.sel); if (S3.hover >= 0) hot.add(S3.hover);
  const r0 = small ? 1.9 : 2.6, RB = small ? 5 : 6, RT = small ? 4 : 5, rim = rgba(P.ink, 0.55);
  for (let q = 0; q < N; q++) {
    const i = ord[q]; if (hot.has(i)) continue;
    const c = C[i][key], dim = S3.iso >= 0 && c !== S3.iso, hx = hit[2 * i], hy = hit[2 * i + 1];
    if (!vis[i]) { ctx.globalAlpha = dim ? 0.06 : 0.2; ctx.fillStyle = P.s[c]; ctx.beginPath(); ctx.arc(hx, hy, r0 * 0.8, 0, 7); ctx.fill(); continue; }
    ctx.globalAlpha = dim ? 0.13 : 1; ctx.strokeStyle = rim; ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.moveTo(foot[2 * i], foot[2 * i + 1]); ctx.lineTo(hx, hy); ctx.stroke();
    ctx.fillStyle = P.s[c]; ctx.beginPath(); ctx.arc(hx, hy, r0, 0, 7); ctx.fill(); ctx.lineWidth = 0.6; ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // labels keep clear of each other and of the title block
  const boxes = [titleBox];
  for (const i of hot) if (i !== S3.hover) boxes.push([hit[2 * i] - 7, hit[2 * i + 1] - 7, 14, 14]);     // the selected case and its twins stay uncovered
  const FONT = small ? ["500 12.5px Spectral,Georgia,serif", "500 11px Spectral,Georgia,serif", "italic 500 11.5px Spectral,Georgia,serif", "500 9.5px 'IBM Plex Mono',ui-monospace,monospace"]
    : ["500 15px Spectral,Georgia,serif", "500 12px Spectral,Georgia,serif", "italic 500 13px Spectral,Georgia,serif", "500 10.5px 'IBM Plex Mono',ui-monospace,monospace"];
  const covered = (bx, by, W, H) => { let a = 0; for (const b of boxes) { const ox = Math.min(bx + W + 9, b[0] + b[2] + 9) - Math.max(bx, b[0]), oy = Math.min(by + H + 2, b[1] + b[3] + 2) - Math.max(by, b[1]); if (ox > 0 && oy > 0) a += ox * oy; } return a; };
  const tagAt = (x, y, name, num, kind, chip) => {
    const cw = chip ? (small ? 10 : 12) : 0;                                   // room for a chip of the hill's own tint, which ties the name to its hill
    ctx.font = FONT[kind]; const wn = ctx.measureText(name).width + cw; let wm = 0;
    if (num) { ctx.font = FONT[3]; wm = ctx.measureText(num).width + 5; }
    const W = wn + wm, H = kind === 0 ? (small ? 15 : 17) : 14, tries = [[-W / 2, -H - 9], [8, -H / 2 - 2], [-W - 8, -H / 2 - 2], [-W / 2, -H - 25], [-W / 2, 9], [-W / 2, -H - 41], [10, -H - 14], [-W - 10, -H - 14], [-W / 2, 25]];
    let bx = 0, by = 0, least = Infinity;
    for (const [ox, oy] of tries) {
      const cx2 = Math.max(3, Math.min(w - W - 3, x + ox)), cy2 = Math.max(3, Math.min(h - H - 3, y + oy)), a = covered(cx2, cy2, W, H);
      if (a < least) { least = a; bx = cx2; by = cy2; if (!a) break; }
    }
    boxes.push([bx, by, W, H]);
    if (by + H < y - 12 || by > y + 12) { ctx.strokeStyle = rgba(P.ink, 0.7); ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(x, by > y ? y + 4 : y - 5); ctx.lineTo(Math.max(bx + 4, Math.min(bx + W - 4, x)), by > y ? by + 1 : by + H); ctx.stroke(); }
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.lineWidth = 3.6; ctx.strokeStyle = P.paper;
    const base = by + H - 4;
    ctx.font = FONT[kind]; ctx.strokeText(name, bx + cw, base); ctx.fillStyle = kind === 1 ? P.ink2 : P.ink; ctx.fillText(name, bx + cw, base);
    if (num) { ctx.font = FONT[3]; ctx.strokeText(num, bx + wn + 5, base); ctx.fillStyle = P.ink; ctx.fillText(num, bx + wn + 5, base); }
    if (chip) { const r = small ? 3.2 : 3.8; ctx.beginPath(); ctx.arc(bx + r + 0.5, base - (kind === 0 && !small ? 5 : 4), r, 0, 7); ctx.lineWidth = 2.4; ctx.strokeStyle = P.paper; ctx.stroke(); ctx.fillStyle = chip; ctx.fill(); ctx.lineWidth = 0.9; ctx.strokeStyle = P.ink; ctx.stroke(); }
  };

  // twin links, drawn over the land and under the names
  const head = i => [pos[2 * i], pos[2 * i + 1], pz[i] + PIN];
  const span = (i, j) => Math.hypot(pos[2 * i] - pos[2 * j], pos[2 * i + 1] - pos[2 * j + 1]);
  const arc = (i, j, lift) => {
    const a = head(i), b = head(j), mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, mz = Math.max(a[2], b[2]) + lift; let top = [0, 0];
    ctx.beginPath();
    for (let s = 0; s <= 20; s++) { const f = s / 20, g = 1 - f; pr(g * g * a[0] + 2 * g * f * mx + f * f * b[0], g * g * a[1] + 2 * g * f * my + f * f * b[1], g * g * a[2] + 2 * g * f * mz + f * f * b[2]);
      s ? ctx.lineTo(PX, PY) : ctx.moveTo(PX, PY); if (s === 10) top = [PX, PY]; }
    ctx.stroke(); return top;
  };
  if (S3.links) {
    ctx.lineWidth = 0.9;
    // the matches first and light; the misses last, heavier and haloed, so the two counts can both be seen
    for (const [q, m, same] of RL.unseenTwins) if (same) { ctx.strokeStyle = rgba(P.ink, 0.42); arc(q, m, 0.03 + 0.22 * span(q, m)); }
    for (const [q, m, same] of RL.unseenTwins) if (!same) { ctx.setLineDash([]); ctx.lineWidth = 4; ctx.strokeStyle = rgba(P.paper, 0.85); arc(q, m, 0.03 + 0.22 * span(q, m));
      ctx.setLineDash([4, 3]); ctx.lineWidth = 2; ctx.strokeStyle = P.revise; arc(q, m, 0.03 + 0.22 * span(q, m)); }
    ctx.setLineDash([]);
  }
  ctx.lineWidth = 1.5; ctx.strokeStyle = P.ink;
  tw.forEach(([, j]) => { ctx.setLineDash(C[j].a === C[S3.sel].a ? [] : [5, 4]); arc(S3.sel, j, 0.07 + 0.3 * span(S3.sel, j)); });
  ctx.setLineDash([]);

  // hills: a spot height on the highest point each category leads, a name alone on its other hills
  const names = key === "a" ? MECH_SHORT : FIELD_SHORT;
  sf.isles.map(o => ({ o, main: sf.peak[o.c].n === o.n })).filter(e => S3.iso < 0 || e.o.c === S3.iso).sort((a, b) => (b.main - a.main) || (b.o.h - a.o.h)).forEach(({ o, main }) => {
    if (o.h - sf.sea < CONTOUR || (!main && small)) return;                 // islets under one contour carry no name
    pr((o.n % GXN) * CELL, ((o.n / GXN) | 0) * CELL, (o.h - sf.sea) * VS);
    if (main) { ctx.fillStyle = P.ink; ctx.beginPath(); ctx.moveTo(PX - 3.5, PY + 2.5); ctx.lineTo(PX, PY - 3.5); ctx.lineTo(PX + 3.5, PY + 2.5); ctx.closePath(); ctx.fill(); }
  });

  for (const i of hot) {
    const big = i === S3.sel, hx = hit[2 * i], hy = hit[2 * i + 1];
    ctx.strokeStyle = P.ink; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(foot[2 * i], foot[2 * i + 1]); ctx.lineTo(hx, hy); ctx.stroke();
    ctx.fillStyle = P.s[C[i][key]]; ctx.beginPath(); ctx.arc(hx, hy, big ? RB : RT, 0, 7); ctx.fill(); ctx.lineWidth = big ? 2.4 : 1.4; ctx.stroke(); vis[i] = 1;
  }
  const otherName = i => key === "a" ? FIELD_SHORT[C[i].d] : MECH_SHORT[C[i].a];      // the pin's colour says one thing, its tag the other
  const marked = S3.sel >= 0 ? [S3.sel, ...tw.map(x => x[1])] : []; let mx = 0, my = 0;
  marked.forEach(i => { mx += hit[2 * i] / marked.length; my += hit[2 * i + 1] / marked.length; });
  const said = marked.map(otherName), oneTag = said.every(n => n === said[0]);                   // when all four say the same thing, it is said once
  const tags = !marked.length ? [] : oneTag ? [[S3.sel, `all ${marked.length === 4 ? "four" : marked.length}: ${said[0]}`]] : marked.map((i, q) => [i, said[q]]);
  if (false) tags.forEach(([i, name], q) => {       // tags fan out from the middle of the four pins, each on a short leader; they step aside for the trails
    const hx = hit[2 * i], hy = hit[2 * i + 1], a0 = Math.hypot(hx - mx, hy - my) < 5 ? q * 1.57 - 1.57 : Math.atan2(hy - my, hx - mx);
    ctx.font = FONT[2]; const W = ctx.measureText(name).width, H = small ? 13 : 15; let bx = 0, by = 0, done = false;
    for (const rad of small ? [22, 34, 48, 64] : [30, 46, 64, 84]) { for (const da of [0, 0.45, -0.45, 0.9, -0.9, 1.4, -1.4]) {
      const cs = Math.cos(a0 + da), sn = Math.sin(a0 + da);
      bx = hx + cs * rad - (cs > 0.35 ? 0 : cs < -0.35 ? W : W / 2); by = hy + sn * rad - H / 2;
      if (bx < 3 || by < 3 || bx + W > w - 3 || by + H > h - 3) continue;
      if (!boxes.some(b => bx < b[0] + b[2] + 4 && bx + W + 4 > b[0] && by < b[1] + b[3] + 2 && by + H + 2 > b[1])) { done = true; break; } }
      if (done) break; }
    boxes.push([bx, by, W, H]);
    const ax = Math.max(bx, Math.min(bx + W, hx)), ay = Math.max(by, Math.min(by + H, hy));
    ctx.strokeStyle = P.ink; ctx.lineWidth = 0.9; ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(ax, ay); ctx.stroke();
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.lineWidth = 3.6; ctx.strokeStyle = P.paper; ctx.strokeText(name, bx, by + H - 4); ctx.fillStyle = P.ink; ctx.fillText(name, bx, by + H - 4);
  });
  for (const i of marked) {             // pin heads again, over the leaders
    ctx.fillStyle = P.s[C[i][key]]; ctx.strokeStyle = P.ink; ctx.lineWidth = i === S3.sel ? 2.4 : 1.4; ctx.beginPath(); ctx.arc(hit[2 * i], hit[2 * i + 1], i === S3.sel ? RB : RT, 0, 7); ctx.fill(); ctx.stroke();
  }
  S3.perf.draw = performance.now() - t0;
}
