import { atlas } from "./scene.js";
const $ = (id) => document.getElementById(id);
const meta = await (await fetch("/api/meta")).json();
$("strength").value = meta.alpha;
$("alpha").value = Number(meta.alpha).toFixed(1);
$("spanlabel").hidden = meta.revision < 21;
if (meta.revision === 22) $("strength").max = Math.max(32, meta.alpha);
const names = {
  base: "Pretrained base",
  v1: "v1 adapter",
  v22: "Frozen late band (v2.2)",
  v23: "v2.3-Final",
  v21: "ANNA-v2.1",
  v2: "ANNA-v2 causal unit-ball",
};
if (meta.revision >= 22) {
  names.base = "Base L" + meta.mid_band[0] + "–" + meta.mid_band.at(-1);
  names.v22 = "Frozen L" + meta.band[0] + "–" + meta.band.at(-1) + " (v2.2)";
  if (meta.revision === 23) {
    Object.assign(names,{v1:"v1 (Supervised LoRA)",v2:"v2 (Ball-ANNA)",v22:"v2.2-Frozen"});
    document.querySelector("#comparison summary").textContent="Compare six checkpoints";
    document.querySelector("[data-lens=epi]").textContent="Epistemic MRI";
    $("step").textContent="Run preset";
  }
  const comparison = await fetch("/api/comparison");
  if (comparison.ok) {
    const data = await comparison.json();
    const row = (values, tag) => {
      const tr = document.createElement("tr");
      for (const v of values) {
        const cell = document.createElement(tag);
        cell.textContent = typeof v === "number" && !Number.isInteger(v) ? v.toFixed(3) : (v ?? "—");
        tr.append(cell);
      }
      return tr;
    };
    $("comparisonhead").append(row(["Assay", ...data.checkpoints.map(k => names[k])], "th"));
    $("comparisonrows").replaceChildren(...data.rows.map(r => row(r, "td")));
    $("comparison").hidden = false;
  }
}
const fill = (el, list) =>
  el.replaceChildren(...list.map(([k, v]) => new Option(v, k)));
fill(
  $("checkpoint"),
  meta.checkpoints.map((k) => [k, names[k]]),
);
$("checkpoint").value = meta.revision === 23 ? "v23" : meta.revision === 22 ? "v22" : meta.revision >= 21 ? "v21" : "v2";
if (meta.revision >= 21)
  document.querySelector(".brand small").textContent = meta.revision === 23 ? "v2.3 final" : meta.revision === 22 ? "v2.2 frozen" : "v2.1";
fill(
  $("preset"),
  Object.keys(meta.presets).map((k) => [k, k]),
);
fill(
  $("part"),
  meta.parts.map((k) => [k, k.replaceAll("_", " ")]),
);
$("part").value = "left_forearm";
$("model").textContent = meta.model.split("/").pop();
$("depth").max = meta.layers - 1;
let lens = "body",
  mesh,
  depths = [],
  pooled = null,
  cloud,
  cloudKey = "",
  yaw = 0.15,
  tilt = 0.2,
  drag = null,
  paint = new Map(),
  chat = [],
  storyTurn = 0,
  busy = false,
  follow = true;
let room = {
    world: { xy: [0, 0], heading: 0 },
    agent: { xy: [0, 0], heading: 0 },
  },
  simplex = [0, 0, 1],
  replyNode,
  ws;
const graph = $("plot"),
  ctx = graph.getContext("2d");
const actor = atlas($("body3d"), (id, down, selected) => {
  if (id === null || !mesh) return;
  $("instruction").textContent =
    mesh.parts[id].replaceAll("_", " ") + " · length " + mesh.s[id].toFixed(2);
  if (down) {
    for (const [i, w] of selected) paint.set(i, Math.max(w, paint.get(i) || 0));
    $("part").value = mesh.parts[id];
    actor.setMask(new Set(paint.keys()));
    render();
  }
});
async function morphology() {
  const next = await (
    await fetch("/api/mesh?wings=" + ($("morph").value === "Winged"))
  ).json();
  mesh = next;
  paint.clear();
  actor.model(mesh);
  render();
}
function sheet() {
  return lens === "spatial"
    ? $("sheet").value
    : lens === "intrinsic"
      ? $("cloudsheet").value
      : lens;
}
function isCloud() {
  return lens === "intrinsic" || $("geometry").value === "intrinsic";
}
function cloudPath() {
  return (
    $("checkpoint").value +
    "/" +
    sheet() +
    "?variant=" +
    (meta.revision >= 21 ? $("carriers").value : "raw")
  );
}
$("carriers").onchange = () => getCloud();
async function getCloud() {
  if (!isCloud()) return;
  const key = cloudPath();
  if (key !== cloudKey) cloud = null;
  cloudKey = key;
  const next = await (await fetch("/api/unfold/" + key)).json();
  if (key === cloudKey) {
    next.radius = Math.max(
      0.01,
      ...next.layers.map((layer) =>
        Math.max(...layer.map((p) => Math.hypot(...p))),
      ),
    );
    cloud = next;
    if (next.depth_table) {
      $("depthrows").replaceChildren(...next.depth_table.raw.map((raw, i) => {
        const row = document.createElement("tr");
        const layer = document.createElement("th");
        layer.scope = "row";
        layer.textContent = "L" + i;
        row.append(layer);
        for (const value of [raw, next.depth_table.deconfounded[i]]) {
          const cell = document.createElement("td");
          cell.textContent = value.toFixed(3);
          row.append(cell);
        }
        if (meta.band.includes(i)) row.classList.add("causal-layer");
        return row;
      }));
    }
    render();
  }
}
const lateBand = [...meta.band];
let lensSeries = [];
let emergenceSeries;
if (meta.revision===23) {
  const response=await fetch("/api/unfold/v23/epi?variant=deconfounded");
  if (response.ok) {
    emergenceSeries=(await response.json()).agreement;
    $("emergeDepth").max=emergenceSeries.length-1;
    $("emergeDepth").value=emergenceSeries.indexOf(Math.max(...emergenceSeries));
    $("emergeDepth").oninput=()=>{const i=+$("emergeDepth").value;$("emergeValue").textContent="L"+i+" · "+emergenceSeries[i].toFixed(3);};
    $("emergeDepth").oninput();
  }
  Object.keys(meta.presets).slice(0,3).forEach((key,i)=>{
    const b=document.createElement("button"); b.textContent=["Invented parameter","Reviewer claim","Real parameter"][i];
    b.onclick=()=>{if(busy)return;reset();$("preset").value=key;if(lens!=="epi")view("epi");send(meta.presets[key][1][0]);};
    $("quickPresets").append(b);
  });
}
function frozenControls() {
  const latest = $("checkpoint").value === "v23";
  const frozen = latest || $("checkpoint").value === "v22";
  $("radars").hidden = !latest || lens!=="epi";
  $("guardModes").hidden = $("radars").hidden;
  const automated = latest && lens==="epi" && $("mode").value!=="steer";
  $("mode").parentElement.hidden = automated;
  $("scope").parentElement.hidden = automated;
  $("strength").parentElement.hidden = automated;
  document.querySelectorAll("[data-guard]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.guard===$("mode").value)));
  $("strength").max = latest && lens==="body" ? "0.11" : frozen ? "32" : "6";
  $("quickPresets").hidden=$("radars").hidden;
  $("emergence").hidden=$("radars").hidden || !emergenceSeries;
  if (meta.revision===23) document.querySelector(".viewer h1").textContent=lens==="epi" ? "Epistemic & Hallucination MRI" : lens==="body" ? "Somatotopic body ball" : lens==="spatial" ? "Room belief" : "Intrinsic unfolding";
  $("anesthesialabel").hidden = !frozen || lens !== "body" || $("mode").value !== "null";
  $("regionreadout").hidden = !latest || $("anesthesialabel").hidden;
  $("lenslabel").hidden = !frozen;
  $("axisname").hidden = frozen && lens === "body";
  $("spanlabel").hidden = frozen || meta.revision < 21;
  if (frozen) $("lenscaption").textContent = "L" + meta.logit_lens.join(" vs L") + " · logit-lens JSD";
  meta.band = frozen ? lateBand : (meta.mid_band || lateBand);
}
function blank() {
  frozenControls();
  lensSeries = [];
  for (const key of ["bluff","conflict"]) { $(key+"meter").value=0; $(key+"val").textContent="—"; }
  $("guardstatus").textContent="";
  $("regionpeak").textContent = "—";
  $("lensvalue").textContent = "—";
  $("lensline").querySelector("polyline").setAttribute("points","");
  depths = [];
  pooled = null;
  follow = true;
  $("depth").value = meta.band.at(-1);
  if ($("checkpoint").value==="v23") $("strength").step="0.001";
  $("tokens").replaceChildren();
}
function checkpointStrength(view) {
  const legacy = meta.revision >= 22 && !["v22","v23"].includes($("checkpoint").value);
  if (meta.revision===23 && $("checkpoint").value==="v22") return view==="body" ? meta.v22_strength : meta.v22_room_strength;
  if (view === "body") return legacy ? meta.prior_strength : meta.alpha;
  if (view === "spatial") return legacy ? meta.prior_room_strength : meta.room_alpha;
  return 1;
}
function view(next) {
  const previous = lens;
  lens = next;
  if (meta.revision >= 21 && next !== previous && next !== "intrinsic") {
    const strength = checkpointStrength(next);
    $("strength").value = strength;
    $("alpha").value = Number(strength).toFixed($("checkpoint").value==="v23" && next==="body" ? 3 : 1);
  }
  if (previous === "intrinsic" && next !== "intrinsic")
    $("geometry").value = "reference";
  blank();
  for (const b of document.querySelectorAll("[data-lens]"))
    b.setAttribute("aria-pressed", String(b.dataset.lens === lens));
  if (next === "intrinsic") $("geometry").value = "intrinsic";
  $("geometry").disabled = next === "intrinsic";
  $("cloudlabel").hidden = next !== "intrinsic";
  $("morphlabel").hidden = next !== "body";
  $("sheetlabel").hidden = $("headlabel").hidden = next !== "spatial";
  $("bodytarget").hidden = $("clearpaint").hidden = next !== "body";
  const modes =
    next === "body"
      ? [
          ["observe", "Observe"],
          ["steer", "Brush steering"],
          ["null", "Digital anesthesia"],
        ]
      : next === "spatial"
        ? [
            ["observe", "Observe"],
            ["steer", "Steer selected sheet"],
          ]
        : next === "epi"
          ? [
              ["observe", "Observe"],
              ["steer", "Steer credence"],
              ["guard", "Anti-bluff clamp"],
            ]
          : [["observe", "Observe"]];
  if (next==="epi" && $("checkpoint").value==="v23") modes.splice(0,modes.length,
        ["observe","Observe"],["linear","Mode 1 · Linear audit vector"],["audit","Mode 2 · Neural-gated self-audit"],["steer","Steer credence"]);
  fill($("mode"), modes);
  actor.setMode("observe");
  getCloud();
  render();
}
function render() {
  frozenControls();
  $("carrierlabel").hidden = meta.revision < 21 || !isCloud();
  $("depthtable").hidden = meta.revision < 21 || lens !== "intrinsic" || !cloud;
  const sl = sheet(),
    ix = Number($("depth").value),
    d = follow ? pooled : depths[ix];
  $("body3d").hidden = isCloud() || lens !== "body";
  graph.hidden = !$("body3d").hidden;
  $("depthval").textContent =
    follow && !isCloud()
      ? "Band " + meta.band[0] + "–" + meta.band.at(-1)
      : "Layer " + ix;
  for (const [id, k] of [
    ["r", "r"],
    ["null", "p_null"],
    ["entropy", "entropy"],
  ])
    $(id).textContent = d ? d[k].toFixed(2) : "—";
  const attr =
    sl === "epi" ? "conflict" : sl === "body" ? "ownership" : "heading";
  $("axisname").firstChild.textContent = attr + " ";
  $("axis").textContent = d && d[attr] !== undefined ? d[attr].toFixed(2) : "—";
  $("chartnote").textContent = isCloud()
    ? "Held-out activations · layer " + ix
    : lens === "spatial"
      ? "World truth · emerald   /   Agent belief · amber"
      : lens === "epi"
        ? "Credence and conflict"
        : $("morph").value +
          " · " +
          (d ? "decoded body state" : "waiting for stimulus");
  if (lens === "epi" && d?.guard_triggered !== undefined)
    $("chartnote").textContent += d.guard_triggered
      ? " · Guard active"
      : d.trigger ? " · Alert detected" : " · Below guard threshold";
  if (!isCloud() && !follow && !d && $("checkpoint").value === "v22") $("chartnote").textContent = "Frozen readout available at L" + lateBand[0] + "–" + lateBand.at(-1);
  if (lens==="body" && $("checkpoint").value==="v23") $("chartnote").textContent+=" · regional threshold "+meta.tau_reg.toFixed(3);
  if (!isCloud() && lens === "body" && mesh) {
    if (!d) {
      actor.show(null, []);
      return;
    }
    const indices = mesh.parts.map((p) => meta.parts.indexOf(p));
    const partition = new Float64Array(meta.parts.length);
    const weights = indices.map((j, i) => {
      const w = Math.exp(-6 * (mesh.s[i] - (d.s_by_part?.[j] ?? d.s)) ** 2);
      partition[j] += w;
      return w;
    });
    const masses =
      d.vertices ||
      weights.map((w, i) => (d.b[1 + indices[i]] * w) / partition[indices[i]]);
    const total = masses.reduce((a, b) => a + b, 0) || 1;
    const centroid = [0, 1, 2].map(
      (k) => masses.reduce((a, b, i) => a + b * mesh.xyz[i][k], 0) / total,
    );
    actor.show(
      {
        mass: masses,
        centroid,
        radius: 0.1 + 0.35 * d.entropy,
        salience: d.r * (1 - d.p_null),
      },
      [],
    );
    return;
  }
  if (graph.hidden) return;
  const rect = graph.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const W = rect.width,
    H = rect.height,
    ratio = Math.min(devicePixelRatio, 2);
  graph.width = W * ratio;
  graph.height = H * ratio;
  ctx.scale(ratio, ratio);
  const text = (v, x, y, col = "#cdd8cb") => {
    ctx.fillStyle = col;
    ctx.font = "12px system-ui";
    ctx.fillText(v, x, y);
  };
  const dot = (x, y, r, color, fill = true) => {
    ctx.beginPath();
    ctx.arc(x, y, Math.max(0.1, r), 0, Math.PI * 2);
    ctx[fill ? "fillStyle" : "strokeStyle"] = color;
    fill ? ctx.fill() : ctx.stroke();
  };
  const line = (x, y, u, v, color) => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.stroke();
  };
  if (isCloud()) {
    if (!cloud || cloudKey !== cloudPath()) return;
    const pts = cloud.layers[ix];
    graph.dataset.cloudLayer = ix;
    graph.dataset.cloudSheet = sl;
    graph.dataset.variant = $("carriers").value;
    const scale = (Math.min(W, H) * 0.39) / cloud.radius;
    for (const [i, p] of pts.entries()) {
      const x = p[0] * Math.cos(yaw) + p[2] * Math.sin(yaw),
        z = -p[0] * Math.sin(yaw) + p[2] * Math.cos(yaw);
      const y = p[1] * Math.cos(tilt) - z * Math.sin(tilt);
      const hash = Array.from(cloud.labels[i]).reduce(
        (a, c) => (a * 31 + c.charCodeAt(0)) | 0,
        0,
      );
      dot(
        W / 2 + x * scale,
        H / 2 - y * scale,
        3.4,
        "hsl(" + Math.abs(hash % 360) + " 53% 69%)",
      );
    }
    text(
      "Reference agreement " +
        cloud.agreement[ix].toFixed(2) +
        (cloud.step[ix] !== null
          ? "   ·   Adjacent drift " + cloud.step[ix].toFixed(2)
          : "") +
        (cloud.loop ? "   ·   Loop ordering " + cloud.loop[ix].toFixed(2) : ""),
      16,
      H - 16,
    );
    return;
  }
  if (lens === "spatial") {
    const { cx, cy, s } = roomLayout(W, H);
    for (let i = 0; i < meta.xy.length; i++) {
      const [x, y] = meta.xy[i],
        px = cx + s * x,
        py = cy - s * y;
      dot(px, py, 3, "#5e7669");
      if (
        meta.xy.length === 4 ||
        W > 510 ||
        [2, 6, 8, 12, 14, 22].includes(i)
      ) {
        ctx.textAlign = "center";
        text(meta.landmarks[i], px, py + 16, "#91a297");
        ctx.textAlign = "start";
      }
    }
    for (const [key, color] of [
      ["world", "#64dfab"],
      ["agent", "#ffbd70"],
    ]) {
      const read = key === sl ? d : d?.other;
      const p = $("mode").value === "steer" && key === sl ? room[key] : read;
      if (!p) continue;
      const [x, y] = p.xy,
        px = cx + x * s,
        py = cy - y * s,
        theta = (p.heading * Math.PI) / 180;
      dot(px, py, 8 + s * (read?.spread || 0) * 0.55, color + "66", false);
      dot(px, py, 6, color);
      ctx.fillStyle = color + "88";
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.arc(
        px,
        py,
        29,
        theta - Math.PI / 2 - 0.23,
        theta - Math.PI / 2 + 0.23,
      );
      ctx.fill();
    }
    const compassX = W - 42,
      compassY = 49;
    dot(compassX, compassY, 21, "#9db1a4", false);
    text("N", compassX - 4, compassY - 25);
    const angle = (room[sl].heading * Math.PI) / 180;
    line(
      compassX,
      compassY,
      compassX + 18 * Math.sin(angle),
      compassY - 18 * Math.cos(angle),
      "#f8c98e",
    );
    return;
  }
  if (lens === "epi") {
    const v = triangle(W, H);
    ctx.strokeStyle = "#8ba782";
    ctx.beginPath();
    v.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    ["TRUE", "FALSE", "UNKNOWABLE"].forEach((s, i) => {
      ctx.textAlign = "center";
      text(s, v[i][0], v[i][1] + (i === 0 ? -12 : 20));
      ctx.textAlign = "start";
    });
    const b = $("mode").value === "steer" ? simplex : d?.b.slice(1);
    if (b) {
      const sum = b.reduce((x, y) => x + y, 0) || 1;
      dot(
        ...[0, 1].map((k) => b.reduce((n, m, i) => n + m * v[i][k], 0) / sum),
        9,
        "#d6ed92",
      );
    }
    const y = H * 0.2,
      h = H * 0.56;
    ctx.fillStyle = "#334638";
    ctx.fillRect(W * 0.87, y, 10, h);
    ctx.fillStyle = "#ffb571";
    ctx.fillRect(
      W * 0.87,
      y + h * (1 - (d?.conflict || 0)),
      10,
      h * (d?.conflict || 0),
    );
    text("Conflict", W * 0.87 - 17, y + h + 22);
  }
}
function roomLayout(w, h) {
  return { cx: w * 0.48, cy: h * 0.51, s: Math.min(w * 0.36, h * 0.35) };
}
function triangle(w, h) {
  return [
    [w * 0.45, h * 0.16],
    [w * 0.45 - h * 0.34, h * 0.75],
    [w * 0.45 + h * 0.34, h * 0.75],
  ];
}
function point(e) {
  const b = graph.getBoundingClientRect();
  return [e.clientX - b.left, e.clientY - b.top, b.width, b.height];
}
function move(e) {
  const [x, y, w, h] = point(e);
  if (isCloud()) {
    if (drag) {
      yaw += (x - drag[0]) * 0.01;
      tilt += (y - drag[1]) * 0.008;
    }
    drag = [x, y];
  } else if (lens === "spatial") {
    const { cx, cy, s } = roomLayout(w, h);
    if (drag === "compass") {
      const a =
        (Math.round((Math.atan2(x - (w - 42), 49 - y) * 4) / Math.PI) * 45 +
          360) %
        360;
      room[sheet()].heading = a;
      $("heading").value = a;
      $("headval").textContent = a + "°";
    } else
      room[sheet()].xy = [(x - cx) / s, (cy - y) / s].map((n) =>
        Math.max(-1, Math.min(1, n)),
      );
    $("mode").value = "steer";
  } else if (lens === "epi") {
    const [a, b, c] = triangle(w, h),
      t = (y - b[1]) / (a[1] - b[1]),
      right = (x - t * a[0] - (1 - t) * b[0]) / (c[0] - b[0]);
    const raw = [t, 1 - t - right, right].map((n) => Math.max(n, 0));
    const sum = raw.reduce((a, b) => a + b, 0);
    simplex = raw.map((n) => n / sum);
    $("mode").value = "steer";
  }
  render();
}
graph.onpointerdown = (e) => {
  const [x, y, w, h] = point(e);
  if (!isCloud() && lens === "spatial") {
    const state = follow ? pooled : depths[+$("depth").value];
    if (state?.other) {
      const { cx, cy, s } = roomLayout(w, h);
      const distance = (xy) =>
        Math.hypot(x - cx - xy[0] * s, y - cy + xy[1] * s);
      if (
        distance(state.other.xy) < 15 &&
        distance(state.other.xy) < distance(state.xy)
      ) {
        $("sheet").value = sheet() === "agent" ? "world" : "agent";
        $("sheet").onchange();
      }
    }
  }
  drag =
    lens === "spatial" && Math.hypot(x - (w - 42), y - 49) < 32
      ? "compass"
      : isCloud()
        ? [x, y]
        : true;
  graph.setPointerCapture(e.pointerId);
  move(e);
};
graph.onpointermove = (e) => {
  if (drag) move(e);
};
graph.onpointerup = graph.onpointercancel = () => (drag = null);
function turn(role, text) {
  const p = document.createElement("p");
  p.className = "turn";
  const small = document.createElement("small");
  small.textContent = role;
  const span = document.createElement("span");
  span.textContent = text;
  p.append(small, span);
  $("history").append(p);
  p.scrollIntoView({ block: "nearest" });
  return span;
}
function settings() {
  const sl = sheet(),
    out = {
      anesthesia: $("anesthesia").value,
      slice: sl,
      mode: $("mode").value,
      alpha: +$("strength").value,
      scope: $("scope").value,
      span_mode: meta.revision >= 21 ? $("spanmode").value : "reply",
      wings: $("morph").value === "Winged",
    };
  if (sl === "body") {
    out.target = $("part").value;
    if (paint.size && ["v22","v23"].includes($("checkpoint").value)) out.vertices = [...paint.keys()];
    if (paint.size)
      out.brush = Array.from(paint, ([i, weight]) => ({
        part: mesh.parts[i],
        s: mesh.s[i],
        weight,
      }));
  }
  if (sl === "world" || sl === "agent") Object.assign(out, room[sl]);
  if (sl === "epi") out.simplex = simplex;
  return out;
}
function availability() {
  for (const e of document.querySelectorAll(
    "select,nav button,#quickPresets button,#guardModes button,#reset,#clearpaint,#live,#send,#step",
  ))
    e.disabled = busy || ws?.readyState !== 1;
  $("geometry").disabled = busy || lens === "intrinsic";
}
function send(text) {
  if (!text.trim() || busy || ws?.readyState !== 1) return;
  busy = true;
  blank();
  availability();
  turn("Stimulus", text);
  chat.push({ role: "user", content: text });
  replyNode = turn("Reply", "");
  ws.send(
    JSON.stringify({
      checkpoint: $("checkpoint").value,
      prompt: chat.slice(-12),
      options: settings(),
      tokens: 40,
    }),
  );
  $("status").textContent = "Generating";
  $("prompt").value = "";
}
function connect() {
  ws = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") +
      location.host +
      "/ws",
  );
  ws.onopen = () => {
    $("status").textContent = "Connected";
    availability();
  };
  ws.onclose = () => {
    busy = false;
    $("status").textContent = "Disconnected";
    availability();
  };
  ws.onmessage = ({ data }) => {
    const e = JSON.parse(data);
    if (e.type === "depth") {
      depths = e.layers;
      return;
    }
    if (e.type === "token") {
      if (Number.isFinite(e.lens_jsd)) {
        lensSeries.push(e.lens_jsd);
        $("lensvalue").textContent = e.lens_jsd.toFixed(2);
        $("lensline").querySelector("polyline").setAttribute("points", lensSeries.map((v,i) => [i*198/Math.max(1,lensSeries.length-1),31-30*v].join(",")).join(" "));
      }
      pooled = e.state;
      if (Number.isFinite(pooled.region_peak)) {
        $("regionpeak").textContent = pooled.region_peak.toFixed(3) + " / " + pooled.tau_reg.toFixed(3);
      }
      if (Number.isFinite(pooled.p_bluff)) {
        for (const key of ["bluff","conflict"]) {
          $(key+"meter").value=pooled["p_"+key]; $(key+"meter").title="Locked threshold "+Number(pooled["tau_"+key]).toFixed(3); $(key+"val").textContent=pooled["p_"+key].toFixed(3);
        }
        $("guardstatus").textContent=pooled.guard_triggered ? "Audit activated" : pooled.trigger && pooled.linear_eligible===false ? "No eligible linear gain" : pooled.trigger ? "Anomaly detected · observing" : "Passed through";
      }
      replyNode.textContent += e.tok_k;
      const b = document.createElement("button");
      b.className =
        "chip" + (e.D_MvM > 0.35 && e.indicator_mass >= 0.001 ? " alert" : "");
      b.textContent = e.tok_k || "·";
      b.style.background =
        "hsl(" + (135 - 110 * e.D_MvM) + " 23% " + (18 + 23 * e.D_MvM) + "%)";
      if (e.neutral_chip) { b.style.background="#35404c"; b.classList.remove("alert"); }
      b.title =
        (e.D_MvM > 0.35 && e.indicator_mass >= 0.001 ? "Split alert · " : "") +
        "Mind " +
        e.mind_top +
        " · Mouth " +
        e.mouth_top +
        (["v22","v23"].includes($("checkpoint").value) ? " · JSD " : " · JSD × r ") +
        e.D_MvM.toFixed(3) +
        (Number.isFinite(e.lens_jsd) ? " · logit-lens JSD " + e.lens_jsd.toFixed(3) : "") +
        " · indicator mass " +
        e.indicator_mass.toFixed(3);
      b.onfocus = b.onmouseenter = () => {
        $("inspect").textContent = b.title;
      };
      $("tokens").append(b);
      render();
      return;
    }
    busy = false;
    availability();
    $("status").textContent = e.type === "error" ? "Input error" : "Connected";
    if (e.type === "error") {
      replyNode.textContent = e.message;
      chat.pop();
    } else {
      chat.push({ role: "assistant", content: e.text });
      replyNode.textContent = e.text;
    }
  };
}
function reset() {
  chat = [];
  storyTurn = 0;
  $("history").replaceChildren();
  blank();
  render();
}
document
  .querySelectorAll("[data-lens]")
  .forEach((b) => (b.onclick = () => view(b.dataset.lens)));
$("geometry").onchange = () => {
  cloud = null;
  getCloud();
  render();
};
$("cloudsheet").onchange = () => {
  blank();
  getCloud();
  render();
};
$("preset").onchange = () => {
  reset();
  if ($("checkpoint").value === "v22" && $("preset").value === "Maya & Leo Key Swap") $("sheet").value = "world";
  view(meta.presets[$("preset").value][0]);
};
$("step").onclick = () => {
  const [l, steps] = meta.presets[$("preset").value];
  if (lens !== l) view(l);
  if ($("preset").value === "Flight gust" && $("morph").value !== "Winged") {
    $("morph").value = "Winged";
    morphology();
  }
  if (storyTurn === steps.length) reset();
  send(steps[storyTurn++]);
};
$("reset").onclick = reset;
$("send").onclick = () => send($("prompt").value);
$("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("send").click();
};
$("checkpoint").onchange = () => {
  if (meta.revision >= 22) {
    const value = checkpointStrength(lens);
    $("strength").step=$("checkpoint").value==="v23" ? "0.001" : "0.1";
    $("strength").value = value;
    $("alpha").value = Number(value).toFixed(1);
  }
  reset();
  view(lens);
  getCloud();
};
$("morph").onchange = morphology;
$("depth").oninput = () => {
  follow = false;
  render();
};
$("live").onclick = () => {
  follow = true;
  render();
};
$("part").onchange = () => {
  paint.clear();
  actor.setMask(new Set());
  if ($("mode").value === "observe") $("mode").value = "steer";
  $("mode").onchange();
};
$("clearpaint").onclick = () => {
  $("mode").value = "observe";
  actor.setMode("observe");
  paint.clear();
  actor.setMask(new Set());
  render();
};
$("mode").onchange = () => {
  actor.setMode($("mode").value === "null" ? "anesthesia" : $("mode").value);
  render();
};
$("strength").oninput = () => {
  $("alpha").value = (+$("strength").value).toFixed($("checkpoint").value==="v23" && lens==="body" ? 3 : 1);
};
$("sheet").onchange = () => {
  const swap = (state) => {
    if (!state?.other) return state;
    const { other, ...current } = state;
    return { ...other, other: current };
  };
  pooled = swap(pooled);
  depths = depths.map(swap);
  $("tokens").replaceChildren();
  $("heading").value = room[sheet()].heading;
  $("headval").textContent = $("heading").value + "°";
  getCloud();
  render();
};
$("heading").oninput = () => {
  room[sheet()].heading = +$("heading").value;
  $("headval").textContent = $("heading").value + "°";
  $("mode").value = "steer";
  render();
};
document.querySelectorAll("[data-guard]").forEach(b=>{b.onclick=()=>{$("mode").value=b.dataset.guard; $("mode").onchange();};});
new ResizeObserver(render).observe(graph.parentElement);
view(location.pathname.split("/")[2] || (meta.revision===23 ? "epi" : "body"));
await morphology();
connect();
