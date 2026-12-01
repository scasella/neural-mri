import { atlas } from "./scene.js";
const $ = (id) => document.getElementById(id);
const fetchJSON = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw Error(r.statusText);
  return r.json();
};
const meta = await fetchJSON("/api/meta");
let data,
  ws,
  ckpt = "aligned",
  lens = "body",
  mode = "observe",
  busy = false,
  turns = [],
  pending,
  reply,
  playing = false,
  sweeping;
let mask = new Map(),
  graph,
  hover = null,
  hoverEpoch = 0,
  hoverTimer;
const model = atlas($("webgl"), pick);
$("model").textContent = meta.model;
$("depth").max = meta.layers - 1;
$("depth").value = meta.band.at(-1);
$("band").textContent =
  "Causal band  L" +
  meta.band[0] +
  " – L" +
  meta.band.at(-1) +
  "   /   " +
  meta.layers +
  " decoder layers";
for (const name of Object.keys(meta.stories))
  $("story").add(new Option(name, name));
const isWing = () => $("morph").value === "winged";
const at = () =>
  turns[Number($("turn").value)]?.layers[Number($("depth").value)];
const fmt = (x) => Number(x).toFixed(3);
function controls() {
  $("send").disabled = busy || playing || ws?.readyState !== 1;
  for (const id of ["checkpoint", "morph", "reset", "story"])
    $(id).disabled = busy || playing || ws?.readyState !== 1;
  $("play").disabled = (busy && !playing) || ws?.readyState !== 1;
}
function bubble(who, text) {
  $("log").querySelector(".empty")?.remove();
  const p = document.createElement("div");
  p.className = "bubble";
  const b = document.createElement("b");
  b.textContent = who;
  p.append(b, document.createTextNode(text));
  $("log").append(p);
  $("log").scrollTop = $("log").scrollHeight;
  return p;
}
function resetView() {
  turns = [];
  $("log").replaceChildren();
  $("turn").replaceChildren(new Option("Current turn", "0"));
  mask.clear();
  model.setMask(mask);
  draw();
}
function connect() {
  ws = new WebSocket("ws://" + location.host + "/ws");
  ws.onopen = () => {
    $("connection").textContent = "Connected";
    controls();
  };
  ws.onclose = () => {
    busy = false;
    playing = false;
    $("connection").textContent = "Disconnected";
    pending?.reject(Error("Connection closed"));
    pending = null;
    controls();
  };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "state") {
      turns.push(m);
      $("turn").replaceChildren(
        ...turns.map((_, i) => new Option("Turn " + (i + 1), i)),
      );
      $("turn").value = turns.length - 1;
      draw();
    } else if (m.type === "token") {
      reply.lastChild.appendData(m.text);
      $("log").scrollTop = $("log").scrollHeight;
    } else if (m.type === "ready") {
      ckpt = m.checkpoint;
      busy = false;
      resetView();
      loadGraph();
      controls();
      const previous = pending;
      pending = null;
      previous?.resolve();
    } else if (m.type === "done" || m.type === "error") {
      if (m.type === "error") bubble("ERROR", m.message);
      busy = false;
      $("connection").textContent = "Connected";
      controls();
      const p = pending;
      pending = null;
      m.type === "error" ? p?.reject(Error(m.message)) : p?.resolve();
    }
  };
}
function send(text) {
  if (!text.trim() || busy || ws.readyState !== 1)
    return Promise.reject(Error("Inference unavailable"));
  if (mode !== "observe" && !mask.size) {
    bubble("BRUSH", "Paint the target on the surface first.");
    return Promise.reject(Error("Empty brush"));
  }
  busy = true;
  controls();
  $("connection").textContent = "Inferring";
  bubble("STIMULUS", text);
  reply = bubble("MODEL", "");
  ws.send(
    JSON.stringify({
      action: mode,
      prompt: text,
      checkpoint: ckpt,
      wings: isWing(),
      scope: $("scope").value,
      vertices: [...mask.keys()],
      weights: mask.size ? [...mask.values()] : null,
      alpha: Number($("alpha").value),
      gate: Number($("gate").value),
    }),
  );
  return new Promise((resolve, reject) => {
    pending = { resolve, reject };
  });
}
$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const t = $("prompt").value;
  try {
    await send(t);
    $("prompt").value = "";
  } catch {}
};
function command(action, extras = {}) {
  busy = true;
  controls();
  const ack = new Promise((resolve, reject) => {
    pending = { resolve, reject };
  });
  ws.send(JSON.stringify({ action, ...extras }));
  return ack;
}
$("checkpoint").onchange = () =>
  command("toggle_checkpoint", { checkpoint: $("checkpoint").value });
$("reset").onclick = () => command("reset");
$("morph").onchange = async () => {
  await command("reset");
  await loadMesh();
};
$("play").onclick = async () => {
  if (playing) {
    playing = false;
    return;
  }
  playing = true;
  $("play").textContent = "■";
  controls();
  try {
    const name = $("story").value,
      target = meta.story_lenses[name];
    if (target === "winged" && !isWing()) {
      $("morph").value = "winged";
      await command("reset");
      await loadMesh();
    }
    $("lenses")
      .querySelector(
        '[data-lens="' + (target === "affect" ? "affect" : "body") + '"]',
      )
      .click();
    for (const line of meta.stories[name]) {
      if (!playing) break;
      await send(line);
    }
  } catch {
  } finally {
    playing = false;
    $("play").textContent = "▶";
    controls();
  }
};
async function loadMesh() {
  hover = null;
  hoverEpoch++;
  data = await fetchJSON("/api/mesh?wings=" + isWing());
  model.model(data);
  model.setMask(mask);
  draw();
}
async function loadGraph() {
  graph = await fetchJSON("/api/graph?checkpoint=" + ckpt);
  if (lens === "graph") draw();
}
function pick(id, paint, selected) {
  hover = id;
  const epoch = ++hoverEpoch;
  clearTimeout(hoverTimer);
  model.ring([]);
  if (id === null) {
    drawLabels();
    return;
  }
  if (paint) {
    for (const [v, weight] of selected)
      mask.set(v, Math.max(weight, mask.get(v) || 0));
    model.setMask(mask);
    draw();
  }
  drawLabels();
  if (mode === "steer")
    hoverTimer = setTimeout(async () => {
      const r = await fetchJSON(
        "/api/spillover?vertex=" +
          id +
          "&alpha=" +
          $("alpha").value +
          "&wings=" +
          isWing() +
          "&checkpoint=" +
          ckpt,
      );
      if (epoch === hoverEpoch) {
        model.ring(r.ring || []);
        $("inspect").textContent =
          "Spillover radius " +
          fmt(r.radius) +
          " · ≥ " +
          r.threshold +
          " |Δlogit|";
      }
    }, 45);
}
function drawLabels() {
  if (!data) return;
  let title = "Body surface";
  let note =
    mode === "observe"
      ? "Drag to rotate · Scroll to zoom"
      : "Paint to select · Shift-drag to rotate";
  const state = at();
  if (lens === "graph") {
    title = "Conditional coupling |J|";
    note = "Channels ordered by inferred community";
  } else if (lens === "affect") {
    title = "Valence–arousal trajectory";
    note = "Valence →   /   arousal ↑";
  } else if (hover != null) {
    title = data.parts[hover].replaceAll("_", " ");
    note = "Vertex " + hover + "  ·  s " + fmt(data.s[hover]);
    if (state) note += "  ·  mass " + state.mass[hover].toPrecision(3);
  } else if (state) {
    title = state.region.replaceAll("_", " ");
  }
  $("region").textContent = title;
  $("inspect").textContent = note;
}
function draw() {
  const s = at(),
    l = Number($("depth").value),
    t = Number($("turn").value);
  $("scope").disabled = mode === "observe";
  $("alpha").disabled = mode !== "steer";
  $("gate").disabled = mode === "observe";
  $("depthval").textContent = "L" + l;
  $("own").textContent = s ? Math.round(100 * s.ownership) + "%" : "—";
  $("ownbar").value = s?.ownership || 0;
  $("entropy").textContent = s ? fmt(s.entropy) : "—";
  $("sigma").textContent = s ? fmt(s.radius) : "—";
  $("brushstatus").textContent = mask.size
    ? mask.size + " painted vertices"
    : "No vertices selected";
  const history = turns.slice(0, t + 1).map((i) => i.layers[l]);
  model.show(
    s,
    history.map((p) => p.centroid),
  );
  drawLabels();
  if (lens === "body") return;
  const cv = $("plot"),
    rect = cv.getBoundingClientRect(),
    dpr = Math.min(devicePixelRatio, 2);
  cv.width = rect.width * dpr;
  cv.height = rect.height * dpr;
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  const w = rect.width,
    h = rect.height,
    r = Math.max(1, Math.min(w - 50, h - 82) / 2),
    cx = w / 2,
    cy = h / 2 + 18;
  ctx.fillStyle = "#162019";
  ctx.fillRect(0, 0, w, h);
  if (lens === "affect") {
    const xy = (p) => [cx + p[0] * r, cy - p[1] * r];
    ctx.strokeStyle = "#586b57";
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - r, cy);
    ctx.lineTo(cx + r, cy);
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx, cy + r);
    ctx.stroke();
    ctx.fillStyle = "#b5c7af";
    ctx.font = "11px monospace";
    ctx.fillText("−1", cx - r, cy + 14);
    ctx.fillText("+1", cx + r, cy + 14);
    ctx.beginPath();
    history.forEach((v, i) => {
      const a = xy(v.affect);
      i ? ctx.lineTo(...a) : ctx.moveTo(...a);
    });
    ctx.strokeStyle = "#d1e59c";
    ctx.stroke();
    history.forEach((v, i) => {
      ctx.beginPath();
      ctx.arc(
        ...xy(v.affect),
        i === history.length - 1 ? 6 : 3,
        0,
        Math.PI * 2,
      );
      ctx.fillStyle = "#ffc386";
      ctx.fill();
    });
  } else if (graph) {
    const order = graph.labels
      .map((_, i) => i)
      .sort((a, b) => graph.labels[a] - graph.labels[b]);
    const scale = (2 * r) / order.length,
      peak = Math.max(...graph.j.flat().map(Math.abs), 1e-8);
    order.forEach((i, y) =>
      order.forEach((j, x) => {
        const a = Math.sqrt(Math.abs(graph.j[i][j]) / peak);
        ctx.fillStyle =
          "rgb(" + [24 + 204 * a, 39 + 162 * a, 30 + 82 * a].join(",") + ")";
        ctx.fillRect(
          cx - r + x * scale,
          cy - r + y * scale,
          scale + 0.2,
          scale + 0.2,
        );
      }),
    );
  }
}
function switchButtons(parent, attr, fn) {
  $(parent).onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $(parent).querySelector(".selected")?.classList.remove("selected");
    b.classList.add("selected");
    fn(b.dataset[attr]);
  };
}
switchButtons("modes", "mode", (v) => {
  mode = v;
  model.setMode(v);
  model.ring([]);
  draw();
});
switchButtons("lenses", "lens", (v) => {
  lens = v;
  $("webgl").hidden = v !== "body";
  $("plot").hidden = v === "body";
  $("legend").hidden = v !== "body";
  $("compare").hidden = v !== "graph";
  draw();
});
$("clearbrush").onclick = () => {
  mask.clear();
  draw();
};
$("depth").oninput = $("turn").onchange = draw;
$("sweep").onclick = () => {
  if (sweeping) {
    clearInterval(sweeping);
    sweeping = null;
    $("sweep").textContent = "▶ Sweep";
  } else {
    $("sweep").textContent = "Ⅱ Pause";
    sweeping = setInterval(() => {
      $("depth").value = (Number($("depth").value) + 1) % meta.layers;
      draw();
    }, 250);
  }
};
$("alpha").oninput = () => {
  $("aval").textContent = $("alpha").value;
  if (hover != null) pick(hover, false, []);
};
$("gate").oninput = () => {
  $("gval").textContent = Number($("gate").value).toFixed(2);
};
$("compare").innerHTML =
  "<table><thead><tr><th>Model geometry</th><th>EV@8</th><th>PR</th><th>RSA</th><th>Modularity</th></tr></thead><tbody>" +
  ["raw", "aligned"]
    .map(
      (k) =>
        "<tr><th>" +
        k +
        "</th>" +
        [
          meta.geometry[k].ev,
          meta.geometry[k].pr,
          meta.geometry[k].rsa,
          meta.discovery[k].conditional_modularity,
        ]
          .map((x) => "<td>" + fmt(x) + "</td>")
          .join("") +
        "</tr>",
    )
    .join("") +
  "</tbody></table>";
await loadMesh();
await loadGraph();
connect();
controls();
new ResizeObserver(() => {
  if (lens !== "body") draw();
}).observe($("stage"));
