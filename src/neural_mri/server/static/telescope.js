import * as THREE from "./vendor/three.module.min.js";

const $ = (id) => document.getElementById(id);
const POLE_COLORS = [0x38bdf8, 0xfbbf24, 0xfb7185, 0xa78bfa];
const POLE_HEX = ["#38bdf8", "#fbbf24", "#fb7185", "#a78bfa"];

let meta = null;
let catalog = [];
let activeBlock = null;
let projMode = "3d";
let steerMode = "geodesic";
let useTheta = false;
let ws = null;
let busy = false;
let liveCometPts = [];
let liveDoffs = [];

// ---------------------------------------------------------------------------
// Three.js 3D / 2D Interactive Block Subspace Projector
// ---------------------------------------------------------------------------
const stageHost = $("stage3d");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
stageHost.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 50);
const root = new THREE.Group();
scene.add(root);

const axesHelper = new THREE.AxesHelper(0.35);
root.add(axesHelper);

const cloudGroup = new THREE.Group();
const arcGroup = new THREE.Group();
const cometGroup = new THREE.Group();
root.add(cloudGroup, arcGroup, cometGroup);

let camYaw = 0.55;
let camPitch = 0.35;
let camDist = 2.6;
let cloudScale = 1.0;
let pointCloudMesh = null;
let targetMarker = null;
let isDragging = false;
let dragMoved = false;
let lastMouse = { x: 0, y: 0 };

function updateCamera() {
  const w = Math.max(stageHost.clientWidth, 100);
  const h = Math.max(stageHost.clientHeight, 100);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  if (projMode === "2d") {
    camera.position.set(0, 0, camDist);
    camera.lookAt(0, 0, 0);
  } else {
    const cp = Math.cos(camPitch);
    camera.position.set(
      camDist * cp * Math.sin(camYaw),
      camDist * Math.sin(camPitch),
      camDist * cp * Math.cos(camYaw),
    );
    camera.lookAt(0, 0, 0);
  }
  renderer.render(scene, camera);
}

window.addEventListener("resize", updateCamera);

renderer.domElement.addEventListener("pointerdown", (e) => {
  isDragging = true;
  dragMoved = false;
  lastMouse = { x: e.clientX, y: e.clientY };
});
window.addEventListener("pointermove", (e) => {
  if (!isDragging) return;
  const dx = e.clientX - lastMouse.x;
  const dy = e.clientY - lastMouse.y;
  if (Math.abs(dx) + Math.abs(dy) > 3) dragMoved = true;
  lastMouse = { x: e.clientX, y: e.clientY };
  if (projMode === "3d") {
    camYaw -= dx * 0.008;
    camPitch = Math.max(-1.4, Math.min(1.4, camPitch + dy * 0.008));
    updateCamera();
  }
});
window.addEventListener("pointerup", () => {
  isDragging = false;
});
renderer.domElement.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    camDist = Math.max(1.0, Math.min(6.5, camDist * (1 + e.deltaY * 0.0012)));
    updateCamera();
  },
  { passive: false },
);

const raycaster = new THREE.Raycaster();
renderer.domElement.addEventListener("click", (e) => {
  if (dragMoved || !pointCloudMesh || !activeBlock) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1,
  );
  raycaster.params.Points.threshold = 0.065;
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObject(pointCloudMesh, false);
  if (hits.length > 0) {
    const pt = activeBlock.points[hits[0].index];
    if (pt) showPointInspector(pt);
  }
});

function showPointInspector(pt) {
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const htmlSnip = esc(pt.snippet).replace(
    /\[\[(.*?)\]\]/g,
    "<mark>[[$1]]</mark>",
  );
  const roleStr = pt.role === 1 ? "Assistant (Speaker)" : "User (Listener)";
  const poleLbl = activeBlock.pole_labels[pt.pole] || `Pole ${pt.pole}`;
  $("pointInspector").innerHTML = `
    <div>
      <strong style="color:${POLE_HEX[pt.pole]}">Pole ${pt.pole}: ${esc(poleLbl)}</strong>
      <span class="muted"> · ${roleStr} · ‖z‖=${pt.radius.toFixed(3)} · Prompt #${pt.prompt_id}</span>
    </div>
    <div style="margin-top:3px">${htmlSnip}</div>
  `;
}

function clearGroup(grp) {
  while (grp.children.length > 0) {
    const obj = grp.children.pop();
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  }
}

function toVec3(xyz) {
  return new THREE.Vector3(
    xyz[0] * cloudScale,
    xyz[1] * cloudScale,
    projMode === "2d" ? 0 : (xyz[2] || 0) * cloudScale,
  );
}

function renderCloudAndArcs() {
  if (!activeBlock) return;
  clearGroup(cloudGroup);
  clearGroup(arcGroup);

  const pts = activeBlock.points || [];
  let maxR = 0.001;
  for (const p of pts) {
    const r = Math.hypot(p.x, p.y, p.z);
    if (r > maxR) maxR = r;
  }
  cloudScale = 1.0 / maxR;

  // Real corpus point cloud
  const pos = new Float32Array(pts.length * 3);
  const col = new Float32Array(pts.length * 3);
  const tmpColor = new THREE.Color();
  for (let i = 0; i < pts.length; i++) {
    const v = toVec3([pts[i].x, pts[i].y, pts[i].z]);
    pos[i * 3] = v.x;
    pos[i * 3 + 1] = v.y;
    pos[i * 3 + 2] = v.z;
    tmpColor.setHex(POLE_COLORS[pts[i].pole % 4]);
    col[i * 3] = tmpColor.r;
    col[i * 3 + 1] = tmpColor.g;
    col[i * 3 + 2] = tmpColor.b;
  }
  const pGeom = new THREE.BufferGeometry();
  pGeom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  pGeom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const pMat = new THREE.PointsMaterial({
    size: 0.055,
    vertexColors: true,
    transparent: true,
    opacity: 0.86,
  });
  pointCloudMesh = new THREE.Points(pGeom, pMat);
  cloudGroup.add(pointCloudMesh);

  // 4 geometric pole anchor spheres
  (activeBlock.pole_xyz || []).forEach((px, q) => {
    const sph = new THREE.Mesh(
      new THREE.SphereGeometry(0.052, 16, 12),
      new THREE.MeshBasicMaterial({ color: POLE_COLORS[q % 4] }),
    );
    sph.position.copy(toVec3(px));
    cloudGroup.add(sph);
  });

  // Green SO(4) Geodesic Arc + Dashed Red Linear Chord
  const arcs = activeBlock.arcs;
  if (arcs) {
    const geoVecs = arcs.geodesic_xyz.map(toVec3);
    const geoGeom = new THREE.BufferGeometry().setFromPoints(geoVecs);
    const geoLine = new THREE.Line(
      geoGeom,
      new THREE.LineBasicMaterial({ color: 0x34d399, linewidth: 2 }),
    );
    arcGroup.add(geoLine);

    const chordVecs = arcs.chord_xyz.map(toVec3);
    const chordGeom = new THREE.BufferGeometry().setFromPoints(chordVecs);
    const chordMat = new THREE.LineDashedMaterial({
      color: 0xf87171,
      dashSize: 0.05,
      gapSize: 0.035,
    });
    const chordLine = new THREE.Line(chordGeom, chordMat);
    chordLine.computeLineDistances();
    arcGroup.add(chordLine);

    // Current target reticle along active mode arc
    const tVal = parseFloat($("tSlider").value);
    const idx = Math.min(
      arcs.t_values.length - 1,
      Math.max(0, Math.round((tVal / 1.25) * (arcs.t_values.length - 1))),
    );
    const targetPos = steerMode === "chord" ? chordVecs[idx] : geoVecs[idx];
    targetMarker = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.068, 0),
      new THREE.MeshBasicMaterial({
        color: steerMode === "chord" ? 0xf87171 : 0x34d399,
        wireframe: true,
      }),
    );
    targetMarker.position.copy(targetPos);
    arcGroup.add(targetMarker);

    const redPct = (arcs.midpoint_d_off_reduction * 100).toFixed(1);
    $("midReductionBadge").textContent =
      `t=0.5 d_off: Geo ${arcs.midpoint_d_off_geodesic.toFixed(3)} vs Chord ${arcs.midpoint_d_off_chord.toFixed(3)} (${redPct > 0 ? "-" : "+"}${Math.abs(redPct)}%)`;
    $("mAngle").textContent = `${arcs.angle_deg.toFixed(1)}°`;
  }

  renderCometTrail();
  updateCamera();
}

function renderCometTrail() {
  clearGroup(cometGroup);
  if (liveCometPts.length === 0) return;
  const vecs = liveCometPts.map(toVec3);
  if (vecs.length >= 2) {
    const lineGeom = new THREE.BufferGeometry().setFromPoints(vecs);
    const line = new THREE.Line(
      lineGeom,
      new THREE.LineBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.92 }),
    );
    cometGroup.add(line);
  }
  vecs.forEach((v, idx) => {
    const isHead = idx === vecs.length - 1;
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(isHead ? 0.05 : 0.025, 12, 8),
      new THREE.MeshBasicMaterial({
        color: isHead ? 0xffffff : 0xfacc15,
        transparent: true,
        opacity: 0.4 + 0.6 * ((idx + 1) / vecs.length),
      }),
    );
    dot.position.copy(v);
    cometGroup.add(dot);
  });
  updateCamera();
}

// ---------------------------------------------------------------------------
// Interactive Circular SO(4) Steering Wheel Canvas
// ---------------------------------------------------------------------------
const wheelCanvas = $("steerWheel");
const wctx = wheelCanvas.getContext("2d");

function drawWheel() {
  const W = wheelCanvas.width;
  const H = wheelCanvas.height;
  const cx = W / 2;
  const cy = H / 2;
  const R = 76;
  wctx.clearRect(0, 0, W, H);

  // Outer shell ring
  wctx.beginPath();
  wctx.arc(cx, cy, R, 0, Math.PI * 2);
  wctx.strokeStyle = "#1e2d3d";
  wctx.lineWidth = 10;
  wctx.stroke();

  // Inner dead-zone dashed circle
  wctx.beginPath();
  wctx.arc(cx, cy, R * 0.36, 0, Math.PI * 2);
  wctx.setLineDash([4, 4]);
  wctx.strokeStyle = "rgba(248,113,113,0.45)";
  wctx.lineWidth = 1.5;
  wctx.stroke();
  wctx.setLineDash([]);

  const angleSpan = activeBlock?.arcs?.angle_deg || 140;
  const tVal = parseFloat($("tSlider").value);
  const startRad = -Math.PI / 2;
  const endRad = startRad + (angleSpan * Math.PI) / 180;
  const curRad = useTheta
    ? startRad + (parseFloat($("thetaSlider").value) * Math.PI) / 180
    : startRad + ((tVal * angleSpan) * Math.PI) / 180;

  // Green geodesic arc
  wctx.beginPath();
  wctx.arc(cx, cy, R, startRad, endRad, false);
  wctx.strokeStyle = "#34d399";
  wctx.lineWidth = 4;
  wctx.stroke();

  // Dashed red chord cutting interior
  const ax = cx + R * Math.cos(startRad);
  const ay = cy + R * Math.sin(startRad);
  const bx = cx + R * Math.cos(endRad);
  const by = cy + R * Math.sin(endRad);
  wctx.beginPath();
  wctx.setLineDash([5, 4]);
  wctx.moveTo(ax, ay);
  wctx.lineTo(bx, by);
  wctx.strokeStyle = "#f87171";
  wctx.lineWidth = 2;
  wctx.stroke();
  wctx.setLineDash([]);

  // Pole A & Pole B endpoints
  wctx.fillStyle = POLE_HEX[parseInt($("poleA").value || "0", 10) % 4];
  wctx.beginPath();
  wctx.arc(ax, ay, 6, 0, Math.PI * 2);
  wctx.fill();

  wctx.fillStyle = POLE_HEX[parseInt($("poleB").value || "2", 10) % 4];
  wctx.beginPath();
  wctx.arc(bx, by, 6, 0, Math.PI * 2);
  wctx.fill();

  // Active handle (on rim for geodesic, on chord for chord)
  let hx, hy;
  if (steerMode === "chord") {
    hx = (1 - tVal) * ax + tVal * bx;
    hy = (1 - tVal) * ay + tVal * by;
  } else {
    hx = cx + R * Math.cos(curRad);
    hy = cy + R * Math.sin(curRad);
  }
  wctx.fillStyle = steerMode === "chord" ? "#f87171" : "#34d399";
  wctx.beginPath();
  wctx.arc(hx, hy, 8, 0, Math.PI * 2);
  wctx.fill();
  wctx.strokeStyle = "#080d12";
  wctx.lineWidth = 2;
  wctx.stroke();

  // Center label
  wctx.fillStyle = "#8aa0b5";
  wctx.font = "600 11px Inter, sans-serif";
  wctx.textAlign = "center";
  wctx.fillText(steerMode === "chord" ? "CHORD" : steerMode === "observe" ? "OBSERVE" : "SO(4)", cx, cy - 3);
  wctx.fillStyle = "#e6eef5";
  wctx.font = "700 12px Inter, sans-serif";
  wctx.fillText(useTheta ? `${$("thetaSlider").value}°` : `t=${tVal.toFixed(2)}`, cx, cy + 13);
}

wheelCanvas.addEventListener("pointerdown", (e) => {
  const setFromEvent = (ev) => {
    const rect = wheelCanvas.getBoundingClientRect();
    const dx = ((ev.clientX - rect.left) / rect.width) * wheelCanvas.width - wheelCanvas.width / 2;
    const dy = ((ev.clientY - rect.top) / rect.height) * wheelCanvas.height - wheelCanvas.height / 2;
    let deg = ((Math.atan2(dy, dx) + Math.PI / 2) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    const angleSpan = activeBlock?.arcs?.angle_deg || 140;
    const tEst = Math.min(1.25, Math.max(0, deg / Math.max(angleSpan, 30)));
    useTheta = false;
    $("tSlider").value = tEst.toFixed(2);
    $("tVal").textContent = tEst.toFixed(2);
    $("thetaSlider").value = String(Math.round(deg));
    $("thetaVal").textContent = `${Math.round(deg)}°`;
    drawWheel();
    renderCloudAndArcs();
  };
  setFromEvent(e);
  const move = (ev) => setFromEvent(ev);
  const up = () => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
});

// ---------------------------------------------------------------------------
// Catalog, Benchmarks & Block Selection
// ---------------------------------------------------------------------------
function shapeBadgeClass(shape) {
  if (shape.includes("Wheel")) return "wheel";
  if (shape.includes("Dial")) return "dial";
  if (shape.includes("Tree")) return "tree";
  return "surface";
}

function renderBenchmarks() {
  const b = meta?.benchmarks;
  if (!b) return;
  const r = b.reconstruction;
  if (r) {
    const rows = [
      ["GrassmannianBSF (4D)", `${meta.n_blocks}×${meta.block_size}`, r.bsf_val.l0_scalars.toFixed(1), r.bsf_val.fve.toFixed(4), `${(r.bsf_val.live_fraction * 100).toFixed(1)}%`],
      ["ScalarTopKSAE (1D)", `${meta.n_blocks * meta.block_size}×1`, r.sae_val.l0_scalars.toFixed(1), r.sae_val.fve.toFixed(4), `${(r.sae_val.live_fraction * 100).toFixed(1)}%`],
    ];
    $("reconTable").querySelector("tbody").innerHTML = rows
      .map((cols) => `<tr>${cols.map((c) => `<td>${c}</td>`).join("")}</tr>`)
      .join("");
  }
  const sa = b.stream_a_manifolds || [];
  $("streamATable").querySelector("tbody").innerHTML = sa
    .filter((m) => !m.skipped)
    .map(
      (m) => `<tr>
        <td>${m.manifold.replaceAll("_", " ")}</td>
        <td><b>${(m.bsf_compactness_1block * 100).toFixed(1)}%</b></td>
        <td>${(m.sae_compactness_4atoms * 100).toFixed(1)}%</td>
        <td><b>${m.bsf_n80_blocks}</b> blk</td>
        <td>${m.sae_n80_atoms} atm</td>
        <td><b>${m.bsf_rsa_subspace.toFixed(2)}</b></td>
      </tr>`,
    )
    .join("");

  const sl = b.speaker_listener?.stance_blocks_test || b.speaker_listener?.all_blocks_test;
  const st = meta.steer_summary;
  const items = [];
  if (sl?.active_norm) {
    items.push(
      `<div><strong>Speaker vs Listener Active Norm:</strong> Asst ${sl.active_norm.mean_asst.toFixed(4)} vs User ${sl.active_norm.mean_user.toFixed(4)} (Wilcoxon p=${sl.active_norm.wilcoxon_p_greater.toExponential(2)})</div>`,
    );
  }
  if (st?.suite1_weirdchat) {
    const wc = st.suite1_weirdchat;
    items.push(
      `<div><strong>WeirdChat Midpoint d_off:</strong> Geo ${wc.midpoint_d_off_geodesic.toFixed(3)} vs Chord ${wc.midpoint_d_off_chord.toFixed(3)} (<strong>-${(wc.midpoint_d_off_reduction * 100).toFixed(1)}%</strong>)</div>`,
    );
  }
  if (st?.suite2_wheel) {
    const wh = st.suite2_wheel;
    items.push(
      `<div><strong>Wheel Midpoint d_off:</strong> Geo ${wh.midpoint_d_off_geodesic.toFixed(3)} vs Chord ${wh.midpoint_d_off_chord.toFixed(3)} (<strong>-${(wh.midpoint_d_off_reduction * 100).toFixed(1)}%</strong>)</div>`,
    );
  }
  $("asymmetryStats").innerHTML = items.join("") || "<span class='muted'>Run full pipeline to populate telemetry.</span>";
}

function renderCatalog() {
  const host = $("catalogList");
  host.innerHTML = "";
  for (const c of catalog) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "block-card" + (activeBlock && activeBlock.block_id === c.block_id ? " active" : "");
    btn.dataset.blockId = String(c.block_id);

    const asym = c.speaker_listener?.asymmetry_active_norm ?? 0;
    const asstPct = Math.round(Math.max(10, Math.min(90, 50 + asym * 50)));
    const userPct = 100 - asstPct;

    btn.innerHTML = `
      <div class="card-top">
        <span class="card-title">#${c.block_id} · ${c.title}</span>
        <span class="badge ${c.verified ? "verified" : "unverified"}">
          ${c.verified ? "VERIFIED" : "VAL"} ${(c.heldout_accuracy * 100).toFixed(0)}%
        </span>
      </div>
      <div class="card-top">
        <span class="badge ${shapeBadgeClass(c.shape)}">${c.shape}</span>
        <span class="muted">SR ${c.stable_rank.toFixed(2)} · H ${c.lexical_entropy.toFixed(1)}b</span>
      </div>
      <div class="sl-bar" title="Listener (blue) vs Speaker (green) norm balance">
        <div class="sl-user" style="width:${userPct}%"></div>
        <div class="sl-asst" style="width:${asstPct}%"></div>
      </div>
    `;
    btn.addEventListener("click", () => selectBlock(c.block_id));
    host.appendChild(btn);
  }
}

async function selectBlock(blockId, poleA = null, poleB = null) {
  const qs =
    poleA !== null && poleB !== null ? `?pole_a=${poleA}&pole_b=${poleB}` : "";
  const resp = await fetch(`/api/telescope/block/${blockId}${qs}`);
  if (!resp.ok) return;
  activeBlock = await resp.json();
  liveCometPts = [];
  liveDoffs = [];

  document.querySelectorAll(".block-card").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.blockId) === blockId);
  });

  $("blockMetaLine").textContent =
    `Rank #${activeBlock.rank} · Block #${activeBlock.block_id} · ${activeBlock.shape} · ${activeBlock.n_prompts} train prompts`;
  $("blockTitle").textContent = activeBlock.title;
  $("blockSummary").textContent = activeBlock.summary;

  $("mSR").textContent = activeBlock.stable_rank.toFixed(2);
  $("mLex").textContent = `${activeBlock.lexical_entropy.toFixed(2)} b`;
  $("mAcc").textContent = `${(activeBlock.heldout_accuracy * 100).toFixed(0)}%`;
  const asym = activeBlock.speaker_listener?.asymmetry_active_norm ?? 0;
  $("mAsym").textContent = `${asym >= 0 ? "+" : ""}${(asym * 100).toFixed(1)}%`;
  $("mLiveDoff").textContent = "—";

  // Pole legend & dropdowns
  const labels = activeBlock.pole_labels || ["Pole 0", "Pole 1", "Pole 2", "Pole 3"];
  $("poleLegend").innerHTML = labels
    .map(
      (lbl, i) => `
      <div class="pole-chip">
        <span class="pole-dot" style="background:${POLE_HEX[i]}"></span>
        <span><strong>P${i}:</strong> ${lbl}</span>
      </div>`,
    )
    .join("");

  const fillPole = (sel, val) => {
    sel.innerHTML = labels
      .map((lbl, i) => `<option value="${i}">Pole ${i}: ${lbl.slice(0, 34)}</option>`)
      .join("");
    sel.value = String(val);
  };
  fillPole($("poleA"), activeBlock.arcs.pole_a);
  fillPole($("poleB"), activeBlock.arcs.pole_b);

  if (activeBlock.points && activeBlock.points.length > 0) {
    showPointInspector(activeBlock.points[0]);
  }
  drawWheel();
  renderCloudAndArcs();
}

// ---------------------------------------------------------------------------
// Live WebSocket Streaming
// ---------------------------------------------------------------------------
function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/telescope`);
  ws.addEventListener("open", () => {
    $("wsStatus").textContent = "Connected";
    $("wsStatus").className = "status-dot";
  });
  ws.addEventListener("close", () => {
    $("wsStatus").textContent = "Disconnected";
    $("wsStatus").className = "status-dot err";
    setTimeout(connectWS, 1500);
  });
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "start") {
      liveCometPts = [];
      liveDoffs = [];
      $("tokenStream").innerHTML = "";
      $("streamStats").textContent = `Streaming (${msg.mode})…`;
      $("wsStatus").textContent = "Streaming";
      $("wsStatus").className = "status-dot busy";
    } else if (msg.type === "token") {
      liveCometPts.push(msg.xyz_post);
      liveDoffs.push(msg.d_off);
      const meanDoff = liveDoffs.reduce((a, b) => a + b, 0) / liveDoffs.length;
      $("mLiveDoff").textContent = meanDoff.toFixed(3);

      const chip = document.createElement("span");
      chip.className = "tok-chip";
      chip.textContent = msg.text;
      chip.style.borderBottom = `2px solid ${POLE_HEX[msg.pole_id % 4]}`;
      chip.addEventListener("mouseenter", () => {
        $("tokenDetail").textContent =
          `Step ${msg.step}: "${msg.text}" | Pole ${msg.pole_id} | ‖z‖ pre=${msg.norm_pre.toFixed(3)} → post=${msg.norm_post.toFixed(3)} | d_off=${msg.d_off.toFixed(4)}`;
      });
      $("tokenStream").appendChild(chip);
      $("tokenStream").scrollTop = $("tokenStream").scrollHeight;
      renderCometTrail();
    } else if (msg.type === "done") {
      busy = false;
      $("runSteer").disabled = false;
      $("wsStatus").textContent = "Connected";
      $("wsStatus").className = "status-dot";
      $("streamStats").textContent = `${msg.count} tokens · ${msg.seconds.toFixed(2)}s`;
    } else if (msg.type === "error") {
      busy = false;
      $("runSteer").disabled = false;
      $("wsStatus").textContent = "Error";
      $("wsStatus").className = "status-dot err";
      $("streamStats").textContent = msg.message;
    }
  });
}

function sendSteerRequest() {
  if (busy || !ws || ws.readyState !== WebSocket.OPEN || !activeBlock) return;
  const prompt = $("promptInput").value.trim();
  if (!prompt) return;
  busy = true;
  $("runSteer").disabled = true;
  ws.send(
    JSON.stringify({
      prompt,
      block_id: activeBlock.block_id,
      mode: steerMode,
      t: parseFloat($("tSlider").value),
      theta_deg: useTheta ? parseFloat($("thetaSlider").value) : null,
      eta: parseFloat($("etaSlider").value),
      pole_a: parseInt($("poleA").value, 10),
      pole_b: parseInt($("poleB").value, 10),
      tokens: parseInt($("tokSlider").value, 10),
    }),
  );
}

// ---------------------------------------------------------------------------
// UI Wiring & Bootstrap
// ---------------------------------------------------------------------------
$("toggleBench").addEventListener("click", () => {
  $("benchDrawer").hidden = !$("benchDrawer").hidden;
  setTimeout(updateCamera, 30);
});
$("resetCam").addEventListener("click", () => {
  camYaw = 0.55;
  camPitch = 0.35;
  camDist = 2.6;
  updateCamera();
});
document.querySelectorAll("[data-proj]").forEach((btn) => {
  btn.addEventListener("click", () => {
    projMode = btn.dataset.proj;
    document.querySelectorAll("[data-proj]").forEach((b) => b.classList.toggle("active", b === btn));
    renderCloudAndArcs();
  });
});
document.querySelectorAll("[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    steerMode = btn.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b === btn));
    drawWheel();
    renderCloudAndArcs();
  });
});
$("tSlider").addEventListener("input", () => {
  useTheta = false;
  const t = parseFloat($("tSlider").value);
  $("tVal").textContent = t.toFixed(2);
  const span = activeBlock?.arcs?.angle_deg || 140;
  const deg = Math.round(t * span) % 360;
  $("thetaSlider").value = String(deg);
  $("thetaVal").textContent = `${deg}°`;
  drawWheel();
  renderCloudAndArcs();
});
$("thetaSlider").addEventListener("input", () => {
  useTheta = true;
  const deg = parseFloat($("thetaSlider").value);
  $("thetaVal").textContent = `${Math.round(deg)}°`;
  const span = activeBlock?.arcs?.angle_deg || 140;
  const tEst = Math.min(1.25, Math.max(0, deg / Math.max(span, 30)));
  $("tSlider").value = tEst.toFixed(2);
  $("tVal").textContent = tEst.toFixed(2);
  drawWheel();
  renderCloudAndArcs();
});
$("etaSlider").addEventListener("input", () => {
  $("etaVal").textContent = parseFloat($("etaSlider").value).toFixed(2);
});
$("tokSlider").addEventListener("input", () => {
  $("tokVal").textContent = $("tokSlider").value;
});
$("poleA").addEventListener("change", () => {
  if (activeBlock) selectBlock(activeBlock.block_id, parseInt($("poleA").value, 10), parseInt($("poleB").value, 10));
});
$("poleB").addEventListener("change", () => {
  if (activeBlock) selectBlock(activeBlock.block_id, parseInt($("poleA").value, 10), parseInt($("poleB").value, 10));
});
$("runSteer").addEventListener("click", sendSteerRequest);

async function init() {
  const [mResp, cResp] = await Promise.all([
    fetch("/api/telescope/meta"),
    fetch("/api/telescope/catalog"),
  ]);
  meta = await mResp.json();
  catalog = (await cResp.json()).blocks || [];

  $("modelBadge").textContent = meta.model.split("/").pop();
  $("layerBadge").textContent = `Layer ${meta.target_layer} / ${meta.n_layers}`;
  $("verifiedBadge").textContent =
    `${meta.n_verified}/${meta.n_evaluated} Verified (${(meta.aggregate_blind_accuracy * 100).toFixed(0)}%)`;
  $("eligibleCount").textContent = `${meta.n_eligible_multidim} eligible`;
  $("etaSlider").value = String(meta.locked_eta || 1.0);
  $("etaVal").textContent = Number(meta.locked_eta || 1.0).toFixed(2);

  renderBenchmarks();
  renderCatalog();

  // Populate one-click presets
  const pHost = $("presetPills");
  pHost.innerHTML = "";
  for (const pr of meta.presets || []) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-pill";
    b.textContent = pr.label;
    b.addEventListener("click", async () => {
      $("promptInput").value = pr.prompt;
      $("etaSlider").value = String(pr.eta || 1.0);
      $("etaVal").textContent = Number(pr.eta || 1.0).toFixed(2);
      await selectBlock(pr.block_id, pr.pole_a, pr.pole_b);
    });
    pHost.appendChild(b);
  }
  if (meta.presets && meta.presets.length > 0) {
    $("promptInput").value = meta.presets[0].prompt;
  }

  connectWS();
  if (catalog.length > 0) {
    await selectBlock(catalog[0].block_id);
  }
}

init();
