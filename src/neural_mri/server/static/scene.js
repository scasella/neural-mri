import * as THREE from "./vendor/three.module.min.js";

export function atlas(host, onPick) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  const scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(31, 1, 0.05, 20);
  const root = new THREE.Group();
  scene.add(root, new THREE.HemisphereLight(0xf5ffe7, 0x53665c, 2.0));
  const key = new THREE.DirectionalLight(0xfff2df, 2.4);
  key.position.set(2, 3, 4);
  scene.add(key);
  const grid = new THREE.GridHelper(4.2, 24, 0x415449, 0x34463d);
  grid.position.y = -1.18;
  scene.add(grid);
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(0.025, 20, 12),
    new THREE.MeshBasicMaterial({ color: 0xffc077 }),
  );
  const halo = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1, 1),
    new THREE.MeshBasicMaterial({
      color: 0xcbde97,
      wireframe: true,
      transparent: true,
      opacity: 0.15,
      depthWrite: false,
    }),
  );
  const trail = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    }),
  );
  const ring = new THREE.LineSegments(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0xffc477, depthTest: false }),
  );
  root.add(marker, halo, trail, ring);
  let body,
    data,
    mode = "observe",
    hover = null,
    drag = null,
    dist = 4.6,
    pitch = 0.04,
    mask = new Set();
  const colors = [0x284c43, 0x608963, 0xb7cd78, 0xffa257, 0xffead5].map(
    (x) => new THREE.Color(x),
  );
  const neutral = new THREE.Color(0x739181),
    paint = new THREE.Color(0x6ab8ef);
  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.7,
    metalness: 0.13,
    side: THREE.DoubleSide,
  });
  function geometry(obj, points) {
    obj.geometry.dispose();
    obj.geometry = new THREE.BufferGeometry().setFromPoints(
      points.map((p) => new THREE.Vector3(...p)),
    );
  }
  function view() {
    camera.position.set(0, dist * Math.sin(pitch), dist * Math.cos(pitch));
    camera.lookAt(0, -0.05, 0);
  }
  view();
  function resize() {
    const w = host.clientWidth,
      h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(host);
  function model(m) {
    data = m;
    if (body) {
      root.remove(body);
      body.geometry.dispose();
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(m.xyz.flat(), 3),
    );
    g.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(new Float32Array(m.xyz.length * 3), 3),
    );
    g.setIndex(m.faces.flat());
    g.computeVertexNormals();
    body = new THREE.Mesh(g, material);
    root.add(body);
    mask.clear();
    show(null, []);
    geometry(ring, []);
  }
  function show(state, history) {
    if (!body) return;
    const c = body.geometry.attributes.color,
      hi = state ? Math.max(...state.mass) : 1;
    const color = new THREE.Color();
    for (let i = 0; i < c.count; i++) {
      color.copy(neutral);
      if (state) {
        const t = Math.min(3.999, 4 * Math.sqrt(state.mass[i] / hi)),
          j = Math.floor(t);
        color.copy(colors[j]).lerp(colors[j + 1], t - j);
      }
      if (mask.has(i))
        color.lerp(mode === "anesthesia" ? paint : colors[3], 0.8);
      c.setXYZ(i, color.r, color.g, color.b);
    }
    c.needsUpdate = true;
    if (state?.salience !== undefined) {
      const slate = new THREE.Color(0x66746c);
      for (let i = 0; i < c.count; i++) {
        color.fromBufferAttribute(c, i).lerp(slate, 1 - state.salience);
        c.setXYZ(i, color.r, color.g, color.b);
      }
      c.needsUpdate = true;
    }
    marker.visible = halo.visible = Boolean(state) && (state?.salience ?? 1) > 0.08;
    if (state) {
      marker.position.set(...state.centroid);
      halo.position.copy(marker.position);
      halo.scale.setScalar(state.radius);
    }
    trail.geometry.dispose();
    trail.geometry = new THREE.BufferGeometry();
    if (history.length > 1) {
      const pts = history.map((p) => new THREE.Vector3(...p)),
        pos = [],
        rgb = [],
        indices = [];
      for (let i = 0; i < pts.length; i++) {
        const t = (i + 1) / pts.length;
        const axis = pts[Math.min(pts.length - 1, i + 1)]
          .clone()
          .sub(pts[Math.max(0, i - 1)]);
        const side = new THREE.Vector3()
          .crossVectors(axis, new THREE.Vector3(0, 0, 1))
          .normalize()
          .multiplyScalar(0.003 + 0.012 * t);
        pos.push(
          ...pts[i].clone().sub(side).toArray(),
          ...pts[i].clone().add(side).toArray(),
        );
        const c = new THREE.Color(0x698168).lerp(new THREE.Color(0xffc984), t);
        rgb.push(c.r, c.g, c.b, c.r, c.g, c.b);
        if (i) {
          const j = 2 * i;
          indices.push(j - 2, j - 1, j, j, j - 1, j + 1);
        }
      }
      trail.geometry.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(pos, 3),
      );
      trail.geometry.setAttribute(
        "color",
        new THREE.Float32BufferAttribute(rgb, 3),
      );
      trail.geometry.setIndex(indices);
    }
  }
  const ray = new THREE.Raycaster();
  function pick(e, painting) {
    if (!body) return;
    const rect = host.getBoundingClientRect();
    ray.setFromCamera(
      {
        x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
        y: 1 - ((e.clientY - rect.top) / rect.height) * 2,
      },
      camera,
    );
    const hit = ray.intersectObject(body)[0];
    if (!hit) {
      hover = null;
      onPick(null, false, []);
      return;
    }
    const local = body.worldToLocal(hit.point.clone()),
      face = hit.face;
    const id = [face.a, face.b, face.c].sort(
      (a, b) =>
        local.distanceToSquared(new THREE.Vector3(...data.xyz[a])) -
        local.distanceToSquared(new THREE.Vector3(...data.xyz[b])),
    )[0];
    if (hover === id && !painting) return;
    hover = id;
    const selected = painting
      ? data.xyz.flatMap((p, i) => {
          const fraction =
            local.distanceToSquared(new THREE.Vector3(...p)) / 0.105 ** 2;
          return fraction < 1 ? [[i, 1 - fraction]] : [];
        })
      : [];
    onPick(id, painting, selected);
  }
  host.onpointerdown = (e) => {
    host.setPointerCapture(e.pointerId);
    drag = {
      x: e.clientX,
      y: e.clientY,
      orbit: mode === "observe" || e.shiftKey || e.button === 2,
    };
    if (!drag.orbit) pick(e, true);
  };
  host.onpointermove = (e) => {
    if (drag?.orbit) {
      root.rotation.y += (e.clientX - drag.x) * 0.012;
      pitch = THREE.MathUtils.clamp(
        pitch + (e.clientY - drag.y) * 0.006,
        -0.9,
        0.9,
      );
      view();
    } else pick(e, Boolean(drag));
    if (drag) {
      drag.x = e.clientX;
      drag.y = e.clientY;
    }
  };
  host.onpointerup = host.onpointercancel = () => {
    drag = null;
  };
  host.onpointerleave = () => {
    if (!drag) {
      hover = null;
      onPick(null, false, []);
    }
  };
  host.oncontextmenu = (e) => e.preventDefault();
  host.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      dist = THREE.MathUtils.clamp(dist + e.deltaY * 0.004, 2.1, 7);
      view();
    },
    { passive: false },
  );
  renderer.setAnimationLoop(() => {
    if (host.clientWidth) renderer.render(scene, camera);
  });
  return {
    model,
    show,
    setMode: (m) => {
      mode = m;
    },
    setMask: (s) => {
      mask = s;
    },
    ring: (points) => geometry(ring, points),
  };
}
