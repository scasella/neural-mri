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
