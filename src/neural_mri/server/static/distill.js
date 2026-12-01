(() => {
  const $ = (id) => document.getElementById(id);
  let state = { summary: null, activeStep: 1, activePresetIdx: 0 };

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

  const fmtPct = (v) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
  const fmtNum = (v, d = 4) => (v == null ? "—" : Number(v).toFixed(d));

  function renderHeaderAndKpis(data) {
    const ev = data.external_eval || {};
    const opt = ev.optima_external || {};
    const park = ev.parkinsons_confounder || {};
    const thr = ev.throughput || {};
    const s0 = data.stage0 || {};
    const rule = data.distilled_rule || {};
    const bsf = data.bsf_training || {};

    $("modelBadge").textContent = `Teacher: ${data.model || "Qwen3-4B"} · L${data.target_layer ?? 20}`;
    $("speedBadge").textContent = `Zero-AI AST · ${thr.standalone_ast_us_per_function ?? "—"} µs/fn`;
    $("gateBadge").textContent = ev.all_external_gates_passed ? "All External Gates PASS" : "Telemetry Loaded";
    $("bsfHealthPill").textContent = `Code BSF: Val FVE ${fmtNum(bsf.val_fve, 3)} · Live ${fmtPct(bsf.val_live_fraction)}`;
    $("ruleSizePill").textContent = `${rule.n_features ?? "—"} AST Weights · 0 PyTorch · 0 GPU`;
    $("optimaN").textContent = opt.n ?? "—";

    $("kpiOptAst").textContent = fmtNum(opt.distilled_ast_auroc, 4);
    const gain = opt.distilled_vs_literature_gain ?? 0;
    const pval = opt.distilled_vs_literature_bootstrap?.p_value_one_sided;
    $("kpiOptGain").textContent = `${gain >= 0 ? "+" : ""}${fmtNum(gain, 4)} vs Lit (p=${pval ?? "—"})`;

    $("kpiRetention").textContent = fmtPct(opt.excess_auroc_retention);
    $("kpiTeacherRef").textContent = `Qwen3-4B=${fmtNum(opt.qwen3_4b_teacher_auroc, 4)} | Lit=${fmtNum(opt.literature_auroc, 4)}`;

    $("kpiParkAuc").textContent = fmtNum(park.distilled_ast_auroc, 4);
    $("kpiParkFp").textContent = `${fmtNum(park.fp_elevation_reduction_vs_literature, 2)}x lower FP shift vs Lit (${fmtNum(park.literature_auroc, 3)})`;

    $("kpiSpeed").textContent = `${Math.round(thr.standalone_ast_functions_per_sec || 0).toLocaleString()} fn/s`;
    $("kpiSpeedup").textContent = `${Math.round(thr.speedup_factor || 0).toLocaleString()}x faster than Qwen3-4B`;

    $("kpiStage0").textContent = s0.all_gates_passed ? "PASS" : "CHECK";
    $("kpiStage0Meta").textContent = `Teacher ${fmtNum(s0.teacher_val_auroc, 3)} · Ret ${fmtPct(s0.whitebox?.excess_auroc_retention)} · ${s0.elapsed_seconds ?? "—"}s`;
  }

  function renderPeelChart(steps, activeStep) {
    const svg = $("peelSvg");
    if (!steps || !steps.length) return;
    const W = 460, H = 195, padL = 44, padR = 16, padT = 18, padB = 34;
    const vals = steps.map((s) => Number(s.val_auroc ?? 0.5));
    const yMin = Math.max(0.45, Math.min(...vals) - 0.04);
    const yMax = Math.min(1.0, Math.max(...vals) + 0.03);
    const xAt = (i) => padL + (i / Math.max(steps.length - 1, 1)) * (W - padL - padR);
    const yAt = (v) => padT + ((yMax - v) / Math.max(yMax - yMin, 1e-4)) * (H - padT - padB);

    let out = "";
    for (let g = 0; g <= 3; g++) {
      const yv = yMin + (g / 3) * (yMax - yMin);
      const yp = yAt(yv);
      out += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="rgba(148,163,184,0.16)" />`;
      out += `<text x="${padL - 6}" y="${yp + 4}" fill="#94a3b8" font-size="10" text-anchor="end">${yv.toFixed(2)}</text>`;
    }

    const pts = steps.map((s, i) => `${xAt(i).toFixed(1)},${yAt(Number(s.val_auroc)).toFixed(1)}`).join(" ");
    out += `<polyline fill="none" stroke="#60a5fa" stroke-width="2.5" points="${pts}" />`;

    steps.forEach((s, i) => {
      const cx = xAt(i), cy = yAt(Number(s.val_auroc));
      const isSel = Number(s.step) === Number(activeStep);
      const r = isSel ? 6 : 4;
      const fill = isSel ? "#34d399" : "#60a5fa";
      out += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="#080d16" stroke-width="1.5" />`;
      out += `<text x="${cx}" y="${H - 16}" fill="${isSel ? "#34d399" : "#94a3b8"}" font-size="10" text-anchor="middle">P${s.step}</text>`;
      if (s.peeled_block_id != null) {
        out += `<text x="${cx}" y="${H - 4}" fill="#64748b" font-size="9" text-anchor="middle">#${s.peeled_block_id}</text>`;
      }
    });
    svg.innerHTML = out;
  }

  function renderStretchChart(block) {
    const svg = $("stretchSvg");
    const sc = block?.stretch_curve || {};
    const xs = sc.x_grid || [];
    const ks = sc.kappa || [];
    $("stretchTitle").textContent = `Manifold Stretch κ(x) · Block #${block?.block_id ?? "—"} · Axis: ${block?.best_stretch_axis ?? "—"} (x*=${fmtNum(block?.stretch_x_star, 3)}, ${fmtNum(block?.stretch_peak_ratio, 2)}x)`;
    if (!xs.length || !ks.length) {
      svg.innerHTML = `<text x="230" y="100" fill="#94a3b8" text-anchor="middle" font-size="12">No stretch curve available</text>`;
      return;
    }
    const W = 460, H = 195, padL = 52, padR = 16, padT = 20, padB = 30;
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const kMin = 0, kMax = Math.max(...ks) * 1.12 || 1.0;
    const xAt = (v) => padL + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * (W - padL - padR);
    const yAt = (v) => padT + ((kMax - v) / Math.max(kMax - kMin, 1e-6)) * (H - padT - padB);
    const fmtK = (v) => (kMax < 0.05 ? v.toFixed(4) : kMax < 0.5 ? v.toFixed(3) : v.toFixed(2));

    let out = "";
    for (let g = 0; g <= 3; g++) {
      const kv = (g / 3) * kMax;
      const yp = yAt(kv);
      out += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="rgba(148,163,184,0.16)" />`;
      out += `<text x="${padL - 6}" y="${yp + 4}" fill="#94a3b8" font-size="9.5" text-anchor="end">${fmtK(kv)}</text>`;
    }

    const areaPts =
      `${xAt(xs[0]).toFixed(1)},${yAt(0).toFixed(1)} ` +
      xs.map((x, i) => `${xAt(x).toFixed(1)},${yAt(ks[i]).toFixed(1)}`).join(" ") +
      ` ${xAt(xs[xs.length - 1]).toFixed(1)},${yAt(0).toFixed(1)}`;
    out += `<polygon points="${areaPts}" fill="rgba(52, 211, 153, 0.14)" />`;
    const linePts = xs.map((x, i) => `${xAt(x).toFixed(1)},${yAt(ks[i]).toFixed(1)}`).join(" ");
    out += `<polyline fill="none" stroke="#34d399" stroke-width="2.4" points="${linePts}" />`;

    if (sc.x_star != null) {
      const xk = xAt(Number(sc.x_star));
      out += `<line x1="${xk}" y1="${padT}" x2="${xk}" y2="${H - padB}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="4 3" />`;
      out += `<text x="${Math.min(W - 80, Math.max(padL + 4, xk + 5))}" y="${padT + 12}" fill="#fbbf24" font-size="10.5" font-weight="700">kink x*=${Number(sc.x_star).toFixed(2)}</text>`;
    }
    out += `<text x="${padL}" y="${H - 8}" fill="#94a3b8" font-size="10">${xMin.toFixed(2)}</text>`;
    out += `<text x="${W - padR}" y="${H - 8}" fill="#94a3b8" font-size="10" text-anchor="end">${xMax.toFixed(2)}</text>`;
    svg.innerHTML = out;
  }

  function selectPeelStep(stepNum) {
    state.activeStep = stepNum;
    const peel = state.summary?.peel_and_distill || {};
    const details = peel.peeled_blocks_detail || [];
    const blk = details.find((d) => Number(d.step) === Number(stepNum)) || details[0];
    document.querySelectorAll(".peel-tab").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.step) === Number(stepNum));
    });
    renderPeelChart(peel.peel_steps_summary || [], stepNum);
    renderStretchChart(blk);

    const tbody = $("astMatchTable").querySelector("tbody");
    tbody.innerHTML = (blk?.top_ast_matches || [])
      .map(
        (m) => `<tr>
          <td><code>${esc(m.feature)}</code></td>
          <td class="${m.spearman_r >= 0 ? "dir-pos" : "dir-neg"}">${m.spearman_r >= 0 ? "+" : ""}${Number(m.spearman_r).toFixed(3)}</td>
          <td>${Number(m.p_value).toExponential(1)}</td>
          <td>${Number(m.mi_nats).toFixed(4)}</td>
        </tr>`
      )
      .join("");

    const sl = $("snippetList");
    sl.innerHTML = (blk?.top_buggy_snippets || [])
      .map((sn) => {
        const htmlSnip = esc(sn.snippet).replace(/\[\[(.*?)\]\]/g, "<mark>$1</mark>");
        return `<div class="snippet-card">
          <div class="snippet-meta">${esc(sn.repo)} · ${esc(sn.qualname)} · L${sn.lineno} · AST <b>${esc(sn.ast_node)}</b></div>
          <div class="snippet-code">${htmlSnip}</div>
        </div>`;
      })
      .join("");
  }

  function renderPeelPanel(data) {
    const details = data.peel_and_distill?.peeled_blocks_detail || [];
    const tabs = $("peelTabs");
    tabs.innerHTML = details
      .map(
        (b) => `<button type="button" class="peel-tab" data-step="${b.step}">
          <strong>Peel ${b.step} · Block #${b.block_id}</strong>
          <span>SR ${Number(b.effective_stable_rank).toFixed(2)} · κ ${Number(b.stretch_peak_ratio).toFixed(2)}x</span>
        </button>`
      )
      .join("");
    tabs.querySelectorAll(".peel-tab").forEach((btn) => {
      btn.addEventListener("click", () => selectPeelStep(Number(btn.dataset.step)));
    });
    if (details.length) selectPeelStep(details[0].step);
  }

  function renderCohortBenchmarks(data) {
    const ev = data.external_eval || {};
    const groups = [
      {
        label: "Discovery Val",
        ast: ev.discovery_val?.distilled_ast_auroc ?? 0.5,
        qwen: ev.discovery_val?.qwen3_4b_teacher_auroc ?? 0.5,
        lit: ev.discovery_val?.literature_auroc ?? 0.5,
      },
      {
        label: "OPTIMA External",
        ast: ev.optima_external?.distilled_ast_auroc ?? 0.5,
        qwen: ev.optima_external?.qwen3_4b_teacher_auroc ?? 0.5,
        lit: ev.optima_external?.literature_auroc ?? 0.5,
      },
      {
        label: "Parkinson's Ctrl",
        ast: ev.parkinsons_confounder?.distilled_ast_auroc ?? 0.5,
        qwen: ev.parkinsons_confounder?.qwen3_4b_teacher_auroc ?? 0.5,
        lit: ev.parkinsons_confounder?.literature_auroc ?? 0.5,
      },
    ];

    const svg = $("cohortBarSvg");
    const W = 460, H = 215, padL = 40, padR = 14, padT = 18, padB = 34;
    const yAt = (v) => padT + ((1.0 - v) / 0.65) * (H - padT - padB); // 0.35 .. 1.0
    let out = "";
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9].forEach((yv) => {
      const yp = yAt(yv);
      const dash = yv === 0.5 ? `stroke-dasharray="4 3" stroke="rgba(251,191,36,0.55)"` : `stroke="rgba(148,163,184,0.14)"`;
      out += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" ${dash} />`;
      out += `<text x="${padL - 5}" y="${yp + 3}" fill="#94a3b8" font-size="9.5" text-anchor="end">${yv.toFixed(1)}</text>`;
    });

    const gW = (W - padL - padR) / groups.length;
    const barW = 26;
    const series = [
      { key: "ast", color: "#34d399" },
      { key: "qwen", color: "#60a5fa" },
      { key: "lit", color: "#f87171" },
    ];
    groups.forEach((g, gi) => {
      const gx = padL + gi * gW + gW / 2;
      series.forEach((s, si) => {
        const val = Math.max(0.35, Math.min(1.0, Number(g[s.key])));
        const bx = gx + (si - 1) * (barW + 5) - barW / 2;
        const by = yAt(val);
        const bh = Math.max(2, yAt(0.35) - by);
        out += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${s.color}" opacity="0.9" />`;
        out += `<text x="${bx + barW / 2}" y="${by - 4}" fill="#e2e8f0" font-size="9.5" text-anchor="middle">${val.toFixed(2)}</text>`;
      });
      out += `<text x="${gx}" y="${H - 10}" fill="#cbd5e1" font-size="11" text-anchor="middle">${g.label}</text>`;
    });
    svg.innerHTML = out;

    // OPTIMA ROC curves
    const rSvg = $("optimaRocSvg");
    const roc = ev.optima_external?.roc || {};
    const rW = 460, rH = 215, rL = 42, rR = 16, rT = 14, rB = 30;
    const rx = (v) => rL + v * (rW - rL - rR);
    const ry = (v) => rT + (1 - v) * (rH - rT - rB);
    let rout = "";
    [0, 0.25, 0.5, 0.75, 1.0].forEach((t) => {
      rout += `<line x1="${rL}" y1="${ry(t)}" x2="${rW - rR}" y2="${ry(t)}" stroke="rgba(148,163,184,0.13)" />`;
      rout += `<line x1="${rx(t)}" y1="${rT}" x2="${rx(t)}" y2="${rH - rB}" stroke="rgba(148,163,184,0.13)" />`;
    });
    rout += `<line x1="${rx(0)}" y1="${ry(0)}" x2="${rx(1)}" y2="${ry(1)}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="4 4" />`;
    const curves = [
      { key: "literature", color: "#f87171", width: 2 },
      { key: "qwen3_4b_teacher", color: "#60a5fa", width: 2.3 },
      { key: "distilled_ast", color: "#34d399", width: 2.8 },
    ];
    curves.forEach((c) => {
      const d = roc[c.key];
      if (!d || !d.fpr) return;
      const pts = d.fpr.map((f, i) => `${rx(f).toFixed(1)},${ry(d.tpr[i]).toFixed(1)}`).join(" ");
      rout += `<polyline fill="none" stroke="${c.color}" stroke-width="${c.width}" points="${pts}" />`;
    });
    rout += `<text x="${(rL + rW - rR) / 2}" y="${rH - 8}" fill="#94a3b8" font-size="10" text-anchor="middle">False Positive Rate</text>`;
    rout += `<text x="12" y="${(rT + rH - rB) / 2}" fill="#94a3b8" font-size="10" text-anchor="middle" transform="rotate(-90 12 ${(rT + rH - rB) / 2})">True Positive Rate</text>`;
    rSvg.innerHTML = rout;

    // Scorecard table
    const scBody = $("scorecardTable").querySelector("tbody");
    scBody.innerHTML = (data.distilled_rule?.scorecard || [])
      .map(
        (r) => `<tr>
          <td><code>${esc(r.feature)}</code></td>
          <td class="${r.weight >= 0 ? "dir-pos" : "dir-neg"}">${r.weight >= 0 ? "+" : ""}${Number(r.weight).toFixed(4)}</td>
          <td>${esc(r.direction)}</td>
          <td>${Number(r.mean).toFixed(3)} ± ${Number(r.std).toFixed(3)}</td>
          <td>${esc(r.description)}</td>
        </tr>`
      )
      .join("");
  }

  function renderHighlightedCode(code, offendingLines) {
    const lines = code.split("\n");
    const html = lines
      .map((ln, idx) => {
        const lno = idx + 1;
        const hits = offendingLines[String(lno)] || offendingLines[lno] || [];
        const cls = hits.length ? "code-line hit" : "code-line";
        const tag = hits.length ? `<span class="tag">${esc(hits.slice(0, 2).join(", "))}</span>` : "";
        return `<div class="${cls}"><span class="ln">${lno}</span><span class="src">${esc(ln)}</span>${tag}</div>`;
      })
      .join("");
    $("codeHighlighted").innerHTML = html;
  }

  async function runScan() {
    const code = $("codeInput").value;
    if (!code.trim()) return;
    const btn = $("runScanBtn");
    btn.disabled = true;
    btn.textContent = "Scanning…";
    try {
      const resp = await fetch("/api/distill/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, run_qwen: true }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Scan failed");
      }
      const res = await resp.json();
      const ast = res.ast_rule;
      const qwen = res.qwen3_4b_teacher;
      const lit = res.literature_baseline;

      $("astProb").textContent = fmtPct(ast.probability);
      $("astBar").style.width = `${Math.round(ast.probability * 100)}%`;
      $("astLatency").textContent = `${ast.elapsed_us} µs (0 GPU)`;
      $("astTier").textContent = `Risk Tier: ${ast.risk_tier} · Logit ${ast.logit >= 0 ? "+" : ""}${ast.logit}`;

      if (qwen.probability != null) {
        $("qwenProb").textContent = fmtPct(qwen.probability);
        $("qwenBar").style.width = `${Math.round(qwen.probability * 100)}%`;
        $("qwenMode").textContent = qwen.elapsed_us ? `${Math.round(qwen.elapsed_us).toLocaleString()} µs` : qwen.mode;
        $("qwenLatency").textContent = `Layers ${(qwen.layers || []).join(", ")} · ${qwen.mode}`;
      } else {
        $("qwenProb").textContent = "N/A";
        $("qwenBar").style.width = "0%";
        $("qwenMode").textContent = qwen.mode;
        $("qwenLatency").textContent = "Start server with live Qwen3-4B for custom code forward pass";
      }

      $("litProb").textContent = fmtPct(lit.probability);
      $("litBar").style.width = `${Math.round(lit.probability * 100)}%`;
      const m = lit.metrics || {};
      $("litDetail").textContent = `LOC=${m.lit_loc} · McCabe=${m.lit_mccabe} · Nodes=${m.lit_total_ast_nodes} · Halstead=${Math.round(m.lit_halstead_volume || 0)}`;

      renderHighlightedCode(code, ast.offending_lines || {});
      $("contribList").innerHTML = (ast.contributions || [])
        .map((c) => {
          const pos = c.logit_contribution >= 0;
          const linesTxt = c.lines && c.lines.length ? ` · L${c.lines.join(",")}` : "";
          return `<div class="contrib-row">
            <div>
              <code>${esc(c.feature)} = ${c.value}${linesTxt}</code>
              <small>${esc(c.description)}</small>
            </div>
            <div class="contrib-delta ${pos ? "dir-pos" : "dir-neg"}">${pos ? "+" : ""}${Number(c.logit_contribution).toFixed(3)}</div>
          </div>`;
        })
        .join("");
    } catch (e) {
      $("presetMeta").textContent = `Error: ${e.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Scan Python Function";
    }
  }

  function renderSandbox(data) {
    const presets = data.external_eval?.ui_examples || [];
    const bar = $("presetBar");
    bar.innerHTML = presets
      .map((ex, i) => {
        const cls = ex.category.includes("Buggy") ? "bug" : ex.category.includes("Fixed") ? "fix" : "park";
        return `<button type="button" class="preset-pill ${cls}" data-idx="${i}">${esc(ex.label)}</button>`;
      })
      .join("");

    function pickPreset(i) {
      state.activePresetIdx = i;
      const ex = presets[i];
      if (!ex) return;
      bar.querySelectorAll(".preset-pill").forEach((b) => b.classList.toggle("active", Number(b.dataset.idx) === i));
      $("presetMeta").textContent = `${ex.ground_truth} | ${ex.repo}/${ex.file_path} (${ex.commit_sha}) — "${ex.commit_subject}"`;
      $("codeInput").value = ex.code;
      runScan();
    }

    bar.querySelectorAll(".preset-pill").forEach((btn) => {
      btn.addEventListener("click", () => pickPreset(Number(btn.dataset.idx)));
    });
    $("runScanBtn").addEventListener("click", runScan);
    if (presets.length) pickPreset(0);
  }

  async function init() {
    const resp = await fetch("/api/distill/summary");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.summary = data;
    renderHeaderAndKpis(data);
    renderPeelPanel(data);
    renderCohortBenchmarks(data);
    renderSandbox(data);
  }

  init().catch((err) => {
    $("gateBadge").textContent = `Load error: ${err.message}`;
  });
})();
