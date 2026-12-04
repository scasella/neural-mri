(function () {
  "use strict";

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtZ(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "n/a";
    const n = Number(v);
    return (n >= 0 ? "+" : "") + n.toFixed(2);
  }

  function tierPill(tier) {
    if (tier.startsWith("TIER_1")) return '<span class="pill t1">Tier 1 Confirmed</span>';
    if (tier.startsWith("TIER_2")) return '<span class="pill t2">Tier 2 Co-Expr</span>';
    if (tier.startsWith("TIER_3")) return '<span class="pill t3">Tier 3 Divergent</span>';
    return '<span class="pill t4">Tier 4 Clean Null</span>';
  }

  function initTabs() {
    const btns = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        btns.forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        panels.forEach((p) => p.classList.toggle("active", p.id === "tab-" + target));
      });
    });
  }

  function initCopyButtons() {
    document.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".copy-btn");
      if (!btn) return;
      const id = btn.getAttribute("data-copy");
      const el = document.getElementById(id);
      if (!el) return;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(el.textContent || "").then(() => {
          const old = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = old), 1200);
        });
      }
    });
  }

  function renderAll(bundle) {
    // Archive badge
    const m = bundle.meta;
    const badge = document.getElementById("archive-badge");
    if (badge) {
      badge.textContent = `${m.manifests_verified}/${m.manifests_total} SHA-256 Archives Intact (${m.files_verified.toLocaleString()} Files)`;
    }

    // Tab 1: Decision Matrix
    const dmBody = document.querySelector("#decision-matrix-table tbody");
    dmBody.innerHTML = bundle.decision_matrix
      .map(
        (r) =>
          `<tr><td><strong>${esc(r.regime)}</strong></td><td>${esc(r.pipeline)}</td><td><code>${esc(r.footprint)}</code></td><td>${esc(r.outcome)}</td></tr>`
      )
      .join("");

    // Tab 2: 5 Conditional-Null Gates
    const gWrap = document.getElementById("gates-container");
    gWrap.innerHTML = bundle.gates
      .map((g, i) => {
        const cid = `gate-code-${i}`;
        return `
        <div class="card gate-card">
          <h3>${esc(g.id)}: ${esc(g.title)}</h3>
          <div class="gate-compare">
            <div class="gate-box naive"><strong>Naive Trap:</strong> ${esc(g.naive)}</div>
            <div class="gate-box cond"><strong>Exact Conditional Null:</strong> ${esc(g.conditional)}</div>
          </div>
          <p style="margin:6px 0 6px;font-size:0.86rem;"><strong>Remedy:</strong> ${esc(g.remedy)}</p>
          <button class="copy-btn" data-copy="${cid}">Copy Python</button>
          <pre class="code-box" id="${cid}">${esc(g.snippet)}</pre>
        </div>`;
      })
      .join("");

    // Tab 3: Bio figures + 20-gene Dark Proteome table + GRCh38 Bench Kit tables
    const bioFigSel = document.getElementById("bio-fig-select");
    const bioFigImg = document.getElementById("bio-fig-img");
    bioFigSel.addEventListener("change", () => {
      bioFigImg.src = bioFigSel.value;
    });

    const darkEntries = bundle.bio_validation.dark_entries;
    const darkSearch = document.getElementById("dark-search");
    const darkTier = document.getElementById("dark-tier-filter");
    const darkBody = document.querySelector("#dark-table tbody");
    const darkCount = document.getElementById("dark-count");

    function renderDark() {
      const q = (darkSearch.value || "").trim().toLowerCase();
      const tf = darkTier.value;
      const rows = darkEntries.filter((e) => {
        if (tf !== "ALL" && e.tier !== tf) return false;
        if (!q) return true;
        const hay = `${e.gene} ${e.chr_arm} ${e.nominated_pathway} ${e.resolved_pathway} ${e.hpa_if_main} ${e.hpa_top_cell_type} ${e.string_top_partners} ${e.tier}`.toLowerCase();
        return hay.includes(q);
      });
      darkCount.textContent = `Showing ${rows.length} of ${darkEntries.length} frozen hypotheses`;
      darkBody.innerHTML = rows
        .map((e) => {
          const cr = e.chronos_measured
            ? `${fmtZ(e.chronos_nom_z)} (${esc(e.chronos_top1_pathway)} ${fmtZ(e.chronos_top1_z)})`
            : "Unmeasured";
          const ifPpi = `IF: ${esc(e.hpa_if_main)}; PPI&ge;400: ${e.string_ge400}${e.string_div_pw ? " (div: " + esc(e.string_div_pw) + ")" : ""}`;
          return `<tr>
            <td><strong><code>${esc(e.gene)}</code></strong></td>
            <td><code>${esc(e.chr_arm)}</code></td>
            <td><code>${esc(e.nominated_pathway)}</code></td>
            <td>${esc(e.cohort)}</td>
            <td>${fmtZ(e.cellgemma_geomean_z)}</td>
            <td>${cr}</td>
            <td>${fmtZ(e.expr_nom_z)}</td>
            <td>${fmtZ(e.hpa_sc_nom_z)} <span style="color:var(--muted);">(${esc(e.hpa_top_cell_type)})</span></td>
            <td>${ifPpi}</td>
            <td>${tierPill(e.tier)}</td>
          </tr>`;
        })
        .join("");
    }
    darkSearch.addEventListener("input", renderDark);
    darkTier.addEventListener("change", renderDark);
    renderDark();

    // Bench kit switcher
    const kitSel = document.getElementById("kit-table-select");
    const kitSearch = document.getElementById("kit-search");
    const kitHead = document.querySelector("#kit-table thead");
    const kitBody = document.querySelector("#kit-table tbody");
    const kitCount = document.getElementById("kit-count");

    function renderKit() {
      const mode = kitSel.value;
      const q = (kitSearch.value || "").trim().toLowerCase();
      if (mode === "sgrna") {
        const src = bundle.bio_validation.sgrna_rows;
        const rows = src.filter((r) => !q || JSON.stringify(r).toLowerCase().includes(q));
        kitCount.textContent = `${rows.length} / ${src.length} CRISPRi sgRNA oligos`;
        kitHead.innerHTML = "<tr><th>sgRNA ID</th><th>Gene</th><th>Arm</th><th>Role</th><th>GRCh38 Coord</th><th>TSS Off</th><th>PAM</th><th>20-nt Protospacer (5'-3')</th><th>GC%</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><code>${esc(r.sgrna_id)}</code></td><td><strong>${esc(r.gene)}</strong></td><td>${esc(r.protocol_arm)}</td><td>${esc(r.role)}</td><td><code>${esc(r.grch38_coord)}</code></td><td>${esc(r.tss_offset_bp)}</td><td><code>${esc(r.pam)}</code></td><td><code>${esc(r.protospacer)}</code></td><td>${esc(r.gc_pct)}</td></tr>`
          )
          .join("");
      } else {
        const src = bundle.bio_validation.qpcr_rows;
        const rows = src.filter((r) => !q || JSON.stringify(r).toLowerCase().includes(q));
        kitCount.textContent = `${rows.length} / ${src.length} RT-qPCR primer pairs`;
        kitHead.innerHTML = "<tr><th>Gene</th><th>Assay Group</th><th>Forward Primer (5'-3')</th><th>Tm (&deg;C)</th><th>Reverse Primer (5'-3')</th><th>Tm (&deg;C)</th><th>Amp (bp)</th><th>Junction Mode</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><strong>${esc(r.gene)}</strong></td><td>${esc(r.assay_group)}</td><td><code>${esc(r.fwd)}</code></td><td>${esc(r.fwd_tm)}</td><td><code>${esc(r.rev)}</code></td><td>${esc(r.rev_tm)}</td><td>${esc(r.amplicon_bp)}</td><td>${esc(r.junction_mode)}</td></tr>`
          )
          .join("");
      }
    }
    kitSel.addEventListener("change", renderKit);
    kitSearch.addEventListener("input", renderKit);
    renderKit();

    // Tab 4: Wave 6B Pareto & Showcase OPTIMA Pools
    const tauSel = document.getElementById("tau-select");
    const paretoBody = document.querySelector("#pareto-table tbody");
    const isoLookup = {};
    (bundle.search_cot.iso_compute || []).forEach((x) => {
      isoLookup[x.policy] = x.iso_solve_pct;
    });

    function renderPareto() {
      const tk = tauSel.value;
      const pmap = bundle.search_cot.pareto_by_tau[tk] || {};
      paretoBody.innerHTML = Object.keys(pmap)
        .map((pol) => {
          const d = pmap[pol];
          const iso = tk === "tau_050" && isoLookup[pol] !== undefined ? `${isoLookup[pol].toFixed(1)}%` : "—";
          const hi = pol === "P5_Platonic_Bivector_Kink_Guard" ? ' style="background:#f0fdf4;font-weight:700;"' : "";
          return `<tr${hi}><td><code>${esc(pol)}</code></td><td>${d.top1_pct.toFixed(1)}%</td><td>${d.maj_pct.toFixed(1)}%</td><td>${d.auroc.toFixed(4)}</td><td>${d.saved_pct.toFixed(2)}%</td><td>${iso}</td></tr>`;
        })
        .join("");
    }
    tauSel.addEventListener("change", renderPareto);
    renderPareto();

    const pools = bundle.search_cot.showcase_pools || [];
    const poolSel = document.getElementById("pool-select");
    const poolMeta = document.getElementById("pool-meta");
    const poolBody = document.querySelector("#pool-table tbody");
    poolSel.innerHTML = pools
      .map(
        (p, idx) =>
          `<option value="${idx}">${esc(p.problem_id)} [${esc(p.generator_model)}] — ${esc(p.domain)} (${p.n_correct}/${p.k_pool} correct)</option>`
      )
      .join("");

    function renderPool() {
      const p = pools[Number(poolSel.value) || 0];
      if (!p) return;
      poolMeta.textContent = `Domain: ${p.domain} | Generator: ${p.generator_model} | Expected: ${p.expected_answer} | ${p.n_correct}/${p.k_pool} correct`;
      const sorted = [...(p.rollouts || [])].sort((a, b) => Number(b.p5_score_tau50) - Number(a.p5_score_tau50));
      poolBody.innerHTML = sorted
        .map(
          (r) => `<tr>
            <td><code>${esc(r.trace_id)}</code></td>
            <td>${r.is_correct ? '<span class="pill ok">CORRECT</span>' : '<span class="pill bad">WRONG</span>'}</td>
            <td><code>${esc(r.extracted_answer)}</code></td>
            <td>${r.n_steps} (m=${r.prefix_steps_tau50})</td>
            <td>${r.n_gen_tokens} (${r.prefix_tokens_tau50})</td>
            <td><strong>${fmtZ(r.p5_score_tau50)}</strong></td>
            <td>${fmtZ(r.p2_conf_tau50)}</td>
            <td class="snippet-cell">${esc(r.opening_snippet)}</td>
          </tr>`
        )
        .join("");
    }
    poolSel.addEventListener("change", renderPool);
    renderPool();

    // Tab 5: Periodic Table E01-E12 & RK4
    const ptFigSel = document.getElementById("pt-fig-select");
    const ptFigImg = document.getElementById("pt-fig-img");
    ptFigSel.addEventListener("change", () => {
      ptFigImg.src = ptFigSel.value;
    });

    const elements = bundle.periodic_and_ode.elements;
    const elSearch = document.getElementById("el-search");
    const elBody = document.querySelector("#elements-table tbody");
    const elCount = document.getElementById("el-count");

    function renderElements() {
      const q = (elSearch.value || "").trim().toLowerCase();
      const rows = elements.filter((e) => !q || JSON.stringify(e).toLowerCase().includes(q));
      elCount.textContent = `Showing ${rows.length} of ${elements.length} elements`;
      elBody.innerHTML = rows
        .map((e) => {
          const stPill =
            e.status === "PROMOTED_3_SPECIES"
              ? '<span class="pill t1">3-Species Promoted</span>'
              : e.status === "CANONICAL_E01_E08"
              ? '<span class="pill t2">Canonical E01-E08</span>'
              : '<span class="pill t3">Generalist 2-Sp.</span>';
          return `<tr>
            <td><strong><code>${esc(e.code)}</code></strong></td>
            <td><strong>${esc(e.name)}</strong></td>
            <td>${esc(e.family)}</td>
            <td>${stPill}</td>
            <td><code>${esc(e.metric_label)}</code></td>
            <td>${esc(e.summary)}</td>
          </tr>`;
        })
        .join("");
    }
    elSearch.addEventListener("input", renderElements);
    renderElements();

    const rk4Body = document.querySelector("#rk4-table tbody");
    rk4Body.innerHTML = bundle.periodic_and_ode.rk4_policies
      .map((r) => {
        const hi = r.policy.startsWith("P5") ? ' style="background:#f0fdf4;font-weight:700;"' : "";
        return `<tr${hi}><td>${esc(r.policy)}</td><td>${r.stab_pct.toFixed(1)}%</td><td>${r.backfire_pct.toFixed(1)}%</td><td>${r.auroc.toFixed(4)}</td></tr>`;
      })
      .join("");

    const tr = bundle.periodic_and_ode.ode_triad;
    const ld = bundle.periodic_and_ode.lodo;
    document.getElementById("ode-triad-summary").innerHTML = `
      <table class="data-table">
        <thead><tr><th>ODE Domain</th><th>r(h, r_&Delta;)</th><th>Recency</th><th>Primacy</th><th>Interact.</th><th>Regime</th></tr></thead>
        <tbody>
          <tr><td><code>bio_ode</code></td><td>${fmtZ(tr.bio_ode_r)}</td><td><strong>${tr.bio_ode_recency_pct.toFixed(2)}%</strong></td><td>${tr.bio_ode_primacy_pct.toFixed(2)}%</td><td>${tr.bio_ode_interaction_pct.toFixed(2)}%</td><td>Overdamped Recency</td></tr>
          <tr><td><code>service_sim</code></td><td>${fmtZ(tr.service_sim_r)}</td><td>${tr.service_sim_recency_pct.toFixed(2)}%</td><td>${tr.service_sim_primacy_pct.toFixed(2)}%</td><td><strong>${tr.service_sim_interaction_pct.toFixed(2)}%</strong></td><td>Queue Hysteresis</td></tr>
          <tr><td><code>grid_ode</code></td><td><strong>${fmtZ(tr.grid_ode_r)}</strong></td><td><strong>${tr.grid_ode_recency_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_primacy_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_interaction_pct.toFixed(2)}%</strong></td><td>Cliff Primacy (100% Non-Rec.)</td></tr>
        </tbody>
      </table>
      <p style="margin:10px 0 0;font-size:0.84rem;color:var(--muted);">
        <strong>LODO Actuator Polarity Calibration:</strong> k=0 zero-shot <code>${ld.k0.toFixed(1)}%</code> &rarr;
        k=8 <code>${ld.k8.toFixed(1)}%</code> &rarr; k=16 <code>${ld.k16.toFixed(1)}%</code> &rarr; k=60 <code>${ld.k60.toFixed(1)}%</code>.
      </p>`;
  }

  initTabs();
  initCopyButtons();

  if (window.__NEURAL_MRI_BUNDLE__) {
    renderAll(window.__NEURAL_MRI_BUNDLE__);
  } else {
    fetch("./data/observatory_bundle.json")
      .then((r) => r.json())
      .then(renderAll)
      .catch((err) => {
        console.error("Failed to load Observatory bundle:", err);
      });
  }
})();
