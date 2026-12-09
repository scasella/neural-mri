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

  const POLICY_LABELS = {
    P0_Unpruned_Baseline: "No Early Stopping (Baseline)",
    P1_Random_Abort: "Random Early Stopping",
    P2_Confidence_Entropy_LogProb_Guard: "Confidence-Score Guard",
    P3_Surface_Length_Repetition_Guard: "Word-Length & Repetition Guard",
    P4_Platonic_Prefix_State_Guard: "Shared Brain-State Guard",
    P5_Platonic_Bivector_Kink_Guard: "Brain-Shape Turn Guard (Best)",
    P5_Single_Encoder_Self: "Single-AI Self-Check Guard",
  };

  function friendlyPolicy(raw) {
    return POLICY_LABELS[raw] || String(raw || "").replace(/_/g, " ");
  }

  function friendlyLabel(raw) {
    const s = String(raw || "");
    const map = {
      OXPHOS: "Cell Energy (OXPHOS)",
      Interferon_ISG: "Immune Defense",
      Cell_Cycle_Mitosis: "Cell Division",
      Melanocyte_Pigmentation: "Skin Pigment",
      Lysosome_Autophagy: "Cell Recycling",
      Ribosome_Translation: "Protein Building",
      DNA_Repair: "DNA Repair",
      Vesicle_Trafficking: "Cell Transport",
      Cytoskeleton_Motility: "Cell Structure & Movement",
      ER_Golgi_Secretion: "Protein Shipping",
      RNA_Splicing: "Message Editing",
      Lipid_Metabolism: "Fat Processing",
      Chromatin_Transcription: "Gene Switching",
      Apoptosis_Survival: "Cell Survival",
      Proteasome_Ubiquitin: "Protein Cleanup",
      Synapse_Neuron: "Nerve Signaling",
      bug_invariant_localization: "Software Bug Finding",
      circuit_fault_isolation: "Circuit Fault Finding",
      grid_contingency_triage: "Power-Grid Troubleshooting",
      dark_nomination: "Mystery gene",
      positive_control: "Known positive control",
      negative_control: "Safe negative control",
      PRIMER_STRADDLES_EXON_JUNCTION: "Spans gene splice",
      AMPLICON_SPANS_EXON_JUNCTION: "Crosses gene splice",
      SINGLE_EXON_DNASE_REQUIRED: "Single segment (DNA cleanup needed)",
    };
    if (map[s]) return map[s];
    return s
      .replace(/^Arm_(\w+)_/, "Group $1: ")
      .replace(/^Protocol_(\d+)_/, "Protocol $1: ")
      .replace(/CRISPRi_KD_Verification/g, "Gene-Silencing Check")
      .replace(/_/g, " ");
  }

  function tierPill(tier) {
    if (tier.startsWith("TIER_1")) return '<span class="pill t1">Tier 1 · Confirmed</span>';
    if (tier.startsWith("TIER_2")) return '<span class="pill t2">Tier 2 · Activity Match</span>';
    if (tier.startsWith("TIER_3")) return '<span class="pill t3">Tier 3 · Different Job Found</span>';
    return '<span class="pill t4">Tier 4 · Unconfirmed Yet</span>';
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
    // Verified data packages badge
    const m = bundle.meta;
    const badge = document.getElementById("archive-badge");
    if (badge) {
      badge.textContent = `${m.manifests_verified}/${m.manifests_total} Verified Data Packages Intact (${m.files_verified.toLocaleString()} Files)`;
    }

    // Tab 1: Decision Matrix
    const dmBody = document.querySelector("#decision-matrix-table tbody");
    dmBody.innerHTML = bundle.decision_matrix
      .map(
        (r) =>
          `<tr><td><strong>${esc(r.regime)}</strong></td><td>${esc(r.pipeline)}</td><td><code>${esc(r.footprint)}</code></td><td>${esc(r.outcome)}</td></tr>`
      )
      .join("");

    // Tab 2: 5 Reality Checks
    const gWrap = document.getElementById("gates-container");
    gWrap.innerHTML = bundle.gates
      .map((g, i) => {
        const cid = `gate-code-${i}`;
        return `
        <div class="card gate-card">
          <h3>${esc(g.id)}: ${esc(g.title)}</h3>
          <div class="gate-compare">
            <div class="gate-box naive"><strong>How Naive Checks Get Fooled:</strong> ${esc(g.naive)}</div>
            <div class="gate-box cond"><strong>What the Fair Reality Check Shows:</strong> ${esc(g.conditional)}</div>
          </div>
          <p style="margin:6px 0 6px;font-size:0.86rem;"><strong>How to Prevent This Trap:</strong> ${esc(g.remedy)}</p>
          <button class="copy-btn" data-copy="${cid}">Copy Python</button>
          <pre class="code-box" id="${cid}">${esc(g.snippet)}</pre>
        </div>`;
      })
      .join("");

    // Tab 3: Bio figures + 20 Mystery Human Genes table + Wet-Lab Validation Kit tables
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
        const hay = `${e.gene} ${e.chr_arm} ${e.nominated_pathway} ${friendlyLabel(e.nominated_pathway)} ${e.resolved_pathway} ${e.hpa_if_main} ${e.hpa_top_cell_type} ${e.string_top_partners} ${e.tier}`.toLowerCase();
        return hay.includes(q);
      });
      darkCount.textContent = `Showing ${rows.length} of ${darkEntries.length} mystery human genes`;
      darkBody.innerHTML = rows
        .map((e) => {
          const cr = e.chronos_measured
            ? `${fmtZ(e.chronos_nom_z)} (${esc(friendlyLabel(e.chronos_top1_pathway))} ${fmtZ(e.chronos_top1_z)})`
            : "Not in knockout database";
          const loc = e.hpa_if_main && e.hpa_if_main !== "None" ? e.hpa_if_main : "Not yet imaged";
          const ifPpi = `Location: ${esc(loc)}; Known partners: ${e.string_ge400}${e.string_div_pw ? " (points to: " + esc(friendlyLabel(e.string_div_pw)) + ")" : ""}`;
          return `<tr>
            <td><strong><code>${esc(e.gene)}</code></strong></td>
            <td><code>${esc(e.chr_arm)}</code></td>
            <td>${esc(friendlyLabel(e.nominated_pathway))}</td>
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

    // Lab validation kit switcher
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
        kitCount.textContent = `${rows.length} of ${src.length} gene-silencing guides`;
        kitHead.innerHTML = "<tr><th>Guide ID</th><th>Gene</th><th>Experiment Group</th><th>Role</th><th>Human DNA Address</th><th>Distance From Start</th><th>Anchor Tag</th><th>20-Letter DNA Guide (5'-3')</th><th>GC%</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><code>${esc(r.sgrna_id)}</code></td><td><strong>${esc(r.gene)}</strong></td><td>${esc(friendlyLabel(r.protocol_arm))}</td><td>${esc(friendlyLabel(r.role))}</td><td><code>${esc(r.grch38_coord)}</code></td><td>${esc(r.tss_offset_bp)}</td><td><code>${esc(r.pam)}</code></td><td><code>${esc(r.protospacer)}</code></td><td>${esc(r.gc_pct)}</td></tr>`
          )
          .join("");
      } else {
        const src = bundle.bio_validation.qpcr_rows;
        const rows = src.filter((r) => !q || JSON.stringify(r).toLowerCase().includes(q));
        kitCount.textContent = `${rows.length} of ${src.length} gene-activity primer pairs`;
        kitHead.innerHTML = "<tr><th>Gene</th><th>Test Group</th><th>Forward DNA Tag (5'-3')</th><th>Melt Temp (&deg;C)</th><th>Reverse DNA Tag (5'-3')</th><th>Melt Temp (&deg;C)</th><th>Piece Length</th><th>Spanning Type</th></tr>";
        kitBody.innerHTML = rows
          .map(
            (r) =>
              `<tr><td><strong>${esc(r.gene)}</strong></td><td>${esc(friendlyLabel(r.assay_group))}</td><td><code>${esc(r.fwd)}</code></td><td>${esc(r.fwd_tm)}</td><td><code>${esc(r.rev)}</code></td><td>${esc(r.rev_tm)}</td><td>${esc(r.amplicon_bp)} letters</td><td>${esc(friendlyLabel(r.junction_mode))}</td></tr>`
          )
          .join("");
      }
    }
    kitSel.addEventListener("change", renderKit);
    kitSearch.addEventListener("input", renderKit);
    renderKit();

    // Tab 4: Early-Stopping Accuracy & Real Attempt Inspector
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
          return `<tr${hi}><td><strong>${esc(friendlyPolicy(pol))}</strong></td><td>${d.top1_pct.toFixed(1)}%</td><td>${d.maj_pct.toFixed(1)}%</td><td>${(d.auroc * 100).toFixed(1)}%</td><td>${d.saved_pct.toFixed(2)}%</td><td>${iso}</td></tr>`;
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
          `<option value="${idx}">${esc(p.problem_id)} [${esc(p.generator_model)}] — ${esc(friendlyLabel(p.domain))} (${p.n_correct}/${p.k_pool} right)</option>`
      )
      .join("");

    function renderPool() {
      const p = pools[Number(poolSel.value) || 0];
      if (!p) return;
      poolMeta.textContent = `Topic: ${friendlyLabel(p.domain)} | AI Model: ${p.generator_model} | Correct Answer: ${p.expected_answer} | ${p.n_correct} of ${p.k_pool} attempts solved it`;
      const sorted = [...(p.rollouts || [])].sort((a, b) => Number(b.p5_score_tau50) - Number(a.p5_score_tau50));
      poolBody.innerHTML = sorted
        .map(
          (r) => `<tr>
            <td><code>${esc(r.trace_id)}</code></td>
            <td>${r.is_correct ? '<span class="pill ok">RIGHT</span>' : '<span class="pill bad">WRONG</span>'}</td>
            <td><code>${esc(r.extracted_answer)}</code></td>
            <td>${r.n_steps} total (${r.prefix_steps_tau50} halfway)</td>
            <td>${r.n_gen_tokens} total (${r.prefix_tokens_tau50} halfway)</td>
            <td><strong>${fmtZ(r.p5_score_tau50)}</strong></td>
            <td>${fmtZ(r.p2_conf_tau50)}</td>
            <td class="snippet-cell">${esc(r.opening_snippet)}</td>
          </tr>`
        )
        .join("");
    }
    poolSel.addEventListener("change", renderPool);
    renderPool();

    // Tab 5: Periodic Table of Breakdowns & Crisis Steering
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
      elCount.textContent = `Showing ${rows.length} of ${elements.length} breakdown patterns`;
      elBody.innerHTML = rows
        .map((e) => {
          const stPill =
            e.status === "PROMOTED_3_SPECIES"
              ? '<span class="pill t1">Confirmed in All 3 AIs</span>'
              : e.status === "CANONICAL_E01_E08"
              ? '<span class="pill t2">Core Pattern (#1–#8)</span>'
              : '<span class="pill t3">Language AIs Only</span>';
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
        const hi = r.stab_pct >= 90 ? ' style="background:#f0fdf4;font-weight:700;"' : "";
        return `<tr${hi}><td>${esc(r.policy)}</td><td>${r.stab_pct.toFixed(1)}%</td><td>${r.backfire_pct.toFixed(1)}%</td><td>${(r.auroc * 100).toFixed(1)}%</td></tr>`;
      })
      .join("");

    const tr = bundle.periodic_and_ode.ode_triad;
    const ld = bundle.periodic_and_ode.lodo;
    document.getElementById("ode-triad-summary").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Simulated System</th><th>Direction Score</th><th>Last Move Dominates</th><th>First Move Dominates</th><th>Combined Effect</th><th>What Happened</th></tr></thead>
        <tbody>
          <tr><td><strong>Biological System</strong></td><td>${fmtZ(tr.bio_ode_r)}</td><td><strong>${tr.bio_ode_recency_pct.toFixed(2)}%</strong></td><td>${tr.bio_ode_primacy_pct.toFixed(2)}%</td><td>${tr.bio_ode_interaction_pct.toFixed(2)}%</td><td>Latest action overwrites earlier ones</td></tr>
          <tr><td><strong>Busy Service Queue</strong></td><td>${fmtZ(tr.service_sim_r)}</td><td>${tr.service_sim_recency_pct.toFixed(2)}%</td><td>${tr.service_sim_primacy_pct.toFixed(2)}%</td><td><strong>${tr.service_sim_interaction_pct.toFixed(2)}%</strong></td><td>Lingering backlog — order &amp; timing interact</td></tr>
          <tr><td><strong>Power Grid Under Stress</strong></td><td><strong>${fmtZ(tr.grid_ode_r)}</strong></td><td><strong>${tr.grid_ode_recency_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_primacy_pct.toFixed(2)}%</strong></td><td><strong>${tr.grid_ode_interaction_pct.toFixed(2)}%</strong></td><td>Early cliff — first move locks in the crash</td></tr>
        </tbody>
      </table>
      <p style="margin:10px 0 0;font-size:0.84rem;color:var(--muted);">
        <strong>Calibrating Controls on a Brand-New System:</strong> 0 examples <code>${ld.k0.toFixed(1)}%</code> &rarr;
        8 examples <code>${ld.k8.toFixed(1)}%</code> &rarr; 16 examples <code>${ld.k16.toFixed(1)}%</code> &rarr; 60 examples <code>${ld.k60.toFixed(1)}%</code>.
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
        console.error("Failed to load research portal data:", err);
      });
  }
})();
