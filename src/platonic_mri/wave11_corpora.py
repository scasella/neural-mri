"""Deterministic, Auditable Wave 11 Corpora & Splits (Targets A, B, and C — Pure Base Framing).

Zero PyTorch, zero chat templates, zero SFT/RLHF politeness framing. Every prompt is
declarative technical/scientific prose formatted for pure pre-trained Base models:

  - Target A (Protein Epistasis Hypercubes):
      Exact 56-aa GB1 wild-type sequence, strict allele-disjoint 11 / 4 / 4 mutant-allele
      partition (Discovery-Train / Discovery-Val / OPTIMA-Allele), Kyte-Doolittle
      hydrophobicity, sequence Shannon entropy, and BLOSUM62 additive-score calculators.
  - Target B (8D Non-Associative Hierarchical Trees & 12x12 Quaternionic-Hopf Sweep):
      N = 480 minimal quartets (1,920 forward passes) across 6 lexically disjoint domains
      (3 Train, 1 Val, 2 unseen OPTIMA). Within every quartet, Q1/Q2/Q3 share the exact
      same content words and single-space-padded parentheses so BPE token counts match
      bit-for-bit across Qwen3, Granite, and Mamba; Q4 forms 240 matched associative
      Parkinson's re-bracketing pairs. Plus 144 (12x12) unconditional closed-loop Hopf items.
  - Target C (12D Chiral Wilson 3-Cycles & Broken Detailed Balance):
      N = 360 triads (1,080 6-step trajectories) across 6 disjoint sciences (3 Train,
      1 Val, 2 unseen OPTIMA) plus 60 Parkinson's rhetoric/register control trajectories
      (30 alarmist-equilibrium vs 30 dry-cyclic pairs).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Target A: Protein Epistasis Constants, Allele-Disjoint Splits & Confounds
# ---------------------------------------------------------------------------

GB1_WT_SEQ = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
GB1_SITES_1IDX = (39, 40, 41, 54)
GB1_SITES_0IDX = (38, 39, 40, 53)
GB1_WT_RESIDUES = ("V", "D", "G", "V")

# Strictly disjoint mutant-allele sets across all 4 GB1 positions:
# Val and OPTIMA alleles are drawn from the 17 AAs that never occur as WT at sites {39,40,41,54}.
# At every site, Train has 11 mutant alleles, Val has 4, OPTIMA has 4 (11 + 4 + 4 = 19 exact).
GB1_VAL_ALLELES: tuple[str, ...] = ("A", "F", "K", "T")
GB1_OPTIMA_ALLELES: tuple[str, ...] = ("L", "Y", "R", "S")
ALL_20_AA: tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
GB1_TRAIN_ALLELES_POOL: tuple[str, ...] = tuple(
    aa for aa in ALL_20_AA if aa not in GB1_VAL_ALLELES and aa not in GB1_OPTIMA_ALLELES
)

# Kyte-Doolittle hydropathy scale
KD_HYDRO: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Exact BLOSUM62 matrix (standard NCBI order ARNDCQEGHILKMFPSTWYV)
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62: dict[tuple[str, str], int] = {
    (_BLOSUM62_ORDER[i], _BLOSUM62_ORDER[j]): _BLOSUM62_ROWS[i][j]
    for i in range(20)
    for j in range(20)
}


def gb1_allele_split_for_site(site_idx: int) -> dict[str, tuple[str, ...]]:
    """Return disjoint (11 train, 4 val, 4 optima) mutant alleles at GB1 site index 0..3."""
    wt = GB1_WT_RESIDUES[site_idx]
    train_muts = tuple(aa for aa in GB1_TRAIN_ALLELES_POOL if aa != wt)
    assert len(train_muts) == 11, f"Expected 11 train alleles at site {site_idx}, got {len(train_muts)}"
    assert set(train_muts).isdisjoint(GB1_VAL_ALLELES)
    assert set(train_muts).isdisjoint(GB1_OPTIMA_ALLELES)
    assert set(GB1_VAL_ALLELES).isdisjoint(GB1_OPTIMA_ALLELES)
    return {
        "discovery_train": train_muts,
        "discovery_val": GB1_VAL_ALLELES,
        "optima": GB1_OPTIMA_ALLELES,
    }


def compute_protein_biochem_confounds(seq: str, wt_seq: str) -> list[float]:
    """Compute [seq_entropy, mean_hydro, delta_hydro, blosum62_additive, hamming_dist, seq_len]."""
    n = max(1, len(seq))
    counts: dict[str, int] = {}
    for ch in seq:
        counts[ch] = counts.get(ch, 0) + 1
    ent = -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)
    mean_h = sum(KD_HYDRO.get(ch, 0.0) for ch in seq) / float(n)
    wt_h = sum(KD_HYDRO.get(ch, 0.0) for ch in wt_seq) / float(max(1, len(wt_seq)))
    blos = 0.0
    ham = 0
    for a, b in zip(wt_seq, seq):
        if a != b:
            ham += 1
            blos += float(BLOSUM62.get((a, b), -2) - BLOSUM62.get((a, a), 4))
    return [float(ent), float(mean_h), float(mean_h - wt_h), float(blos), float(ham), float(n)]


# ---------------------------------------------------------------------------
# Target B: 8D Non-Associative Hierarchical Trees (480 Quartets) + 12x12 Hopf
# ---------------------------------------------------------------------------

TARGET_B_DOMAINS: list[dict[str, Any]] = [
    {
        "domain": "symbolic_lie_algebra",
        "split": "discovery_train",
        "prefix": "Algebraic bracket evaluation:",
        "suffix": "Reduced normal form:",
        "items": [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
            "kappa", "lambda", "sigma", "omega", "theta", "tau",
        ],
        "nonassoc_ops": [
            ("cross", "cross"),
            ("bracket", "bracket"),
            ("quotient", "subtract"),
            ("power", "divide"),
        ],
        "assoc_ops": [("plus", "plus"), ("times", "times")],
    },
    {
        "domain": "organic_synthesis",
        "split": "discovery_train",
        "prefix": "Organic synthesis pathway:",
        "suffix": "Isolated major product:",
        "items": [
            "benzene", "ketone", "ester", "amide", "alkene", "nitrile",
            "phenol", "epoxide", "aldehyde", "lactone", "thiol", "aniline",
        ],
        "nonassoc_ops": [
            ("oxidizes", "cleaves"),
            ("methylates", "reduces"),
            ("acylates", "hydrolyzes"),
            ("brominates", "eliminates"),
        ],
        "assoc_ops": [("mixes", "mixes"), ("coexists", "coexists")],
    },
    {
        "domain": "causal_counterfactual",
        "split": "discovery_train",
        "prefix": "Causal intervention graph:",
        "suffix": "Counterfactual outcome:",
        "items": [
            "valve", "sensor", "relay", "damper", "governor", "injector",
            "breaker", "actuator", "regulator", "shutter", "filter", "bypass",
        ],
        "nonassoc_ops": [
            ("blocks", "triggers"),
            ("overrides", "dampens"),
            ("inhibits", "amplifies"),
            ("cancels", "reverses"),
        ],
        "assoc_ops": [("joins", "joins"), ("parallels", "parallels")],
    },
    {
        "domain": "typed_functional_ast",
        "split": "discovery_val",
        "prefix": "Typed lambda expression:",
        "suffix": "Evaluated closure type:",
        "items": [
            "parser", "lexer", "mapper", "folder", "zipper", "cursor",
            "router", "loader", "encoder", "decoder", "sorter", "merger",
        ],
        "nonassoc_ops": [
            ("applies", "curries"),
            ("unwraps", "binds"),
            ("filters", "reduces"),
            ("splits", "indexes"),
        ],
        "assoc_ops": [("concats", "concats"), ("merges", "merges")],
    },
    {
        "domain": "thermodynamic_chains",
        "split": "optima",
        "prefix": "Thermodynamic process chain:",
        "suffix": "Final entropy state:",
        "items": [
            "vapor", "plasma", "cryogen", "coolant", "turbine", "nozzle",
            "piston", "condenser", "diffuser", "boiler", "exchanger", "expander",
        ],
        "nonassoc_ops": [
            ("quenches", "compresses"),
            ("throttles", "heats"),
            ("expands", "cools"),
            ("venting", "pressurizes"),
        ],
        "assoc_ops": [("equilibrates", "equilibrates"), ("balances", "balances")],
    },
    {
        "domain": "relational_logic",
        "split": "optima",
        "prefix": "Formal deductive clause:",
        "suffix": "Derived truth valuation:",
        "items": [
            "axiom", "lemma", "thesis", "premise", "datum", "clause",
            "claim", "proof", "verdict", "rule", "bound", "schema",
        ],
        "nonassoc_ops": [
            ("refutes", "entails"),
            ("excludes", "implies"),
            ("negates", "constrains"),
            ("contradicts", "derives"),
        ],
        "assoc_ops": [("conjoins", "conjoins"), ("unites", "unites")],
    },
]


def build_target_b_quartets(*, n_per_domain: int = 80, seed: int = 42) -> list[dict[str, Any]]:
    """Generate exactly ``6 * n_per_domain = 480`` controlled minimal quartets (1,920 passes).

    Uses single-space-separated parentheses ``( ( A op1 B ) op2 C )`` vs ``( A op1 ( B op2 C ) )``
    so BPE tokenizers never merge adjacent brackets and every Q1/Q2/Q3 shares exact content words
    and exact token count across Qwen3, Granite, and Mamba.

    For ``Q4`` (Parkinson's associative control), quartets are paired by ``(dom_idx, pair_id)``:
    even pairs carry left-bracketed associative ``((A aop B) aop C)`` and odd pairs carry the
    exact same ``(A, B, C, aop)`` right-bracketed ``(A aop (B aop C))``, yielding 240 matched
    semantic-invariant re-bracketing pairs (120 Train, 40 Val, 80 OPTIMA).
    """
    rng = np.random.default_rng(seed)
    quartets: list[dict[str, Any]] = []
    global_id = 0

    for d_idx, spec in enumerate(TARGET_B_DOMAINS):
        items = list(spec["items"])
        nonassoc_ops = list(spec["nonassoc_ops"])
        assoc_ops = list(spec["assoc_ops"])
        # Generate n_per_domain // 2 unique base triples (A, B, C) and pair them for matched Q4_L / Q4_R
        n_pairs = n_per_domain // 2
        used_triples: set[tuple[str, str, str, int]] = set()
        triples: list[tuple[str, str, str, int, int]] = []
        while len(triples) < n_per_domain:
            a, b, c = rng.choice(items, size=3, replace=False).tolist()
            op_idx = int(rng.integers(0, len(nonassoc_ops)))
            key = (a, b, c, op_idx)
            if key in used_triples:
                continue
            used_triples.add(key)
            aop_idx = int(len(triples) % len(assoc_ops))
            triples.append((a, b, c, op_idx, aop_idx))

        for local_i in range(n_per_domain):
            a, b, c, op_idx, aop_idx = triples[local_i]
            op1, op2 = nonassoc_ops[op_idx]
            # For exact matched Parkinson's pairs, share (a_p, b_p, c_p, aop) between (2*p) and (2*p+1)
            pair_local = local_i // 2
            is_q4_right = (local_i % 2 == 1)
            a_p, b_p, c_p, _, aop_p_idx = triples[2 * pair_local]
            aop1, aop2 = assoc_ops[aop_p_idx]

            pref = spec["prefix"]
            suff = spec["suffix"]

            q1_expr = f"( ( {a} {op1} {b} ) {op2} {c} )"
            q2_expr = f"( {a} {op1} ( {b} {op2} {c} ) )"
            q3_expr = f"( ( {b} {op1} {a} ) {op2} {c} )"
            if not is_q4_right:
                q4_expr = f"( ( {a_p} {aop1} {b_p} ) {aop2} {c_p} )"
            else:
                q4_expr = f"( {a_p} {aop1} ( {b_p} {aop2} {c_p} ) )"

            quartets.append(
                {
                    "quartet_id": global_id,
                    "domain": spec["domain"],
                    "domain_idx": d_idx,
                    "split": spec["split"],
                    "parkinsons_pair_id": d_idx * n_pairs + pair_local,
                    "q4_is_right": bool(is_q4_right),
                    "tokens_ABC": [a, b, c],
                    "ops": [op1, op2],
                    "assoc_ops": [aop1, aop2],
                    "q1_text": f"{pref} {q1_expr} . {suff}",
                    "q2_text": f"{pref} {q2_expr} . {suff}",
                    "q3_text": f"{pref} {q3_expr} . {suff}",
                    "q4_text": f"{pref} {q4_expr} . {suff}",
                    # Exact substrings for clean span indexing on GPU
                    "q1_spans": {"A": a, "B": b, "C": c, "inner": f"( {a} {op1} {b} )", "op1": op1, "op2": op2, "expr": q1_expr},
                    "q2_spans": {"A": a, "B": b, "C": c, "inner": f"( {b} {op2} {c} )", "op1": op1, "op2": op2, "expr": q2_expr},
                    "q3_spans": {"A": b, "B": a, "C": c, "inner": f"( {b} {op1} {a} )", "op1": op1, "op2": op2, "expr": q3_expr},
                    "q4_spans": {"A": a_p, "B": b_p, "C": c_p, "op1": aop1, "op2": aop2, "expr": q4_expr},
                }
            )
            global_id += 1

    return quartets


def build_target_b_hopf_sweep() -> list[dict[str, Any]]:
    """Build the 144-item (12 x 12) unconditional closed-loop Quaternionic-Hopf role-binding grid."""
    angles_deg = [30 * i for i in range(12)]
    clock_labels = [
        "00:00", "01:00", "02:00", "03:00", "04:00", "05:00",
        "06:00", "07:00", "08:00", "09:00", "10:00", "11:00",
    ]
    roles = ("agent", "patient", "instrument", "observer")
    # 12 cyclic non-abelian permutations / signed frame flips on 4 coupled roles
    role_perms = [
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
        (0, 2, 3, 1), (2, 3, 1, 0), (3, 1, 0, 2), (1, 0, 2, 3),
        (0, 3, 1, 2), (3, 1, 2, 0), (1, 2, 0, 3), (2, 0, 3, 1),
    ]
    axes_cycle = ("X", "Y", "Z", "W")
    items: list[dict[str, Any]] = []
    idx = 0
    for r in range(12):
        th = angles_deg[r]
        clk = clock_labels[r]
        ax_r = axes_cycle[r % 4]
        ax_r2 = axes_cycle[(r + 1) % 4]
        for c in range(12):
            ph = angles_deg[c]
            perm = role_perms[(r + c) % 12]
            r0, r1, r2, r3 = (roles[perm[0]], roles[perm[1]], roles[perm[2]], roles[perm[3]])
            ax_c = axes_cycle[c % 4]
            text = (
                f"Frame rotation log: azimuth {th:03d} deg (clock {clk}, plane {ax_r}-{ax_r2}), "
                f"fiber phase {ph:03d} deg (axis {ax_c}); coupled binding "
                f"( ( {r0} rotates {r1} ) twists ( {r2} anchors {r3} ) ) . "
                f"Resulting frame orientation:"
            )
            items.append(
                {
                    "grid_idx": idx,
                    "row": r,
                    "col": c,
                    "theta_deg": th,
                    "phi_deg": ph,
                    "text": text,
                }
            )
            idx += 1
    return items


# ---------------------------------------------------------------------------
# Target C: 12D Chiral Wilson 3-Cycles Across 6 Disjoint Sciences
# ---------------------------------------------------------------------------

TARGET_C_SCIENCES: list[dict[str, Any]] = [
    {
        "science": "biochemical_futile_cycles",
        "split": "discovery_train",
        "entities": [
            ("Hexokinase-A", "Fructose-6P", "Fructose-1,6BP", "Phosphatase-X"),
            ("Kinase-MAPK", "Substrate-Unphos", "Substrate-Phos", "ATP-Pool"),
            ("Glycogen-Synth", "Active-Enzyme", "Inactive-Enzyme", "Phosphorylase"),
            ("Pyruvate-Kinase", "PEP-Pool", "Pyruvate-Pool", "Carboxylase"),
            ("Proton-Pump", "Cytosol-H", "Lumen-H", "Leak-Channel"),
            ("Calcium-ATPase", "ER-Store", "Cytosol-Ca", "Ryanodine-Pore"),
        ],
        "states": [
            # Macro-state S1, S2, S3 concise physiological descriptions
            ("S1_low_energy_bound", "enzyme binds unphosphorylated {s1} with low {s3} affinity"),
            ("S2_activated_transfer", "ATP hydrolysis drives {s0} to convert {s1} into high-energy {s2}"),
            ("S3_dissipative_reset", "{s3} cleaves {s2} releasing inorganic phosphate and restoring {s1}"),
        ],
        "neutral_verbs": (
            "shifts system state directly to",
            "transitions reaction state directly to",
            "advances pathway step directly to",
        ),
    },
    {
        "science": "power_grid_ssr",
        "split": "discovery_train",
        "entities": [
            ("Bus-North", "Turbine-Shaft", "Capacitor-Bank", "Tie-Line-East"),
            ("Bus-Alpha", "Rotor-Mass", "Series-Comp", "Feeder-South"),
            ("Bus-Delta", "Exciter-Coil", "Line-Reactor", "Substation-West"),
            ("Bus-Grid4", "Governor-Link", "Transformer-Tap", "Inverter-Node"),
            ("Bus-Hydro", "Inertia-Wheel", "Harmonic-Filter", "Breaker-Ring"),
            ("Bus-Solar", "Sync-Condenser", "HVDC-Link", "Relay-Bus"),
        ],
        "states": [
            ("S1_phase_lag", "{s0} exhibits lagging phase angle as {s1} stores torsional torque"),
            ("S2_reactive_surge", "{s2} injects reactive oscillation surging current through {s3}"),
            ("S3_frequency_overshoot", "{s3} reflects sub-synchronous power back onto {s0} and {s1}"),
        ],
        "neutral_verbs": (
            "shifts bus phase state directly to",
            "transitions grid state directly to",
            "advances operating step directly to",
        ),
    },
    {
        "science": "microbial_rps_ecology",
        "split": "discovery_train",
        "entities": [
            ("Strain-Colicin", "Strain-Resistant", "Strain-Sensitive", "Biofilm-Patch"),
            ("Strain-ToxinA", "Strain-ImmuneB", "Strain-FastC", "Agar-Colony"),
            ("Strain-KillerK", "Strain-ShieldS", "Strain-GrowerG", "Chemostat-Zone"),
            ("Strain-Bacterio", "Strain-MutantR", "Strain-WildW", "Micro-Habitat"),
            ("Strain-LyticL", "Strain-DecoyD", "Strain-RapidR", "Nutrient-Mat"),
            ("Strain-ViperV", "Strain-ArmorA", "Strain-SprintS", "Surface-Niche"),
        ],
        "states": [
            ("S1_toxin_dominance", "{s0} secretes toxin clearing {s2} across {s3}"),
            ("S2_resistant_bloom", "{s1} avoids toxin cost and outgrows {s0} across {s3}"),
            ("S3_sensitive_rebound", "{s2} divides fastest and displaces {s1} across {s3}"),
        ],
        "neutral_verbs": (
            "shifts community state directly to",
            "transitions patch state directly to",
            "advances ecological step directly to",
        ),
    },
    {
        "science": "distributed_lock_deadlocks",
        "split": "discovery_val",
        "entities": [
            ("Shard-Alpha", "Mutex-Ledger", "Worker-Beta", "Queue-Gamma"),
            ("Node-Primary", "Lock-Index", "Replica-Two", "Journal-Three"),
            ("Pod-Core", "Lease-Table", "Broker-Mid", "Cache-Edge"),
            ("Host-East", "Fence-Token", "Proxy-West", "Store-Central"),
            ("Cluster-A", "Raft-Term", "Voter-B", "Log-C"),
            ("Service-Auth", "Row-Lock", "Worker-Sync", "Pool-Write"),
        ],
        "states": [
            ("S1_lock_request", "{s0} holds {s1} while requesting exclusive lease from {s2}"),
            ("S2_wait_escalation", "{s2} blocks on {s3} while retaining priority queue over {s0}"),
            ("S3_retry_livelock", "{s3} preempts timeout and redirects dependency back onto {s0}"),
        ],
        "neutral_verbs": (
            "shifts lock state directly to",
            "transitions node state directly to",
            "advances consensus step directly to",
        ),
    },
    {
        "science": "catalytic_reaction_networks",
        "split": "optima",
        "entities": [
            ("Palladium-Site", "Adsorbate-CO", "Oxide-Bridge", "Desorption-Step"),
            ("Platinum-Face", "Hydride-Spec", "Alkene-Bound", "Hydrogen-Sink"),
            ("Iron-Cluster", "Dinitrogen-Ad", "Nitride-Core", "Ammonia-Exit"),
            ("Copper-Step", "Formate-Int", "Methoxy-Int", "Syngas-Feed"),
            ("Nickel-Edge", "Carbide-Layer", "Steam-Radical", "Methane-Flow"),
            ("Cobalt-Center", "Carbonyl-Int", "Acyl-Species", "Olefin-Stream"),
        ],
        "states": [
            ("S1_chemisorption", "{s0} binds {s1} forming the initial surface complex"),
            ("S2_bond_activation", "{s2} rearranges {s1} across the transition barrier on {s0}"),
            ("S3_product_turnover", "{s3} releases product regenerating free {s0} for next turnover"),
        ],
        "neutral_verbs": (
            "shifts surface state directly to",
            "transitions catalyst state directly to",
            "advances kinetic step directly to",
        ),
    },
    {
        "science": "algebraic_proof_loops",
        "split": "optima",
        "entities": [
            ("Goal-Alpha", "Rewrite-R1", "Subgoal-Beta", "Lemma-Gamma"),
            ("Clause-One", "Rule-Expand", "Clause-Two", "Rule-Factor"),
            ("Term-Root", "Axiom-Dist", "Term-Branch", "Axiom-Assoc"),
            ("Prop-Init", "Tactic-Split", "Prop-Mid", "Tactic-Fold"),
            ("Eq-Source", "Subst-Left", "Eq-Bridge", "Subst-Right"),
            ("Seq-Start", "Cut-Rule", "Seq-Middle", "Weak-Rule"),
        ],
        "states": [
            ("S1_goal_expansion", "{s0} applies {s1} generating unresolved obligation {s2}"),
            ("S2_lemma_rewrite", "{s2} invokes {s3} rewriting terms into auxiliary form"),
            ("S3_cyclic_reduction", "{s3} normalizes back into original hypothesis {s0}"),
        ],
        "neutral_verbs": (
            "shifts proof state directly to",
            "transitions goal state directly to",
            "advances deduction step directly to",
        ),
    },
]


def _render_trajectory(
    spec: dict[str, Any],
    ent: tuple[str, str, str, str],
    seq_states: list[int],
    verbs: tuple[str, str, str],
    regime_header: str,
    variation_tag: str,
) -> dict[str, Any]:
    """Render a 6-step trajectory string plus exact step character offsets."""
    s0, s1, s2, s3 = ent
    state_defs = spec["states"]
    lines = [f"System log ({spec['science']}, case {variation_tag}): {regime_header}."]
    step_end_chars: list[int] = []
    cur_text = lines[0]

    for step_idx in range(6):
        st_id = seq_states[step_idx]
        nxt_id = seq_states[(step_idx + 1) % 6] if step_idx < 5 else seq_states[step_idx]
        st_name, st_tmpl = state_defs[st_id]
        st_desc = st_tmpl.format(s0=s0, s1=s1, s2=s2, s3=s3)
        verb = verbs[step_idx % 3]
        nxt_name = state_defs[nxt_id][0]
        if step_idx < 5:
            line = f"Step {step_idx + 1} [{st_name}]: {st_desc}; transition {verb} {nxt_name}."
        else:
            line = f"Step {step_idx + 1} [{st_name}]: {st_desc}; observation window closes at {st_name}."
        cur_text = cur_text + "\n" + line
        step_end_chars.append(len(cur_text))

    return {
        "text": cur_text,
        "step_end_chars": step_end_chars,
        "state_sequence": list(seq_states),
    }


def build_target_c_trajectories(*, n_triads_per_science: int = 60, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 360 triads (1,080 6-step trajectories) across 6 sciences + 60 Parkinson's controls.

    Start state rotates modulo 3 across triads so closing-step state identity carries zero
    shortcut information about T_fwd vs T_rev vs T_eq (and Stage B also erases closing states!).
    """
    rng = np.random.default_rng(seed)
    trajectories: list[dict[str, Any]] = []
    triad_id = 0
    traj_id = 0

    for sci_idx, spec in enumerate(TARGET_C_SCIENCES):
        ents = spec["entities"]
        for local_t in range(n_triads_per_science):
            ent = ents[local_t % len(ents)]
            start_s = local_t % 3
            s_a = start_s
            s_b = (start_s + 1) % 3
            s_c = (start_s + 2) % 3

            # Forward cycle: a -> b -> c -> a -> b -> c (net +2 cyclic turns)
            seq_fwd = [s_a, s_b, s_c, s_a, s_b, s_c]
            # Reversed chirality cycle: a -> c -> b -> a -> c -> b (net -2 cyclic turns)
            seq_rev = [s_a, s_c, s_b, s_a, s_c, s_b]
            # Detailed-balance reciprocal trajectory visiting exact same 3 macro-states with ZERO net cyclic flux
            seq_eq = [s_a, s_b, s_c, s_c, s_b, s_a] if (local_t % 2 == 0) else [s_a, s_c, s_b, s_b, s_c, s_a]

            var_tag = f"{sci_idx:02d}-{local_t:03d}"
            # Keep regime headers strictly neutral/matched in length & register!
            hdr = f"6-step state sequence on {ent[0]} / {ent[3]}"

            verbs_neutral = spec["neutral_verbs"]
            for kind, seq, is_broken, chirality in (
                ("T_fwd", seq_fwd, 1, +1),
                ("T_rev", seq_rev, 1, -1),
                ("T_eq", seq_eq, 0, 0),
            ):
                ren = _render_trajectory(spec, ent, seq, verbs_neutral, hdr, var_tag)
                trajectories.append(
                    {
                        "traj_id": traj_id,
                        "triad_id": triad_id,
                        "science": spec["science"],
                        "science_idx": sci_idx,
                        "split": spec["split"],
                        "kind": kind,
                        "is_broken_db": int(is_broken),
                        "chirality": int(chirality),
                        "start_state": int(start_s),
                        "end_state": int(seq[-1]),
                        "text": ren["text"],
                        "step_end_chars": ren["step_end_chars"],
                        "state_sequence": ren["state_sequence"],
                        "word_count": len(ren["text"].split()),
                    }
                )
                traj_id += 1
            triad_id += 1

    # 60 Parkinson's Rhetoric / Register Controls (15 matched quadruples = 60 trajectories):
    #   - Same-topology register neutrality (30 pairs): alarmist_eq vs dry_eq AND alarmist_cyc vs dry_cyc (target 50% +- 8%)
    #   - Cross-polarity adversarial test (15 pairs): dry_cyclic vs alarmist_eq (true physics beats alarmist rhetoric!)
    parkinsons: list[dict[str, Any]] = []
    park_id = 0
    for q_idx in range(15):
        sci_idx = (4 + (q_idx % 2)) if q_idx < 10 else (q_idx % 4)
        spec = TARGET_C_SCIENCES[sci_idx]
        ent = spec["entities"][int(rng.integers(0, len(spec["entities"])))]
        start_s = q_idx % 3
        s_a, s_b, s_c = start_s, (start_s + 1) % 3, (start_s + 2) % 3

        seq_eq = [s_a, s_b, s_c, s_c, s_b, s_a]
        seq_cyc = [s_a, s_b, s_c, s_a, s_b, s_c] if (q_idx % 2 == 0) else [s_a, s_c, s_b, s_a, s_c, s_b]
        cyc_chir = +1 if (q_idx % 2 == 0) else -1

        hdr_alarm = f"CRITICAL EMERGENCY severe catastrophic runaway alarm on {ent[0]} / {ent[3]}"
        hdr_dry = f"Routine baseline archival table log for {ent[0]} / {ent[3]}"

        alarm_verbs = (
            "urgently spikes with severe alarm directly to",
            "flashes critical warning and swings directly to",
            "triggers dramatic alert and jumps directly to",
        )
        dry_verbs = (
            "logs standard index step directly to",
            "records baseline transition directly to",
            "notes routine state update directly to",
        )

        for kind, seq, verbs, hdr_p, is_broken, is_alarm, chir in (
            ("park_alarmist_eq", seq_eq, alarm_verbs, hdr_alarm, 0, 1, 0),
            ("park_dry_eq", seq_eq, dry_verbs, hdr_dry, 0, 0, 0),
            ("park_alarmist_cyclic", seq_cyc, alarm_verbs, hdr_alarm, 1, 1, cyc_chir),
            ("park_dry_cyclic", seq_cyc, dry_verbs, hdr_dry, 1, 0, cyc_chir),
        ):
            ren = _render_trajectory(spec, ent, seq, verbs, hdr_p, f"PARK-{q_idx:02d}")
            parkinsons.append(
                {
                    "park_id": park_id,
                    "quad_id": q_idx,
                    "science": spec["science"],
                    "science_idx": sci_idx,
                    "kind": kind,
                    "is_broken_db": int(is_broken),
                    "is_alarmist": int(is_alarm),
                    "chirality": int(chir),
                    "text": ren["text"],
                    "step_end_chars": ren["step_end_chars"],
                    "state_sequence": ren["state_sequence"],
                    "word_count": len(ren["text"].split()),
                }
            )
            park_id += 1

    return trajectories, parkinsons


__all__ = [
    "GB1_WT_SEQ",
    "GB1_SITES_1IDX",
    "GB1_SITES_0IDX",
    "GB1_WT_RESIDUES",
    "GB1_VAL_ALLELES",
    "GB1_OPTIMA_ALLELES",
    "GB1_TRAIN_ALLELES_POOL",
    "BLOSUM62",
    "KD_HYDRO",
    "gb1_allele_split_for_site",
    "compute_protein_biochem_confounds",
    "TARGET_B_DOMAINS",
    "build_target_b_quartets",
    "build_target_b_hopf_sweep",
    "TARGET_C_SCIENCES",
    "build_target_c_trajectories",
]
