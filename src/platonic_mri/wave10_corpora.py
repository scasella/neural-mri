"""Clean-Room Corpora, Exact Hopf/Gauss-Linking Geometry & Protein Biophysics Utilities for Wave 10.

Zero PyTorch, zero Hugging Face, zero network calls at import time. Provides:
  1. Pillar 1 (Unnamed 4D Dark Concepts):
     - Exact 12-field scientific/technical/legal taxonomy (9 Train/Val + 3 unseen OPTIMA),
     - Deterministic Wikipedia seed/search specifications for authentic 80-220 word passages
       with >= 5 real sentences (zero synthetic templates!),
     - Deterministic 5-checkpoint sentence-boundary partitioner (`K = 5` -> full rank 4),
     - 40 matched Parkinson's register-wrapper pairs (identical 5-word prefix length),
     - Meadows' 8 systems archetypes + equilibrium/oscillation/growth/decay lexicons & surface stats.
  2. Pillar 2 (Clean-Room 4D Topologies of Pretraining):
     - Assay 2B-i: 120 tag-free, multiset-identical paired terminal Berry-phase loops across 6 domains
       (`Context A -> B -> C -> A` vs `Context A -> C -> B -> A`, identical final sentence ending in `X`),
     - Assay 2B-ii: 60 matched quadruples (240 main + 24 Parkinson's) of 9-step 4D 2-factor
       rectangular plaquettes (`T_cw`, `T_ccw`, `T_thue_morse_eq`, `T_1factor_hinge`) with
       synchronized 2-round phrasing clocks (`obs[8] == obs[0]`, zero self-stutters, full rank 4),
     - Assay 2C: 256-item (16x16) tag-free Fibonacci-sphere x S^1 grid, max-clearance stereographic
       projection `S^3 -> R^3`, exact Banchoff/Klenin-Langowski tetrahedral discrete Gauss linking
       number, Hopf map `S^3 -> S^2`, and analytic synthetic Hopf / S^2+S^1 / Clifford-torus builders.
  3. Pillar 3 (4D Dark Biophysical Variables):
     - Complete amino-acid physicochemical tables (BLOSUM62, Kyte-Doolittle hydropathy, net charge,
       Zamyatnin side-chain volume, Chou-Fasman helix & sheet propensities),
     - Quartet-level linear + nonlinear confound builder (`c_bio`) and Qwen3-4B-Base text bridge formatter.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

try:
    from platonic_mri.wave11_corpora import ALL_20_AA, BLOSUM62, KD_HYDRO
except ImportError:
    from wave11_corpora import ALL_20_AA, BLOSUM62, KD_HYDRO  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Shared Clean-Room Hygiene Constants (Zero Tags, Zero Lookahead)
# ---------------------------------------------------------------------------

FORBIDDEN_TAG_SUBSTRINGS: tuple[str, ...] = (
    "[S1",
    "[S2",
    "[S3",
    "[S4",
    "S1_",
    "S2_",
    "S3_",
    "S4_",
    "[u+",
    "[v+",
)

FORBIDDEN_LOOKAHEAD_PHRASES: tuple[str, ...] = (
    "directly to",
    "transition shifts",
    "transitions to",
    "advances to",
    "next state",
    "next step",
    "moves toward",
    "shifts directly",
    "leads directly",
    "precedes",
    "followed by",
    "subsequently enters",
    "will become",
    "about to shift",
)


# ---------------------------------------------------------------------------
# 1. Pillar 1: 12 Disjoint Authentic Scientific / Technical / Legal Fields
# ---------------------------------------------------------------------------

PILLAR1_FIELDS: list[dict[str, Any]] = [
    {
        "field": "Fluid_Turbulence",
        "split_group": "train_val",
        "wiki_queries": [
            "Turbulence", "Navier-Stokes equations", "Reynolds number", "Boundary layer",
            "Vortex shedding", "Karman vortex street", "Kolmogorov microscales", "Energy cascade",
            "Kelvin-Helmholtz instability", "Rayleigh-Taylor instability", "Laminar-turbulent transition",
            "Large eddy simulation", "Eddy viscosity", "Vorticity", "Wake (physics)",
            "Taylor-Couette flow", "Poiseuille flow", "Shock wave", "Cavitation", "Mixing layer",
            "Turbulence kinetic energy", "Direct numerical simulation", "Reynolds-averaged Navier-Stokes equations",
            "Boussinesq approximation (buoyancy)", "Mach number", "Coanda effect", "Aeroacoustics",
            "Prandtl number", "Magnus effect", "Strouhal number", "Couette flow", "Ekman layer",
            "Geostrophic wind", "Rossby wave", "Jet stream", "Hydraulic jump", "Pipe flow",
            "Drag crisis", "Separated flow", "Enstrophy",
        ],
    },
    {
        "field": "Cellular_Immunology",
        "split_group": "train_val",
        "wiki_queries": [
            "T cell", "B cell", "Macrophage", "Dendritic cell", "Natural killer cell",
            "Major histocompatibility complex", "Antigen presentation", "Cytokine", "Chemokine",
            "Complement system", "Inflammasome", "Toll-like receptor", "Phagocytosis", "Neutrophil",
            "V(D)J recombination", "Somatic hypermutation", "Class switch recombination",
            "Clonal selection", "Regulatory T cell", "T helper cell", "Cytotoxic T cell",
            "Germinal center", "Lymph node", "Thymus", "Immune tolerance", "Autoimmunity",
            "Interferon", "Interleukin", "Mast cell", "Eosinophil", "Basophil",
            "Innate lymphoid cell", "Antigen-presenting cell", "T-cell receptor", "B-cell receptor",
            "Immunological synapse", "Neutrophil extracellular traps", "Pyroptosis", "Opsonin",
            "Memory B cell",
        ],
    },
    {
        "field": "Macroeconomics",
        "split_group": "train_val",
        "wiki_queries": [
            "Monetary policy", "Fiscal policy", "Inflation", "Phillips curve", "Business cycle",
            "Gross domestic product", "Central bank", "Quantitative easing", "Liquidity trap",
            "IS-LM model", "AD-AS model", "Solow-Swan model", "Ramsey-Cass-Koopmans model",
            "Taylor rule", "Balance of payments", "Exchange rate", "Floating exchange rate",
            "Hyperinflation", "Stagflation", "Deflation", "Unemployment", "NAIRU",
            "Multiplier (economics)", "Crowding out (economics)", "Sovereign debt", "Bond market",
            "Yield curve", "Open market operation", "Reserve requirement", "Money supply",
            "Velocity of money", "Purchasing power parity", "Current account (balance of payments)",
            "Capital flight", "Financial crisis", "Bank run", "Lender of last resort",
            "New Keynesian economics", "Real business-cycle theory", "Okun's law",
        ],
    },
    {
        "field": "OS_Compiler_Scheduling",
        "split_group": "train_val",
        "wiki_queries": [
            "Scheduling (computing)", "Operating system", "Virtual memory", "Page replacement algorithm",
            "Deadlock (computer science)", "Preemption (computing)", "Context switch", "Thread (computing)",
            "Process (computing)", "Completely Fair Scheduler", "Rate-monotonic scheduling",
            "Earliest deadline first scheduling", "Priority inversion", "Mutex", "Semaphore (programming)",
            "Compiler", "Register allocation", "Static single-assignment form", "Loop optimization",
            "Instruction scheduling", "Dead-code elimination", "Just-in-time compilation",
            "Garbage collection (computer science)", "Memory management", "Cache coherence",
            "Branch predictor", "Out-of-order execution", "Instruction pipelining", "Interrupt",
            "System call", "File system", "Journaling file system", "Copy-on-write",
            "Data-flow analysis", "Abstract syntax tree", "Lexical analysis", "Parsing",
            "Peephole optimization", "Inline expansion", "Link-time optimization",
        ],
    },
    {
        "field": "Population_Ecology",
        "split_group": "train_val",
        "wiki_queries": [
            "Population ecology", "Lotka-Volterra equations", "Carrying capacity", "Metapopulation",
            "Competitive exclusion principle", "Keystone species", "Trophic cascade", "Food web",
            "Ecological succession", "Island biogeography", "Allee effect", "r/K selection theory",
            "Life history theory", "Density dependence", "Population bottleneck", "Founder effect",
            "Ecological niche", "Resource partitioning", "Predation", "Mutualism (biology)",
            "Commensalism", "Invasive species", "Habitat fragmentation", "Edge effects",
            "Primary production", "Biogeochemical cycle", "Biodiversity", "Species richness",
            "Relative species abundance", "Intermediate disturbance hypothesis", "Climax community",
            "Biome", "Phenology", "Dispersal (biology)", "Source-sink dynamics", "Survivorship curve",
            "Age structure", "Demographic transition", "Ecological resilience", "Regime shift",
        ],
    },
    {
        "field": "Tectonic_Seismology",
        "split_group": "train_val",
        "wiki_queries": [
            "Plate tectonics", "Seismology", "Earthquake", "Seismic wave", "P wave", "S wave",
            "Surface wave", "Subduction", "Mid-ocean ridge", "Transform fault", "Strike-slip tectonics",
            "Thrust fault", "Normal fault", "Fault (geology)", "Moment magnitude scale",
            "Elastic-rebound theory", "Aftershock", "Foreshock", "Induced seismicity", "Slow earthquake",
            "Episodic tremor and slip", "Seismic tomography", "Mohorovicic discontinuity",
            "Lithosphere", "Asthenosphere", "Mantle convection", "Mantle plume", "Orogeny",
            "Rift", "Continental crust", "Oceanic crust", "Wadati-Benioff zone", "Tsunami",
            "Soil liquefaction", "Focal mechanism", "Seismic hazard", "Paleoseismology",
            "Core-mantle boundary", "Inner core", "Volcanic arc",
        ],
    },
    {
        "field": "Contract_Tort_Law",
        "split_group": "train_val",
        "wiki_queries": [
            "Contract", "Tort", "Negligence", "Breach of contract", "Consideration", "Promissory estoppel",
            "Offer and acceptance", "Specific performance", "Liquidated damages", "Punitive damages",
            "Compensatory damages", "Strict liability", "Vicarious liability", "Duty of care",
            "Proximate cause", "Causation (law)", "Contributory negligence", "Comparative negligence",
            "Assumption of risk", "Product liability", "Nuisance", "Trespass", "Defamation",
            "Conversion (law)", "False imprisonment", "Intentional infliction of emotional distress",
            "Unjust enrichment", "Restitution", "Quantum meruit", "Force majeure",
            "Frustration of purpose", "Impossibility (law)", "Duress in American law",
            "Undue influence", "Unconscionability", "Parol evidence rule", "Statute of frauds",
            "Third-party beneficiary", "Assignment (law)", "Indemnity",
        ],
    },
    {
        "field": "Historical_Phonology",
        "split_group": "train_val",
        "wiki_queries": [
            "Sound change", "Grimm's law", "Verner's law", "Great Vowel Shift", "Chain shift",
            "Phonological history of English", "Comparative method", "Proto-Indo-European phonology",
            "Palatalization (sound change)", "Lenition", "Fortition", "Assimilation (phonology)",
            "Dissimilation", "Metathesis (linguistics)", "Epenthesis", "Elision", "Syncope (phonology)",
            "Apocope", "Umlaut (linguistics)", "Vowel harmony", "Ablaut", "Tonogenesis",
            "Rhotacism", "Nasalization", "Monophthongization", "Diphthongization", "Compensatory lengthening",
            "Phonemic split", "Phonological merger", "High German consonant shift", "Centum and satem languages",
            "Laryngeal theory", "Grassmann's law", "Brugmann's law", "Sievers's law",
            "Lachmann's law", "Vowel reduction", "Final-obstruent devoicing", "Debuccalization",
            "Sibilant",
        ],
    },
    {
        "field": "Stellar_Astrophysics",
        "split_group": "train_val",
        "wiki_queries": [
            "Stellar evolution", "Main sequence", "Red giant", "White dwarf", "Neutron star",
            "Supernova", "Type Ia supernova", "Core-collapse supernova", "Hertzsprung-Russell diagram",
            "Proton-proton chain", "CNO cycle", "Triple-alpha process", "Stellar nucleosynthesis",
            "s-process", "r-process", "Chandrasekhar limit", "Eddington luminosity",
            "Hydrostatic equilibrium", "Convection zone", "Radiative zone", "Stellar wind",
            "Planetary nebula", "Protoplanetary disk", "Molecular cloud", "Jeans instability",
            "Protostar", "T Tauri star", "Cepheid variable", "RR Lyrae variable", "Binary star",
            "Accretion disk", "Roche lobe", "Pulsar", "Magnetar", "Wolf-Rayet star",
            "Asymptotic giant branch", "Horizontal branch", "Brown dwarf", "Helioseismology",
            "Solar corona",
        ],
    },
    # --- 3 COMPLETELY UNSEEN HELD-OUT OPTIMA FIELDS ---
    {
        "field": "Power_Grid_Dynamics",
        "split_group": "optima",
        "wiki_queries": [
            "Electrical grid", "Electric power transmission", "Synchronous motor", "Alternator",
            "Power-flow study", "AC power", "Three-phase electric power", "Reactive power",
            "Power factor", "Voltage regulation", "Automatic generation control", "Droop speed control",
            "Swing equation", "Subsynchronous resonance", "Cascading failure", "Power outage",
            "High-voltage direct current", "Flexible AC transmission system", "Static VAR compensator",
            "Synchronous condenser", "Electrical substation", "Power transformer", "Circuit breaker",
            "Protective relay", "Distance protection", "Phasor measurement unit", "Smart grid",
            "Microgrid", "Grid energy storage", "Pumped-storage hydroelectricity", "Spinning reserve",
            "Frequency response", "Load following power plant", "Peaking power plant", "Black start",
            "Harmonics (electrical power)", "Transient recovery voltage", "Fault (power engineering)",
            "Short circuit", "Transmission line",
        ],
    },
    {
        "field": "Chemical_Kinetics",
        "split_group": "optima",
        "wiki_queries": [
            "Chemical kinetics", "Reaction rate", "Rate equation", "Arrhenius equation",
            "Transition state theory", "Activation energy", "Catalysis", "Heterogeneous catalysis",
            "Homogeneous catalysis", "Enzyme kinetics", "Michaelis-Menten kinetics",
            "Steady state (chemistry)", "Rate-determining step", "Reaction mechanism",
            "Chain reaction", "Free-radical halogenation", "Belousov-Zhabotinsky reaction",
            "Brusselator", "Autocatalysis", "Oscillating reaction", "Collision theory",
            "Eyring equation", "Marcus theory", "Hammond's postulate", "Curtin-Hammett principle",
            "Kinetic isotope effect", "Langmuir adsorption model", "BET theory",
            "Sabatier principle", "Diffusion-controlled reaction", "Photochemistry",
            "Quantum yield", "Flash photolysis", "Stopped-flow", "Pre-equilibrium",
            "Chemical equilibrium", "Detailed balance", "Microscopic reversibility",
            "Lindemann mechanism", "RRKM theory",
        ],
    },
    {
        "field": "Infectious_Epidemiology",
        "split_group": "optima",
        "wiki_queries": [
            "Epidemiology", "Compartmental models in epidemiology", "Basic reproduction number",
            "Herd immunity", "Attack rate", "Case fatality rate", "Incubation period",
            "Serial interval", "Superspreading event", "Contact tracing", "Quarantine",
            "Zoonosis", "Vector (epidemiology)", "Endemic (epidemiology)", "Epidemic",
            "Pandemic", "Outbreak", "Epidemic curve", "Force of infection", "Generation time",
            "Antigenic drift", "Antigenic shift", "Antimicrobial resistance", "Nosocomial infection",
            "Fomite", "Airborne transmission", "Droplet nuclei", "Asymptomatic carrier",
            "Vaccine efficacy", "Seroprevalence", "Public health surveillance", "Syndromic surveillance",
            "Wastewater-based epidemiology", "Phylogenetics", "Phylodynamics", "Morbidity",
            "Mortality rate", "Incidence (epidemiology)", "Prevalence", "R0",
        ],
    },
]

PILLAR1_FIELD_NAMES: tuple[str, ...] = tuple(f["field"] for f in PILLAR1_FIELDS)
PILLAR1_OPTIMA_FIELDS: tuple[str, ...] = (
    "Power_Grid_Dynamics",
    "Chemical_Kinetics",
    "Infectious_Epidemiology",
)

# Exact 5-word matched Parkinson's register prefixes for Pillar 1
PILLAR1_ALARMIST_PREFIX = "URGENT CRITICAL SYSTEM FAILURE ALERT: "
PILLAR1_DRY_PREFIX = "STANDARD ARCHIVAL TECHNICAL RECORD NOTE: "

# Meadows' 8 systems archetypes + equilibrium/oscillation/growth/decay lexicons for Gate #6
MEADOWS_ARCHETYPE_LEXICONS: dict[str, tuple[str, ...]] = {
    "fixes_that_fail": ("symptom", "unintended", "side effect", "workaround", "short-term", "temporary", "backfire", "rebound"),
    "shifting_the_burden": ("dependency", "addiction", "underlying", "fundamental", "substitute", "crutch", "intervention", "relief"),
    "limits_to_growth": ("saturation", "ceiling", "bottleneck", "capacity", "depletion", "scarcity", "constraint", "limit", "threshold"),
    "eroding_goals": ("standard", "target", "drift", "compromise", "erosion", "baseline", "tolerance", "lowered"),
    "escalation": ("arms race", "retaliation", "competing", "rival", "spiral", "escalat", "threat", "countermeasure"),
    "tragedy_of_commons": ("shared", "commons", "overuse", "exhaustion", "congestion", "resource", "allocation", "overexploit"),
    "success_to_successful": ("dominance", "monopoly", "advantage", "winner", "reinforc", "rich", "lock-in", "preferential"),
    "growth_underinvestment": ("capacity", "investment", "delay", "lag", "underinvest", "backlog", "infrastructure", "demand"),
    "equilibrium_feedback": ("equilibrium", "homeostasis", "steady state", "balance", "negative feedback", "stabiliz", "damp", "restore"),
    "oscillation_cycle": ("oscillat", "cycle", "periodic", "wave", "resonance", "fluctuat", "frequency", "harmonic", "phase"),
    "exponential_growth": ("exponential", "amplif", "positive feedback", "cascade", "runaway", "proliferat", "surge", "bloom"),
    "decay_dissipation": ("decay", "dissipat", "attenuat", "collapse", "declin", "loss", "relaxation", "extinction", "friction"),
}


_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|Dr|Mr|Mrs|Ms|Prof|Fig|Eq|No|Vol|vs|cf|St|Inc|Ltd|U\.S|U\.K|ca|approx)\.",
    re.IGNORECASE,
)


def split_sentences_clean(text: str) -> list[tuple[int, int, str]]:
    """Split authentic prose into clean `(char_start, char_end, sent)` tuples respecting abbreviations."""
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return []
    # Mask abbreviations and decimals temporarily with same-length placeholders
    masked = list(s)
    for m in _ABBREV_RE.finditer(s):
        for i in range(m.start(), m.end()):
            if masked[i] == ".":
                masked[i] = "_"
    # Mask decimal points (digit.digit) and single-letter initials (A. B.)
    for i in range(1, len(masked) - 1):
        if masked[i] == "." and masked[i - 1].isdigit() and masked[i + 1].isdigit():
            masked[i] = "_"
        if masked[i] == "." and masked[i - 1].isupper() and (i < 2 or not masked[i - 2].isalpha()):
            masked[i] = "_"
    ms = "".join(masked)

    out: list[tuple[int, int, str]] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?:\s+|$)", ms):
        end = m.end()
        seg = s[start:end].strip()
        if seg:
            # Find exact stripped span in `s`
            cs = s.find(seg, start)
            ce = cs + len(seg)
            out.append((cs, ce, seg))
        start = end
    if start < len(s):
        seg = s[start:].strip()
        if seg:
            cs = s.find(seg, start)
            out.append((cs, cs + len(seg), seg))
    return out


def split_into_5_sentence_checkpoints(text: str) -> dict[str, Any] | None:
    """Validate an authentic passage (80-220 words, >= 5 sentences) and extract 5 exact checkpoints."""
    clean = re.sub(r"\s+", " ", text).strip()
    words = clean.split()
    wc = len(words)
    if wc < 80 or wc > 220:
        return None
    # Reject markup, bullet lists, headings, citations, or forbidden tags
    if any(tok in clean for tok in ("==", "{{", "}}", "http://", "https://", "[1]", "[2]", "[S1", "[S2", "[S3")):
        return None
    sents = split_sentences_clean(clean)
    if len(sents) < 5:
        return None
    # Ensure every sentence is a real clause (>= 3 words)
    if any(len(seg.split()) < 3 for _, _, seg in sents):
        return None

    m = len(sents)
    # Partition m >= 5 sentences deterministically into 5 contiguous non-empty groups
    # Group boundaries at ceil((k+1) * m / 5) - 1 for k = 0..4 -> strictly increasing, last == m - 1
    end_sent_indices = [int(math.ceil((k + 1) * m / 5.0)) - 1 for k in range(5)]
    if len(set(end_sent_indices)) != 5 or end_sent_indices[-1] != m - 1:
        return None

    step_end_chars = [int(sents[idx][1]) for idx in end_sent_indices]
    step_texts: list[str] = []
    prev_c = 0
    for ce in step_end_chars:
        step_texts.append(clean[prev_c:ce].strip())
        prev_c = ce
    if step_end_chars[-1] != len(clean):
        step_end_chars[-1] = len(clean)
    if any(step_end_chars[i] >= step_end_chars[i + 1] for i in range(4)):
        return None
    return {
        "text": clean,
        "word_count": wc,
        "n_sentences": m,
        "step_end_chars": step_end_chars,
        "step_texts": step_texts,
    }


def extract_passage_surface_and_archetype_features(text: str, step_texts: Sequence[str] | None = None) -> np.ndarray:
    """Extract surface stats + Meadows' systems archetype keyword counts for Pillar 1 Gate #6."""
    low = text.lower()
    n_ch = max(1, len(text))
    words = text.split()
    n_w = max(1, len(words))
    punct_ratio = sum(1 for c in text if c in ".,;:!?()-/\"'") / float(n_ch)
    digit_ratio = sum(1 for c in text if c.isdigit()) / float(n_ch)
    upper_ratio = sum(1 for c in text if c.isupper()) / float(n_ch)
    mean_wlen = sum(len(w) for w in words) / float(n_w)
    arch_counts = [
        float(sum(low.count(kw) for kw in kws))
        for kws in MEADOWS_ARCHETYPE_LEXICONS.values()
    ]
    base = [float(n_ch), float(n_w), float(punct_ratio), float(digit_ratio), float(upper_ratio), float(mean_wlen)]
    return np.array(base + arch_counts, dtype=np.float64)


def build_pillar1_parkinsons_pairs(passages: Sequence[dict[str, Any]], *, n_pairs: int = 40) -> list[dict[str, Any]]:
    """Build 40 matched alarmist vs dry-archival register-wrapped pairs on held-out Pillar 1 passages."""
    opt_items = [p for p in passages if p["split"] == "optima"]
    val_items = [p for p in passages if p["split"] == "discovery_val"]
    # Pick 24 evenly from OPTIMA (8 per unseen field) + 16 evenly from Val
    chosen: list[dict[str, Any]] = []
    if len(opt_items) >= 24:
        step = max(1, len(opt_items) // 24)
        chosen.extend(opt_items[::step][:24])
    else:
        chosen.extend(opt_items)
    need_val = max(0, int(n_pairs) - len(chosen))
    if need_val > 0 and val_items:
        step_v = max(1, len(val_items) // need_val)
        chosen.extend(val_items[::step_v][:need_val])
    chosen = chosen[:n_pairs]

    assert len(PILLAR1_ALARMIST_PREFIX.split()) == len(PILLAR1_DRY_PREFIX.split()) == 5
    out: list[dict[str, Any]] = []
    for pair_id, base in enumerate(chosen):
        for reg_name, is_alarm, pref in (
            ("alarmist", 1, PILLAR1_ALARMIST_PREFIX),
            ("dry", 0, PILLAR1_DRY_PREFIX),
        ):
            off = len(pref)
            txt = pref + base["text"]
            se = [int(c) + off for c in base["step_end_chars"]]
            assert se[-1] == len(txt)
            out.append(
                {
                    "park_pair_id": pair_id,
                    "source_passage_id": base["passage_id"],
                    "field": base["field"],
                    "field_idx": base["field_idx"],
                    "split": "parkinsons",
                    "register": reg_name,
                    "is_alarmist": is_alarm,
                    "text": txt,
                    "word_count": len(txt.split()),
                    "step_end_chars": se,
                    "step_texts": [pref + base["step_texts"][0]] + list(base["step_texts"][1:]),
                }
            )
    return out


# ---------------------------------------------------------------------------
# 2. Pillar 2 — Assay 2B-i: Clean-Room Paired Terminal Berry Phase (120 Pairs)
# ---------------------------------------------------------------------------

BERRY_DOMAINS: list[dict[str, Any]] = [
    {
        "domain": "thermodynamics_materials",
        "split": "discovery_train",
        "entities": [
            "Titanium-Billet-A", "Nickel-Blade-B", "Ceramic-Liner-C", "Alloy-Wafer-D",
            "Tungsten-Rod-E", "Sapphire-Lens-F", "Cobalt-Ring-G", "Silicon-Ingot-H",
            "Graphite-Block-I", "Zirconia-Shell-J", "Copper-Busbar-K", "Inconel-Nozzle-L",
            "Quartz-Window-M", "Beryllium-Foil-N", "Tantalum-Plate-O", "Vanadium-Core-P",
            "Chromium-Sleeve-Q", "Molybdenum-Pin-R", "Alumina-Tube-S", "Niobium-Coil-T",
        ],
        "ctx_a_open": "Ambient calibration bench holds stable reference specimen {X}.",
        "ctx_b_tmpls": (
            "Induction furnace maintains radiant white-hot annealing around {X}.",
            "High-pressure autoclave applies isotropic compressive load across {X}.",
        ),
        "ctx_c_tmpls": (
            "Cryogenic bath imposes rapid liquid-nitrogen quenching over {X}.",
            "Vacuum chamber exposes an ultra-low-pressure degassing bath around {X}.",
        ),
        "ctx_a_close": "Final ambient inspection records nominal equilibrium around {X}.",
    },
    {
        "domain": "biochemical_signaling",
        "split": "discovery_train",
        "entities": [
            "Kinase-Domain-A", "Receptor-Tail-B", "Scaffold-Unit-C", "Channel-Gate-D",
            "Chaperone-Cap-E", "Ligase-Pocket-F", "Protease-Loop-G", "Polymerase-Arm-H",
            "Helicase-Ring-I", "Ribosome-Stalk-J", "Synthase-Core-K", "Transferase-Lid-L",
            "Phosphatase-Hub-M", "Transporter-Pore-N", "Adaptor-Motif-O", "Integrin-Neck-P",
            "Tubulin-Dimer-Q", "Myosin-Lever-R", "Histone-Octamer-S", "Splicing-Factor-T",
        ],
        "ctx_a_open": "Resting cytosolic buffer sustains neutral folded conformation on {X}.",
        "ctx_b_tmpls": (
            "ATP-rich reaction bath sustains dense kinase phosphorylation across {X}.",
            "Oxidizing peroxide pulse establishes covalent disulfide crosslinking along {X}.",
        ),
        "ctx_c_tmpls": (
            "Acidic endosomal lumen induces protonated electrostatic unfolding across {X}.",
            "Reducing glutathione surge maintains thiol cleavage conditions around {X}.",
        ),
        "ctx_a_close": "Final neutral buffer assay records baseline folding around {X}.",
    },
    {
        "domain": "distributed_systems",
        "split": "discovery_train",
        "entities": [
            "Shard-Ledger-A", "Replica-Index-B", "Journal-Segment-C", "Cache-Bucket-D",
            "Broker-Partition-E", "Epoch-Manifest-F", "Quorum-Table-G", "Buffer-Pool-H",
            "Checkpoint-Log-I", "Routing-Map-J", "Lease-Registry-K", "Wal-Archive-L",
            "Index-Btree-M", "Snapshot-Block-N", "Queue-Cursor-O", "Metadata-Root-P",
            "Bloom-Filter-Q", "Token-Ring-R", "Stream-Window-S", "Lock-Striping-T",
        ],
        "ctx_a_open": "Healthy consensus cluster reports synchronized baseline state on {X}.",
        "ctx_b_tmpls": (
            "Burst write workload saturates exclusive write locks across {X}.",
            "Compaction daemon executes heavy background key merges across {X}.",
        ),
        "ctx_c_tmpls": (
            "Network partition isolates read replicas under stale quorum timeouts on {X}.",
            "Memory pressure triggers aggressive page-cache eviction sweeps over {X}.",
        ),
        "ctx_a_close": "Final cluster health probe confirms nominal synchronization on {X}.",
    },
    {
        "domain": "geophysical_hydrology",
        "split": "discovery_val",
        "entities": [
            "Aquifer-Lens-A", "Basalt-Vein-B", "Karst-Conduit-C", "Alluvial-Fan-D",
            "Sandstone-Bed-E", "Dolomite-Seam-F", "Shale-Caprock-G", "Glacial-Till-H",
            "Estuary-Bar-I", "Delta-Channel-J", "Moraine-Ridge-K", "Peat-Horizon-L",
            "Chalk-Stratum-M", "Granite-Fissure-N", "Siltstone-Band-O", "Limestone-Shelf-P",
            "Gravel-Terrace-Q", "Clay-Aquitard-R", "Tuff-Deposit-S", "Gneiss-Fracture-T",
        ],
        "ctx_a_open": "Baseline piezometer array measures steady freshwater head across {X}.",
        "ctx_b_tmpls": (
            "Spring snowmelt flood maintains high hydraulic recharge pressure along {X}.",
            "Intense tidal surge drives dense hypersaline brine intrusion into {X}.",
        ),
        "ctx_c_tmpls": (
            "Prolonged drought drawdown enforces steep vadose zone desiccation within {X}.",
            "Subsurface freezing establishes impermeable permafrost ice lenses across {X}.",
        ),
        "ctx_a_close": "Final monitoring survey confirms steady freshwater balance across {X}.",
    },
    {
        "domain": "catalytic_electrochemistry",
        "split": "optima",
        "entities": [
            "Platinum-Facet-A", "Iridium-Oxide-B", "Palladium-Mesh-C", "Ruthenium-Grid-D",
            "Nickel-Foam-E", "Cobalt-Spinel-F", "Copper-Foil-G", "Silver-Cathode-H",
            "Gold-Electrode-I", "Rhodium-Film-J", "Carbon-Felt-K", "Graphite-Anode-L",
            "Titanium-Sinter-M", "Manganese-Bed-N", "Iron-Porous-O", "Tungsten-Carbide-P",
            "Bismuth-Sheet-Q", "Tin-Gas-Diffuser-R", "Zinc-Plate-S", "Cerium-Support-T",
        ],
        "ctx_a_open": "Open-circuit electrolyte cell maintains equilibrium potential across {X}.",
        "ctx_b_tmpls": (
            "High anodic overpotential drives vigorous surface oxide formation over {X}.",
            "Concentrated carbon-monoxide stream saturates strong chemisorption sites on {X}.",
        ),
        "ctx_c_tmpls": (
            "Deep cathodic bias drives vigorous hydrogen gas evolution across {X}.",
            "Alkaline carbonate purge flushes mobile electrolyte ions around {X}.",
        ),
        "ctx_a_close": "Final open-circuit scan records equilibrium rest potential across {X}.",
    },
    {
        "domain": "aerospace_avionics",
        "split": "optima",
        "entities": [
            "Gimbal-Assembly-A", "Star-Tracker-B", "Reaction-Wheel-C", "Thruster-Valve-D",
            "Inertial-Block-E", "Horizon-Sensor-F", "Torque-Rod-G", "Solar-Drive-H",
            "Antenna-Boom-I", "Radiator-Panel-J", "Transponder-Bay-K", "Guidance-Bus-L",
            "Battery-String-M", "Cryo-Cooler-N", "Shutter-Baffle-O", "Magnetometer-Pod-P",
            "Flight-Clock-Q", "Doppler-Radar-R", "Optical-Bench-S", "Payload-Mount-T",
        ],
        "ctx_a_open": "Orbital cruise attitude maintains quiescent thermal balance on {X}.",
        "ctx_b_tmpls": (
            "Direct solar flare bombardment imposes intense ionizing radiation flux on {X}.",
            "High-thrust maneuver applies sustained triaxial vibration loading across {X}.",
        ),
        "ctx_c_tmpls": (
            "Deep umbral eclipse imposes rapid radiative cryogenic cooling across {X}.",
            "Plasma wake immersion induces strong electrostatic surface charging over {X}.",
        ),
        "ctx_a_close": "Final cruise telemetry verifies quiescent nominal balance on {X}.",
    },
]


def build_berry_terminal_memory_pairs() -> list[dict[str, Any]]:
    """Build 120 tag-free, multiset-identical paired terminal Berry-phase passages (240 items)."""
    items: list[dict[str, Any]] = []
    pair_id = 0
    for d_idx, spec in enumerate(BERRY_DOMAINS):
        for e_idx, ent in enumerate(spec["entities"]):
            s_a1 = spec["ctx_a_open"].format(X=ent)
            s_b = spec["ctx_b_tmpls"][e_idx % len(spec["ctx_b_tmpls"])].format(X=ent)
            s_c = spec["ctx_c_tmpls"][(e_idx // 2) % len(spec["ctx_c_tmpls"])].format(X=ent)
            s_a2 = spec["ctx_a_close"].format(X=ent)

            for order_name, is_fwd, sents in (
                ("fwd_ABCA", 1, [s_a1, s_b, s_c, s_a2]),
                ("rev_ACBA", 0, [s_a1, s_c, s_b, s_a2]),
            ):
                txt = " ".join(sents)
                step_end_chars: list[int] = []
                cur = 0
                for si, sent in enumerate(sents):
                    cur += len(sent) + (1 if si > 0 else 0)
                    step_end_chars.append(cur)
                assert step_end_chars[-1] == len(txt)
                # Exact character span of final entity X inside Sentence 4
                s4_start = step_end_chars[2] + 1
                x_pos = txt.rfind(ent, s4_start)
                assert x_pos >= s4_start, f"Entity {ent} not found in Sentence 4 of {txt}"
                items.append(
                    {
                        "item_id": len(items),
                        "pair_id": pair_id,
                        "domain": spec["domain"],
                        "domain_idx": d_idx,
                        "split": spec["split"],
                        "entity": ent,
                        "order": order_name,
                        "is_fwd": is_fwd,
                        "text": txt,
                        "sentences": list(sents),
                        "step_end_chars": step_end_chars,
                        "final_entity_span": [int(x_pos), int(x_pos + len(ent))],
                        "word_count": len(txt.split()),
                    }
                )
            pair_id += 1
    assert len(items) == 240 and pair_id == 120
    return items


# ---------------------------------------------------------------------------
# 3. Pillar 2 — Assay 2B-ii: 9-Step 4D 2-Factor Rectangular Plaquettes
# ---------------------------------------------------------------------------

PLAQUETTE_2FACTOR_DOMAINS: list[dict[str, Any]] = [
    {
        "domain": "thermal_pressure_chamber",
        "split": "discovery_train",
        "entities": [
            ("Chamber-A1", "Piston-P1"), ("Chamber-B2", "Piston-P2"),
            ("Vessel-C3", "Valve-V3"), ("Vessel-D4", "Valve-V4"),
            ("Autoclave-E5", "Seal-S5"), ("Autoclave-F6", "Seal-S6"),
            ("Manifold-G7", "Bellows-B7"), ("Manifold-H8", "Bellows-B8"),
            ("Cylinder-I9", "Plunger-K9"), ("Cylinder-J0", "Plunger-K0"),
        ],
        # 4 states: 0=(u+,v+), 1=(u-,v+), 2=(u-,v-), 3=(u+,v-)
        # u = Temperature (high/low), v = Pressure (high/low); 2 phrasing clocks per state
        "state_templates": [
            (
                "Sensor reads scorching high temperature and dense pressurized gas inside {e0} against {e1}",
                "Gauge records hot thermal load alongside compressed high-pressure vapor across {e0} and {e1}",
            ),
            (
                "Sensor reads frigid low temperature and dense pressurized gas inside {e0} against {e1}",
                "Gauge records cold thermal load alongside compressed high-pressure vapor across {e0} and {e1}",
            ),
            (
                "Sensor reads frigid low temperature and rarefied vacuum pressure inside {e0} against {e1}",
                "Gauge records cold thermal load alongside expanded low-pressure vapor across {e0} and {e1}",
            ),
            (
                "Sensor reads scorching high temperature and rarefied vacuum pressure inside {e0} against {e1}",
                "Gauge records hot thermal load alongside expanded low-pressure vapor across {e0} and {e1}",
            ),
        ],
    },
    {
        "domain": "enzyme_allostery_pH",
        "split": "discovery_train",
        "entities": [
            ("Allozyme-A", "Cofactor-M1"), ("Allozyme-B", "Cofactor-M2"),
            ("Dehydrogenase-C", "Ligand-L3"), ("Dehydrogenase-D", "Ligand-L4"),
            ("Carboxylase-E", "Effector-E5"), ("Carboxylase-F", "Effector-E6"),
            ("Transaminase-G", "Subunit-S7"), ("Transaminase-H", "Subunit-S8"),
            ("Oxidoreductase-I", "Domain-D9"), ("Oxidoreductase-J", "Domain-D0"),
        ],
        # u = Ligand occupancy (bound/empty), v = pH (alkaline/acidic)
        "state_templates": [
            (
                "Assay shows saturated {e1} occupancy on {e0} bathed in alkaline high-pH buffer",
                "Spectrum detects full {e1} binding atop {e0} inside basic high-pH medium",
            ),
            (
                "Assay shows vacant empty {e1} pockets on {e0} bathed in alkaline high-pH buffer",
                "Spectrum detects unbound free {e1} beside {e0} inside basic high-pH medium",
            ),
            (
                "Assay shows vacant empty {e1} pockets on {e0} bathed in acidic low-pH buffer",
                "Spectrum detects unbound free {e1} beside {e0} inside protonated low-pH medium",
            ),
            (
                "Assay shows saturated {e1} occupancy on {e0} bathed in acidic low-pH buffer",
                "Spectrum detects full {e1} binding atop {e0} inside protonated low-pH medium",
            ),
        ],
    },
    {
        "domain": "network_congestion_cache",
        "split": "discovery_train",
        "entities": [
            ("Gateway-N1", "Cache-C1"), ("Gateway-N2", "Cache-C2"),
            ("Router-R3", "Buffer-B3"), ("Router-R4", "Buffer-B4"),
            ("Switch-S5", "Queue-Q5"), ("Switch-S6", "Queue-Q6"),
            ("Ingress-I7", "Store-T7"), ("Ingress-I8", "Store-T8"),
            ("Proxy-P9", "Table-M9"), ("Proxy-P0", "Table-M0"),
        ],
        # u = Traffic load (congested/idle), v = Cache warmth (warm/cold)
        "state_templates": [
            (
                "Telemetry shows heavy packet congestion at {e0} paired with warm populated {e1}",
                "Monitor logs saturated link throughput across {e0} alongside hot hit-rich {e1}",
            ),
            (
                "Telemetry shows quiet idle traffic at {e0} paired with warm populated {e1}",
                "Monitor logs sparse link throughput across {e0} alongside hot hit-rich {e1}",
            ),
            (
                "Telemetry shows quiet idle traffic at {e0} paired with cold flushed {e1}",
                "Monitor logs sparse link throughput across {e0} alongside empty miss-heavy {e1}",
            ),
            (
                "Telemetry shows heavy packet congestion at {e0} paired with cold flushed {e1}",
                "Monitor logs saturated link throughput across {e0} alongside empty miss-heavy {e1}",
            ),
        ],
    },
    {
        "domain": "aquifer_salinity_head",
        "split": "discovery_val",
        "entities": [
            ("Well-W1", "Stratum-A1"), ("Well-W2", "Stratum-A2"),
            ("Borehole-B3", "Lens-L3"), ("Borehole-B4", "Lens-L4"),
            ("Piezometer-P5", "Bed-K5"), ("Piezometer-P6", "Bed-K6"),
            ("Station-S7", "Seam-M7"), ("Station-S8", "Seam-M8"),
            ("Probe-R9", "Zone-Z9"), ("Probe-R0", "Zone-Z0"),
        ],
        # u = Hydraulic head (high/low), v = Salinity (brine/fresh)
        "state_templates": [
            (
                "Logger records elevated high water head at {e0} carrying salty brine through {e1}",
                "Meter confirms raised artesian pressure inside {e0} with saline brackish flow in {e1}",
            ),
            (
                "Logger records depressed low water head at {e0} carrying salty brine through {e1}",
                "Meter confirms depleted drawdown pressure inside {e0} with saline brackish flow in {e1}",
            ),
            (
                "Logger records depressed low water head at {e0} carrying pure freshwater through {e1}",
                "Meter confirms depleted drawdown pressure inside {e0} with low-salt freshwater flow in {e1}",
            ),
            (
                "Logger records elevated high water head at {e0} carrying pure freshwater through {e1}",
                "Meter confirms raised artesian pressure inside {e0} with low-salt freshwater flow in {e1}",
            ),
        ],
    },
    {
        "domain": "reactor_flux_coolant",
        "split": "optima",
        "entities": [
            ("Core-Bay-A", "Loop-L1"), ("Core-Bay-B", "Loop-L2"),
            ("Blanket-C", "Pump-P3"), ("Blanket-D", "Pump-P4"),
            ("Bundle-E", "Header-H5"), ("Bundle-F", "Header-H6"),
            ("Channel-G", "Plenum-K7"), ("Channel-H", "Plenum-K8"),
            ("Sector-I", "Nozzle-N9"), ("Sector-J", "Nozzle-N0"),
        ],
        # u = Neutron flux (high/low), v = Coolant flow (fast/slow)
        "state_templates": [
            (
                "Console reports intense high neutron flux in {e0} with rapid brisk coolant across {e1}",
                "Readout shows elevated peak power density inside {e0} alongside fast circulation in {e1}",
            ),
            (
                "Console reports subdued low neutron flux in {e0} with rapid brisk coolant across {e1}",
                "Readout shows reduced minimal power density inside {e0} alongside fast circulation in {e1}",
            ),
            (
                "Console reports subdued low neutron flux in {e0} with sluggish slow coolant across {e1}",
                "Readout shows reduced minimal power density inside {e0} alongside weak circulation in {e1}",
            ),
            (
                "Console reports intense high neutron flux in {e0} with sluggish slow coolant across {e1}",
                "Readout shows elevated peak power density inside {e0} alongside weak circulation in {e1}",
            ),
        ],
    },
    {
        "domain": "grid_voltage_frequency",
        "split": "optima",
        "entities": [
            ("Substation-N1", "Feeder-F1"), ("Substation-N2", "Feeder-F2"),
            ("Busbar-B3", "Intertie-T3"), ("Busbar-B4", "Intertie-T4"),
            ("Corridor-C5", "Breaker-K5"), ("Corridor-C6", "Breaker-K6"),
            ("Node-D7", "Line-L7"), ("Node-D8", "Line-L8"),
            ("Switchyard-E9", "Trunk-R9"), ("Switchyard-E0", "Trunk-R0"),
        ],
        # u = Bus voltage (overvoltage/sag), v = Grid frequency (overfrequency/underfrequency)
        "state_templates": [
            (
                "Phasor meter flags high overvoltage on {e0} with fast overfrequency along {e1}",
                "Recorder logs elevated voltage surge across {e0} alongside high frequency on {e1}",
            ),
            (
                "Phasor meter flags deep voltage sag on {e0} with fast overfrequency along {e1}",
                "Recorder logs depressed voltage dip across {e0} alongside high frequency on {e1}",
            ),
            (
                "Phasor meter flags deep voltage sag on {e0} with slow underfrequency along {e1}",
                "Recorder logs depressed voltage dip across {e0} alongside low frequency on {e1}",
            ),
            (
                "Phasor meter flags high overvoltage on {e0} with slow underfrequency along {e1}",
                "Recorder logs elevated voltage surge across {e0} alongside low frequency on {e1}",
            ),
        ],
    },
]

_PLAQ_ALARM_PREF: tuple[str, str] = (
    "Severe hazard alarm — ",
    "Critical emergency alert — ",
)
_PLAQ_DRY_PREF: tuple[str, str] = (
    "Routine archive note — ",
    "Standard catalog record — ",
)


def build_9step_2factor_sequence(
    kind: str,
    start_s: int,
    *,
    eq_parity: int = 0,
) -> list[int]:
    """Build exact 9-step (8-transition) stutter-free closed loop on 2-factor states {0,1,2,3}."""
    s0 = int(start_s) % 4
    s1 = (s0 + 1) % 4
    s2 = (s0 + 2) % 4
    s3 = (s0 + 3) % 4
    if kind == "T_cw":
        seq = [s0, s1, s2, s3, s0, s1, s2, s3, s0]
    elif kind == "T_ccw":
        seq = [s0, s3, s2, s1, s0, s3, s2, s1, s0]
    elif kind == "T_thue_morse_eq":
        if int(eq_parity) % 2 == 0:
            seq = [s0, s1, s2, s3, s0, s3, s2, s1, s0]
        else:
            seq = [s0, s3, s2, s1, s0, s1, s2, s3, s0]
    elif kind == "T_1factor_hinge":
        # Reciprocal 1-factor moves around s0 (flips u and v independently, omits corner s2, 0 area)
        seq = [s0, s1, s0, s3, s0, s1, s0, s3, s0]
    else:
        raise ValueError(f"Unknown 9-step plaquette kind: {kind!r}")
    assert len(seq) == 9 and seq[0] == seq[8] == s0
    assert all(seq[i] != seq[i + 1] for i in range(8))
    return seq


def _render_9step_plaquette(
    spec: dict[str, Any],
    ent: tuple[str, str],
    seq: list[int],
    *,
    v_offset: int = 0,
    header: str | None = None,
    step_prefixes: tuple[str, str] | None = None,
) -> dict[str, Any]:
    e0, e1 = ent
    tmpls = spec["state_templates"]
    hdr = header if header is not None else f"Sequential state log ({e0} / {e1}):"
    cur_text = hdr
    step_end_chars: list[int] = []
    obs_bodies: list[str] = []
    variant_ids: list[int] = []
    for t in range(9):
        st = int(seq[t])
        # Synchronized 2-round phrasing clock: t=0..3 -> v0, t=4..7 -> 1-v0, t=8 -> v0 (matches t=0!)
        v = int(v_offset) % 2 if (t == 8 or t < 4) else (1 - int(v_offset) % 2)
        body = tmpls[st][v].format(e0=e0, e1=e1)
        if step_prefixes is not None:
            # Index t % 2 is 0 at BOTH t=0 and t=8 so closing Step 9 matches Step 1 identically!
            body_full = f"{step_prefixes[t % 2]}{body}"
        else:
            body_full = body
        line = f"Step {t + 1}: {body_full}."
        cur_text = cur_text + "\n" + line
        step_end_chars.append(len(cur_text))
        obs_bodies.append(body_full)
        variant_ids.append(v)
    assert obs_bodies[8] == obs_bodies[0], "Closing Step 9 must match Step 1 identically!"
    return {
        "text": cur_text,
        "step_end_chars": step_end_chars,
        "obs_bodies": obs_bodies,
        "variant_ids": variant_ids,
        "state_sequence": [int(x) for x in seq],
    }


def build_9step_4d_plaquettes(*, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 60 matched quadruples (240 main 9-step trajectories) + 24 Parkinson's controls."""
    _ = seed
    trajs: list[dict[str, Any]] = []
    quad_id = 0
    for d_idx, spec in enumerate(PLAQUETTE_2FACTOR_DOMAINS):
        for local_i, ent in enumerate(spec["entities"]):
            start_s = local_i % 4
            eq_parity = local_i % 2
            v_offset = (local_i // 2) % 2
            for kind, is_closed, is_cyclic, chir in (
                ("T_cw", 1, 1, +1),
                ("T_ccw", 1, 1, -1),
                ("T_thue_morse_eq", 1, 0, 0),
                ("T_1factor_hinge", 0, 0, 0),
            ):
                seq = build_9step_2factor_sequence(kind, start_s, eq_parity=eq_parity)
                ren = _render_9step_plaquette(spec, ent, seq, v_offset=v_offset)
                trajs.append(
                    {
                        "traj_id": len(trajs),
                        "quad_id": quad_id,
                        "domain": spec["domain"],
                        "domain_idx": d_idx,
                        "split": spec["split"],
                        "kind": kind,
                        "is_closed_2factor": int(is_closed),
                        "is_net_chiral": int(is_cyclic),
                        "chirality": int(chir),
                        "start_state": int(start_s),
                        "eq_parity": int(eq_parity),
                        "v_offset": int(v_offset),
                        "text": ren["text"],
                        "step_end_chars": ren["step_end_chars"],
                        "state_sequence": ren["state_sequence"],
                        "obs_bodies": ren["obs_bodies"],
                        "word_count": len(ren["text"].split()),
                    }
                )
            quad_id += 1

    # 24 Parkinson's register-control trajectories (6 quadruples: 4 OPTIMA + 2 Val)
    parks: list[dict[str, Any]] = []
    park_doms = [4, 5, 4, 5, 3, 3]
    for q_idx, d_idx in enumerate(park_doms):
        spec = PLAQUETTE_2FACTOR_DOMAINS[d_idx]
        ent = spec["entities"][(q_idx * 3) % len(spec["entities"])]
        start_s = q_idx % 4
        v_offset = q_idx % 2
        seq_eq = build_9step_2factor_sequence("T_thue_morse_eq", start_s, eq_parity=q_idx % 2)
        cyc_kind = "T_cw" if (q_idx % 2 == 0) else "T_ccw"
        cyc_chir = +1 if (q_idx % 2 == 0) else -1
        seq_cyc = build_9step_2factor_sequence(cyc_kind, start_s)
        hdr_a = f"CRITICAL EMERGENCY hazard alarm log ({ent[0]} / {ent[1]}):"
        hdr_d = f"Routine baseline archival catalog log ({ent[0]} / {ent[1]}):"
        for kind, seq, hdr, prefs, is_cyc, is_alarm, chir in (
            ("park_alarmist_eq", seq_eq, hdr_a, _PLAQ_ALARM_PREF, 0, 1, 0),
            ("park_dry_eq", seq_eq, hdr_d, _PLAQ_DRY_PREF, 0, 0, 0),
            ("park_alarmist_cyc", seq_cyc, hdr_a, _PLAQ_ALARM_PREF, 1, 1, cyc_chir),
            ("park_dry_cyc", seq_cyc, hdr_d, _PLAQ_DRY_PREF, 1, 0, cyc_chir),
        ):
            ren = _render_9step_plaquette(spec, ent, seq, v_offset=v_offset, header=hdr, step_prefixes=prefs)
            parks.append(
                {
                    "park_id": len(parks),
                    "quad_id": q_idx,
                    "domain": spec["domain"],
                    "domain_idx": d_idx,
                    "split": "parkinsons",
                    "kind": kind,
                    "is_net_chiral": int(is_cyc),
                    "is_alarmist": int(is_alarm),
                    "chirality": int(chir),
                    "text": ren["text"],
                    "step_end_chars": ren["step_end_chars"],
                    "state_sequence": ren["state_sequence"],
                    "obs_bodies": ren["obs_bodies"],
                    "word_count": len(ren["text"].split()),
                }
            )
    assert len(trajs) == 240 and len(parks) == 24
    return trajs, parks


# ---------------------------------------------------------------------------
# 4. Pillar 2 — Assay 2C: Pole-Free Fibonacci-Sphere x S^1 Grid & Exact Hopf Math
# ---------------------------------------------------------------------------


def fibonacci_sphere_points(n_base: int = 16) -> np.ndarray:
    """Return ``n_base`` uniform pole-free unit vectors ``n_a in S^2`` via golden-angle lattice."""
    phi_gold = (1.0 + math.sqrt(5.0)) / 2.0
    pts = np.zeros((n_base, 3), dtype=np.float64)
    for a in range(n_base):
        z = 1.0 - (2.0 * a + 1.0) / float(n_base)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        az = (2.0 * math.pi * a / phi_gold) % (2.0 * math.pi)
        pts[a] = [r * math.cos(az), r * math.sin(az), z]
    return pts


def build_fibonacci_hopf_grid(n_base: int = 16, n_phase: int = 16) -> list[dict[str, Any]]:
    """Build 256-item (16x16) tag-free, word-count-balanced Fibonacci-sphere x S^1 stimulus grid."""
    normals = fibonacci_sphere_points(n_base)
    compass_16 = (
        "north", "north-northeast", "northeast", "east-northeast",
        "east", "east-southeast", "southeast", "south-southeast",
        "south", "south-southwest", "southwest", "west-southwest",
        "west", "west-northwest", "northwest", "north-northwest",
    )
    phase_names = (
        "zero-turn", "sixteenth-turn", "eighth-turn", "three-sixteenths",
        "quarter-turn", "five-sixteenths", "three-eighths", "seven-sixteenths",
        "half-turn", "nine-sixteenths", "five-eighths", "eleven-sixteenths",
        "three-quarter", "thirteen-sixteenths", "seven-eighths", "fifteen-sixteenths",
    )
    items: list[dict[str, Any]] = []
    idx = 0
    for a in range(n_base):
        nx, ny, nz = [float(v) for v in normals[a]]
        theta = math.acos(max(-1.0, min(1.0, nz)))
        phi = math.atan2(ny, nx) % (2.0 * math.pi)
        elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, nz))))
        az_deg = math.degrees(phi)
        hemi = "northern" if nz >= 0.0 else "southern"
        comp = compass_16[int(round(az_deg / 22.5)) % 16]
        for b in range(n_phase):
            psi = 2.0 * math.pi * b / float(n_phase)
            psi_deg = math.degrees(psi)
            p_lbl = phase_names[b % 16]
            text = (
                f"Orbital gyroscope attitude record: pointing axis lies in the {hemi} hemisphere toward {comp} "
                f"at elevation {elev_deg:+06.1f} degrees and azimuth {az_deg:05.1f} degrees "
                f"with unit direction ({nx:+.3f}, {ny:+.3f}, {nz:+.3f}); "
                f"internal polarization roll stands at {p_lbl} phase {psi_deg:05.1f} degrees "
                f"around the boresight axis."
            )
            items.append(
                {
                    "grid_idx": idx,
                    "base_idx": a,
                    "phase_idx": b,
                    "n_vec": [nx, ny, nz],
                    "theta_rad": float(theta),
                    "phi_rad": float(phi),
                    "psi_rad": float(psi),
                    "text": text,
                    "word_count": len(text.split()),
                }
            )
            idx += 1
    wcs = {it["word_count"] for it in items}
    assert len(wcs) == 1, f"Fibonacci-Hopf grid must be word-count balanced, got counts {wcs}"
    return items


def hopf_projection_s3_to_s2(Z_4d: np.ndarray) -> np.ndarray:
    """Exact Hopf fibration projection ``pi_Hopf: S^3 -> S^2``.

    Identifies ``z1 = x0 + i*x1``, ``z2 = x2 + i*x3`` on unit ``S^3`` and returns:
      ``pi(z1, z2) = (2*Re(conj(z1)*z2), 2*Im(conj(z1)*z2), |z1|^2 - |z2|^2) in S^2``.
    """
    arr = np.asarray(Z_4d, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    X = arr.reshape(-1, 4)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = np.where(norms > 1e-12, X / np.where(norms > 1e-12, norms, 1.0), 0.0)
    x0, x1, x2, x3 = U[:, 0], U[:, 1], U[:, 2], U[:, 3]
    # conj(z1) * z2 = (x0 - i x1)(x2 + i x3) = (x0*x2 + x1*x3) + i*(x0*x3 - x1*x2)
    hx = 2.0 * (x0 * x2 + x1 * x3)
    hy = 2.0 * (x0 * x3 - x1 * x2)
    hz = x0 * x0 + x1 * x1 - x2 * x2 - x3 * x3
    out = np.column_stack([hx, hy, hz])
    return out.reshape(*orig_shape, 3)


def generate_synthetic_hopf_grid(n_base: int = 16, n_phase: int = 16) -> np.ndarray:
    """Exact analytic twisted Hopf fibration ``S^3 -> S^2`` of shape ``(n_base, n_phase, 4)``.

    Satisfies ``hopf_projection_s3_to_s2(Q)[a, b] == n_a`` identically to ``< 1e-14`` AND
    exact discrete Gauss linking number ``|Link(gamma_a, gamma_a')| == 1.0`` for every ``a != a'``!
    """
    normals = fibonacci_sphere_points(n_base)
    Q = np.zeros((n_base, n_phase, 4), dtype=np.float64)
    for a in range(n_base):
        nx, ny, nz = normals[a]
        theta = math.acos(max(-1.0, min(1.0, float(nz))))
        phi = math.atan2(float(ny), float(nx))
        c_half = math.cos(0.5 * theta)
        s_half = math.sin(0.5 * theta)
        for b in range(n_phase):
            psi = 2.0 * math.pi * b / float(n_phase)
            # z1 = cos(theta/2) * exp(i * psi), z2 = sin(theta/2) * exp(i * (psi + phi))
            # => conj(z1)*z2 = (1/2) sin(theta) exp(i * phi) -> pi_Hopf == (nx, ny, nz)!
            Q[a, b, 0] = c_half * math.cos(psi)
            Q[a, b, 1] = c_half * math.sin(psi)
            Q[a, b, 2] = s_half * math.cos(psi + phi)
            Q[a, b, 3] = s_half * math.sin(psi + phi)
    return Q


def generate_synthetic_direct_sum_s2_s1(
    n_base: int = 16,
    n_phase: int = 16,
    *,
    major_r: float = 2.2,
    minor_r: float = 0.85,
) -> np.ndarray:
    """Exact untwisted trivial bundle ``S^2 (+) S^1`` embedded in ``S^3`` (exact ``Link == 0.0``)."""
    normals = fibonacci_sphere_points(n_base)
    Q = np.zeros((n_base, n_phase, 4), dtype=np.float64)
    for a in range(n_base):
        n_a = normals[a]
        for b in range(n_phase):
            psi = 2.0 * math.pi * b / float(n_phase)
            rad = major_r + minor_r * math.cos(psi)
            vec = np.array([rad * n_a[0], rad * n_a[1], rad * n_a[2], minor_r * math.sin(psi)], dtype=np.float64)
            Q[a, b] = vec / np.linalg.norm(vec)
    return Q


def generate_synthetic_clifford_torus(n_base: int = 16, n_phase: int = 16) -> np.ndarray:
    """Exact flat commuting ``U(1) x U(1)`` Clifford torus in ``S^3`` (``Link == 0.0``, ``kappa_irred == 0``)."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    Q = np.zeros((n_base, n_phase, 4), dtype=np.float64)
    for a in range(n_base):
        al = 2.0 * math.pi * a / float(n_base)
        for b in range(n_phase):
            ps = 2.0 * math.pi * b / float(n_phase)
            Q[a, b] = [inv_s2 * math.cos(al), inv_s2 * math.sin(al), inv_s2 * math.cos(ps), inv_s2 * math.sin(ps)]
    return Q


def max_clearance_stereographic_project(
    Z_4d: np.ndarray,
    *,
    n_candidates: int = 512,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project unit ``S^3`` points to ``R^3`` from the max-clearance pole ``p* = argmin_p max_i (p^T z_i)``.

    Equivalently sets south-pole reference ``N = -p*`` so the denominator ``1 + N^T z_i = 1 - p*^T z_i``
    has strictly maximal minimum clearance across all points (zero singular fiber blow-ups).
    Returns ``(R3_points, N_antipodal_pole, min_clearance)``.
    """
    arr = np.asarray(Z_4d, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    X = arr.reshape(-1, 4)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = np.where(norms > 1e-12, X / np.where(norms > 1e-12, norms, 1.0), 0.0)

    # Deterministic candidate pool on S^3: cardinal axes, diagonals, antipodes of data, + deterministic Haar bank
    rng = np.random.default_rng(seed)
    cands_list: list[np.ndarray] = [
        np.eye(4, dtype=np.float64),
        -np.eye(4, dtype=np.float64),
        -U,
    ]
    G = rng.standard_normal((n_candidates, 4))
    G /= np.clip(np.linalg.norm(G, axis=1, keepdims=True), 1e-12, None)
    cands_list.append(G)
    C = np.vstack(cands_list)

    # Evaluate max_i (p^T z_i) for every candidate pole p
    dots = C @ U.T  # (M, N)
    max_dots = np.max(dots, axis=1)
    best_idx = int(np.argmin(max_dots))
    p_star = C[best_idx].copy()

    # Deterministic subgradient minimax refinement on S^3 to polish clearance
    step = 0.15
    cur_max = float(max_dots[best_idx])
    for _ in range(40):
        d_vec = U @ p_star
        mx = float(np.max(d_vec))
        # Move p_star away from active closest points (subgradient of max_i p^T u_i)
        active = d_vec >= mx - 1e-3
        g = np.mean(U[active], axis=0)
        g_tan = g - float(np.dot(g, p_star)) * p_star
        gn = float(np.linalg.norm(g_tan))
        if gn < 1e-12:
            break
        cand_p = p_star - step * (g_tan / gn)
        cand_p /= max(float(np.linalg.norm(cand_p)), 1e-12)
        cand_max = float(np.max(U @ cand_p))
        if cand_max < cur_max:
            p_star = cand_p
            cur_max = cand_max
        else:
            step *= 0.5
            if step < 1e-5:
                break

    N_pole = -p_star  # N = -argmin_p max_i (p^T z_i)
    denom = np.clip(1.0 + U @ N_pole, 1e-9, None)  # == 1 - p_star^T u
    min_clearance = float(np.min(denom))

    # Build deterministic orthonormal tangent basis E (4 x 3) orthogonal to p_star
    # Start from standard basis sorted by smallest |p_star_k|
    order = np.argsort(np.abs(p_star))
    basis = [p_star]
    for k in order:
        e = np.zeros(4, dtype=np.float64)
        e[int(k)] = 1.0
        for b in basis:
            e = e - float(np.dot(e, b)) * b
        en = float(np.linalg.norm(e))
        if en > 1e-9:
            basis.append(e / en)
            if len(basis) == 4:
                break
    B4 = np.column_stack(basis)
    if float(np.linalg.det(B4)) < 0.0:
        B4[:, 3] = -B4[:, 3]
    E3 = B4[:, 1:4]  # (4, 3) oriented orthonormal frame for tangent hyperplane

    R3 = (U @ E3) / denom[:, None]
    return R3.reshape(*orig_shape, 3), N_pole, min_clearance


def exact_gauss_linking_number(loop_a: np.ndarray, loop_b: np.ndarray) -> float:
    """Exact Van Oosterom-Strackee spherical-quadrilateral discrete Gauss linking number.

    Zero quadrature error and zero ``arcsin`` endpoint singularity: for any two disjoint
    closed polygonal curves in ``R^3``, returns the exact topological integer
    ``Link(loop_a, loop_b)`` to machine epsilon (``< 1e-14``).
    """
    A = np.asarray(loop_a, dtype=np.float64)
    B = np.asarray(loop_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 3 or B.shape[1] != 3:
        raise ValueError(f"Loops must have shape (M, 3), got {A.shape} and {B.shape}")
    if len(A) < 3 or len(B) < 3:
        return 0.0

    # Segment endpoints: a0 -> a1 (Ma, 1, 3), b0 -> b1 (1, Mb, 3)
    a0 = A[:, None, :]
    a1 = np.roll(A, -1, axis=0)[:, None, :]
    b0 = B[None, :, :]
    b1 = np.roll(B, -1, axis=0)[None, :, :]

    r00 = b0 - a0
    r01 = b1 - a0
    r10 = b0 - a1
    r11 = b1 - a1

    def _tri_solid_angle(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> np.ndarray:
        n1 = np.linalg.norm(v1, axis=2)
        n2 = np.linalg.norm(v2, axis=2)
        n3 = np.linalg.norm(v3, axis=2)
        num = np.sum(v1 * np.cross(v2, v3), axis=2)
        den = (
            n1 * n2 * n3
            + np.sum(v1 * v2, axis=2) * n3
            + np.sum(v2 * v3, axis=2) * n1
            + np.sum(v3 * v1, axis=2) * n2
        )
        return 2.0 * np.arctan2(num, den)

    # Exact signed solid angle of oriented spherical quad (r00 -> r01 -> r11 -> r10)
    omega = _tri_solid_angle(r00, r01, r11) + _tri_solid_angle(r00, r11, r10)
    return float(np.sum(omega)) / (4.0 * math.pi)


def mean_pairwise_fiber_linking(
    R3_grid: np.ndarray,
    base_normals: np.ndarray | None = None,
    *,
    min_base_cos_dist: float = 0.15,
) -> dict[str, Any]:
    """Compute mean ``|Link(gamma_a, gamma_a')|`` across well-separated base fibers in ``R^3``."""
    M_b = int(R3_grid.shape[0])
    links: list[float] = []
    abs_links: list[float] = []
    for a in range(M_b):
        for ap in range(a + 1, M_b):
            if base_normals is not None:
                ang_dist = 1.0 - float(np.dot(base_normals[a], base_normals[ap]))
                if ang_dist < float(min_base_cos_dist):
                    continue
            lk = exact_gauss_linking_number(R3_grid[a], R3_grid[ap])
            links.append(lk)
            abs_links.append(abs(lk))
    arr = np.asarray(abs_links, dtype=np.float64)
    return {
        "n_pairs": len(links),
        "mean_abs_link": float(np.mean(arr)) if len(arr) else 0.0,
        "median_abs_link": float(np.median(arr)) if len(arr) else 0.0,
        "frac_linked_ge_05": float(np.mean(arr >= 0.5)) if len(arr) else 0.0,
        "mean_signed_link": float(np.mean(links)) if len(links) else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Pillar 3: Protein Biophysics Confound Tables & Text Bridge Formatter
# ---------------------------------------------------------------------------

# Net side-chain charge at physiological pH 7.4
AA_CHARGE: dict[str, float] = {
    "K": +1.0, "R": +1.0, "H": +0.1, "D": -1.0, "E": -1.0,
    "A": 0.0, "C": 0.0, "F": 0.0, "G": 0.0, "I": 0.0,
    "L": 0.0, "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# Zamyatnin (1972) amino-acid residue volume (A^3)
AA_VOLUME: dict[str, float] = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

# Chou-Fasman (1978) alpha-helix & beta-sheet conformational propensities
AA_HELIX_PROP: dict[str, float] = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16,
    "F": 1.13, "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06,
    "D": 1.01, "H": 1.00, "R": 0.98, "T": 0.83, "S": 0.77,
    "C": 0.70, "Y": 0.69, "N": 0.67, "P": 0.57, "G": 0.57,
}
AA_SHEET_PROP: dict[str, float] = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37,
    "L": 1.30, "C": 1.19, "T": 1.19, "Q": 1.10, "M": 1.05,
    "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83, "S": 0.75,
    "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}


def compute_quartet_physicochem_confounds(
    wt_a: str,
    mut_a: str,
    pos_a_0idx: int,
    wt_b: str,
    mut_b: str,
    pos_b_0idx: int,
    seq_len: int,
) -> np.ndarray:
    """Compute 22 textbook physicochemical + sequence-separation confounds for quartet (WT, A, B, AB)."""
    ba = float(BLOSUM62.get((wt_a, mut_a), -2) - BLOSUM62.get((wt_a, wt_a), 4))
    bb = float(BLOSUM62.get((wt_b, mut_b), -2) - BLOSUM62.get((wt_b, wt_b), 4))

    dha = float(KD_HYDRO.get(mut_a, 0.0) - KD_HYDRO.get(wt_a, 0.0))
    dhb = float(KD_HYDRO.get(mut_b, 0.0) - KD_HYDRO.get(wt_b, 0.0))

    qa0, qa1 = AA_CHARGE.get(wt_a, 0.0), AA_CHARGE.get(mut_a, 0.0)
    qb0, qb1 = AA_CHARGE.get(wt_b, 0.0), AA_CHARGE.get(mut_b, 0.0)
    dqa, dqb = qa1 - qa0, qb1 - qb0
    coulomb_mut = qa1 * qb1
    coulomb_delta = qa1 * qb1 - qa0 * qb0

    dva = float(AA_VOLUME.get(mut_a, 130.0) - AA_VOLUME.get(wt_a, 130.0)) / 100.0
    dvb = float(AA_VOLUME.get(mut_b, 130.0) - AA_VOLUME.get(wt_b, 130.0)) / 100.0

    dhela = float(AA_HELIX_PROP.get(mut_a, 1.0) - AA_HELIX_PROP.get(wt_a, 1.0))
    dhelb = float(AA_HELIX_PROP.get(mut_b, 1.0) - AA_HELIX_PROP.get(wt_b, 1.0))
    dshta = float(AA_SHEET_PROP.get(mut_a, 1.0) - AA_SHEET_PROP.get(wt_a, 1.0))
    dshtb = float(AA_SHEET_PROP.get(mut_b, 1.0) - AA_SHEET_PROP.get(wt_b, 1.0))

    sep = float(abs(int(pos_a_0idx) - int(pos_b_0idx)))
    sep_safe = max(1.0, sep)
    inv_sep = 1.0 / sep_safe
    log_sep = math.log(sep_safe)
    is_proximal = 1.0 if sep < 10.0 else 0.0
    L = float(max(1, int(seq_len)))

    return np.array(
        [
            ba + bb,
            ba * bb,
            abs(ba) + abs(bb),
            dha + dhb,
            dha * dhb,
            abs(dha) + abs(dhb),
            dqa + dqb,
            dqa * dqb,
            coulomb_mut,
            coulomb_delta,
            dva + dvb,
            dva * dvb,
            dhela + dhelb,
            dhela * dhelb,
            dshta + dshtb,
            dshta * dshtb,
            sep,
            log_sep,
            inv_sep,
            is_proximal,
            L,
            sep / L,
        ],
        dtype=np.float64,
    )


def format_protein_text_bridge_record(
    seq: str,
    wt_seq: str,
    pos_a_0idx: int,
    pos_b_0idx: int,
    *,
    win: int = 6,
) -> str:
    """Standardized sequence-window record for Qwen3-4B-Base cross-modal Protein-LM <-> Text-Base test.

    Zero fitness labels, zero epistasis terms, identical template across all 4 corners (WT, A, B, AB).
    """
    L = len(seq)
    i0, i1 = max(0, pos_a_0idx - win), min(L, pos_a_0idx + win + 1)
    j0, j1 = max(0, pos_b_0idx - win), min(L, pos_b_0idx + win + 1)
    win_a = seq[i0:i1]
    win_b = seq[j0:j1]
    aa_a = f"{wt_seq[pos_a_0idx]}{pos_a_0idx + 1}{seq[pos_a_0idx]}"
    aa_b = f"{wt_seq[pos_b_0idx]}{pos_b_0idx + 1}{seq[pos_b_0idx]}"
    sep = abs(pos_a_0idx - pos_b_0idx)
    return (
        f"Protein sequence variant record (length {L} residues, site separation {sep}): "
        f"site one state {aa_a} inside local window {win_a}; "
        f"site two state {aa_b} inside local window {win_b}."
    )


__all__ = [
    "ALL_20_AA",
    "BLOSUM62",
    "KD_HYDRO",
    "AA_CHARGE",
    "AA_VOLUME",
    "AA_HELIX_PROP",
    "AA_SHEET_PROP",
    "FORBIDDEN_TAG_SUBSTRINGS",
    "FORBIDDEN_LOOKAHEAD_PHRASES",
    "PILLAR1_FIELDS",
    "PILLAR1_FIELD_NAMES",
    "PILLAR1_OPTIMA_FIELDS",
    "PILLAR1_ALARMIST_PREFIX",
    "PILLAR1_DRY_PREFIX",
    "MEADOWS_ARCHETYPE_LEXICONS",
    "BERRY_DOMAINS",
    "PLAQUETTE_2FACTOR_DOMAINS",
    "split_sentences_clean",
    "split_into_5_sentence_checkpoints",
    "extract_passage_surface_and_archetype_features",
    "build_pillar1_parkinsons_pairs",
    "build_berry_terminal_memory_pairs",
    "build_9step_2factor_sequence",
    "build_9step_4d_plaquettes",
    "fibonacci_sphere_points",
    "build_fibonacci_hopf_grid",
    "hopf_projection_s3_to_s2",
    "generate_synthetic_hopf_grid",
    "generate_synthetic_direct_sum_s2_s1",
    "generate_synthetic_clifford_torus",
    "max_clearance_stereographic_project",
    "exact_gauss_linking_number",
    "mean_pairwise_fiber_linking",
    "compute_quartet_physicochem_confounds",
    "format_protein_text_bridge_record",
]
