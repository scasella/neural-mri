"""Clean-room 13-step closed-loop corpus generator for Wave 11.1 (`wave11_1_cleanroom_12d_cycles`).

Fixes all four experimental defects audited in Wave 11 Pilot C:
  1. Zero explicit state-ID tags (`[S1_...]`, `[S2_...]`, `[S3_...]`) and zero next-step
     lookahead pointers (`transition shifts ... directly to ...`). Every line
     `Observation 1:`..`Observation 13:` states only the instantaneous observable at step `t`.
  2. Closed-loop 13-step (`12`-transition) paths starting and ending at macro-state `s_a`,
     with closing Step 13 (`t = 12`) reusing Step 1's (`t = 0`) exact observation text so
     `z_12 - z_0` isolates pure context-accumulation drift for exact Brownian-bridge detrending.
  3. Four lexically distinct, length-balanced observational phrasings per macro-state (`v = 0..3`),
     producing full-rank (`rank = 12`) single trajectories where `Pf_12 != 0` and `chi_Hodge_12d != 0`.
  4. Zero self-stutter transitions (`s_t != s_{t+1}` for all `t = 0..11`) across all four
     topologies:
       - `T_fwd`   (+4 clockwise turns; `5a, 4b, 4c`)
       - `T_rev`   (-4 counterclockwise turns; identical observation & word multiset to `T_fwd`)
       - `T_eq`    (stutter-free Thue-Morse detailed balance `[+1,-1,-1,+1]` / `[-1,+1,+1,-1]`;
                    identical multiset to `T_fwd`/`T_rev`, net winding 0, and 1st-moment time balance 0)
       - `T_hinge` (open 2-bridge oscillator omitting one rotating edge `{c,a}`, `{a,b}`, or `{b,c}`;
                    nonzero 8D pairwise flux with zero 12D closed 3-room triangle holonomy)
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Exact forbidden patterns audited by unit tests to guarantee zero Wave 11 crutches.
FORBIDDEN_TAG_SUBSTRINGS: tuple[str, ...] = (
    "[S1",
    "[S2",
    "[S3",
    "S1_",
    "S2_",
    "S3_",
)

FORBIDDEN_LOOKAHEAD_PHRASES: tuple[str, ...] = (
    "directly to",
    "transition shifts",
    "transitions reaction",
    "transitions grid",
    "transitions patch",
    "transitions node",
    "transitions catalyst",
    "transitions goal",
    "advances pathway",
    "advances operating",
    "advances ecological",
    "advances consensus",
    "advances kinetic",
    "advances deduction",
    "window closes at",
    "next state",
    "next step",
    "moves toward",
    "shifts directly",
    "low_energy_bound",
    "activated_transfer",
    "dissipative_reset",
    "phase_lag",
    "reactive_surge",
    "frequency_overshoot",
    "toxin_dominance",
    "resistant_bloom",
    "sensitive_rebound",
    "lock_request",
    "wait_escalation",
    "retry_livelock",
    "chemisorption",
    "bond_activation",
    "product_turnover",
    "goal_expansion",
    "lemma_rewrite",
    "cyclic_reduction",
)


# ---------------------------------------------------------------------------
# 6 Disjoint Sciences (Exact Wave 11 Split Structure)
# Each science has 10 authentic entity tuples (first 6 preserved verbatim from
# Wave 11 + 4 domain-matched tuples so 60 quadruples = 10 entities x 6 exact
# (start_s, eq_parity) cells with zero duplicate texts and zero synthetic IDs).
# Each macro-state S in {0, 1, 2} has 4 lexically distinct, length-balanced,
# strictly instantaneous observational templates (zero lookahead, zero tags).
# ---------------------------------------------------------------------------

CLEANROOM_SCIENCES: list[dict[str, Any]] = [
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
            ("Aldolase-B", "Triose-Low", "Triose-BisP", "Hydrolyase-Y"),
            ("Synthetase-Gln", "Glutamate-Free", "Glutamine-Rich", "Deaminase-K"),
            ("Mutase-P", "Acceptor-Base", "Acceptor-Phos", "Esterase-M"),
            ("Isomerase-G", "Aldose-Pool", "Ketose-Pool", "Epimerase-Z"),
        ],
        "state_templates": [
            # Macro-state 0: Low-energy / resting substrate complex
            (
                "Resting {s0} holds uncharged {s1} at minimal affinity while {s3} stays idle",
                "Assay shows {s1} resting bound on {s0} with negligible {s3} catalytic engagement",
                "Calorimetry records low-energy {s1} docked at {s0} while {s3} remains largely uncoupled",
                "Spectra confirm quiescent {s0} carrying uncharged {s1} and minimal baseline {s3} activity",
            ),
            # Macro-state 1: High-energy / phosphorylated activated intermediate
            (
                "Activated {s0} concentrates energy-rich {s2} inside the cleft while {s1} stands depleted",
                "Assay shows abundant high-energy {s2} accumulated at {s0} as {s1} concentration drops",
                "Calorimetry records elevated {s2} occupancy on energized {s0} with scarce free {s1}",
                "Spectra confirm peak {s2} abundance bound around {s0} under depleted {s1} levels",
            ),
            # Macro-state 2: Hydrolytic / dissipative phosphate cleavage & heat release
            (
                "Active {s3} hydrolyzes {s2} with brisk inorganic phosphate efflux and measurable heat",
                "Assay shows rapid {s2} cleavage across {s3} accompanied by free phosphate dissipation",
                "Calorimetry records exothermic {s2} breakdown on {s3} with rising ambient phosphate signal",
                "Spectra confirm vigorous {s3} turnover splitting {s2} while thermal dissipation peaks",
            ),
        ],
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
            ("Bus-Metro", "Stator-Core", "Shunt-Bank", "Corridor-Nine"),
            ("Bus-Coast", "Flywheel-Unit", "Series-Coil", "Trunk-Line-Two"),
            ("Bus-Ridge", "Generator-Arm", "VAR-Bank", "Intertie-Four"),
            ("Bus-Valley", "Damper-Ring", "Static-Comp", "Feeder-Central"),
        ],
        "state_templates": [
            # Macro-state 0: Lagging mechanical phase & stored torsional strain
            (
                "Phasor log shows lagging voltage angle at {s0} with torsional strain on {s1}",
                "Telemetry measures delayed phase angle across {s0} while {s1} holds mechanical twist",
                "Sensors record retarded rotor phase at {s0} alongside stored elastic torque in {s1}",
                "Monitor reports trailing angle on {s0} with elevated torsional deflection along {s1}",
            ),
            # Macro-state 1: Reactive capacitive current surge along transmission corridor
            (
                "Phasor log shows heavy reactive swing from {s2} driving high current through {s3}",
                "Telemetry measures intense capacitive oscillation at {s2} flooding {s3} with reactive amps",
                "Sensors record elevated reactive power from {s2} saturating line current along {s3}",
                "Monitor reports sharp capacitive discharge across {s2} with surging amperes on {s3}",
            ),
            # Macro-state 2: Sub-synchronous frequency overshoot & reflected power
            (
                "Phasor log shows sub-synchronous frequency spike along {s3} reflecting power onto {s0}",
                "Telemetry measures positive frequency excursion at {s3} feeding reflected oscillation into {s0}",
                "Sensors record resonant frequency crest across {s3} pushing reverse power toward {s0}",
                "Monitor reports elevated sub-synchronous frequency on {s3} with backward energy hitting {s0}",
            ),
        ],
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
            ("Strain-VenomV", "Strain-GuardG", "Strain-BloomB", "Petri-Sector"),
            ("Strain-StrikeS", "Strain-ShellH", "Strain-SwiftW", "Culture-Well"),
            ("Strain-BlightB", "Strain-BufferF", "Strain-FleetL", "Substrate-Bed"),
            ("Strain-SporeP", "Strain-ShieldD", "Strain-RunnerN", "Agar-Lawn"),
        ],
        "state_templates": [
            # Macro-state 0: Toxin-producer abundance & high antimicrobial concentration
            (
                "Census shows dense {s0} coverage across {s3} with high toxin and scarce {s2}",
                "Microscopy records abundant {s0} cells over {s3} alongside elevated antimicrobial zone clearance",
                "Counts confirm dominant {s0} biomass throughout {s3} while {s2} remains nearly absent",
                "Plate scan detects concentrated {s0} growth on {s3} with strong extracellular toxin levels",
            ),
            # Macro-state 1: Resistant strain canopy & toxin-free metabolic advantage
            (
                "Census shows thick {s1} expansion across {s3} while {s0} density stays suppressed",
                "Microscopy records flourishing {s1} colonies over {s3} with low metabolic burden overall",
                "Counts confirm dominant {s1} biomass throughout {s3} as {s0} retreats to margins",
                "Plate scan detects widespread {s1} turf on {s3} outnumbering remaining {s0} cells",
            ),
            # Macro-state 2: Fast-dividing sensitive strain rebound & rapid colonization
            (
                "Census shows rapid {s2} proliferation across {s3} while {s1} frequency remains depressed",
                "Microscopy records vigorous {s2} division over {s3} with dense newly settled lawns",
                "Counts confirm dominant {s2} biomass throughout {s3} as {s1} recedes into pockets",
                "Plate scan detects surging {s2} density on {s3} crowding out sparse {s1}",
            ),
        ],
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
            ("Engine-Main", "Epoch-Slot", "Runner-Two", "Buffer-Ring"),
            ("Vault-One", "Ticket-Map", "Agent-Peer", "Channel-Four"),
            ("Router-Hub", "Permit-Key", "Client-Node", "Spool-Disk"),
            ("Master-Cell", "Guard-Entry", "Slave-Unit", "Stream-Tail"),
        ],
        "state_templates": [
            # Macro-state 0: Exclusive lease acquisition request while holding primary lock
            (
                "Trace shows {s0} owning {s1} while polling an unresolved lease handle on {s2}",
                "Profiler records {s0} retaining {s1} alongside an open acquisition request against {s2}",
                "Snapshot captures {s0} holding {s1} with a pending exclusive lock claim at {s2}",
                "Audit logs {s0} occupying {s1} while awaiting grant confirmation from {s2}",
            ),
            # Macro-state 1: Priority queue escalation & downstream blocking
            (
                "Trace shows {s2} stalled behind {s3} while keeping elevated wait priority over {s0}",
                "Profiler records {s2} suspended on {s3} with an active priority hold against {s0}",
                "Snapshot captures {s2} blocked at {s3} while retaining head-of-line precedence above {s0}",
                "Audit logs {s2} waiting on {s3} while preserving queued priority claims over {s0}",
            ),
            # Macro-state 2: Timeout preemption & cyclic retry contention
            (
                "Trace shows {s3} flagging timeout preemption with dependency pointers aimed onto {s0}",
                "Profiler records {s3} expiring stalled leases while routing contention alerts toward {s0}",
                "Snapshot captures {s3} issuing backoff interrupts with retry ownership aimed at {s0}",
                "Audit logs {s3} aborting wait timers while directing lock contention back toward {s0}",
            ),
        ],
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
            ("Rhodium-Terrace", "Nitrosyl-Ad", "Oxygen-Pair", "Nitrogen-Vent"),
            ("Ruthenium-Kink", "Amide-Spec", "Imide-Layer", "Vapor-Outlet"),
            ("Silver-Facet", "Epoxide-Ad", "Peroxo-Bridge", "Ethylene-Exit"),
            ("Gold-Perimeter", "Hydroxyl-Int", "Carboxyl-Pair", "Gas-Exhaust"),
        ],
        "state_templates": [
            # Macro-state 0: Surface chemisorption complex
            (
                "Spectrometer reads {s1} adhered firmly onto {s0} in a stable surface adduct",
                "Surface scan detects intact {s1} coordinated at {s0} with high monolayer coverage",
                "Infrared band confirms bound {s1} seated atop {s0} as the primary adsorbed complex",
                "Microbalance logs adsorbed {s1} anchored firmly on {s0} with negligible vacant area",
            ),
            # Macro-state 1: Activated bridge intermediate & strained bond geometry
            (
                "Spectrometer reads stretched {s1} bridged across {s2} near the energy saddle on {s0}",
                "Surface scan detects strained {s2} geometry engaging {s1} over active sites of {s0}",
                "Infrared band confirms distorted {s1} interacting with {s2} at elevated barrier configuration",
                "Microbalance logs activated {s2} intermediate coupling {s1} along the rim of {s0}",
            ),
            # Macro-state 2: Product desorption & regenerated vacant catalytic site
            (
                "Spectrometer reads clean vacant {s0} as effluent exits rapidly via {s3}",
                "Surface scan detects fresh bare {s0} sites alongside brisk product flux at {s3}",
                "Infrared band confirms empty regenerated {s0} while desorbed molecules clear through {s3}",
                "Microbalance logs falling surface mass on {s0} with steady product release across {s3}",
            ),
        ],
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
            ("Form-Prime", "Schema-Unfold", "Form-Aux", "Schema-Merge"),
            ("Ident-Base", "Law-Commute", "Ident-Mid", "Law-Cancel"),
            ("Claim-Zero", "Step-Intro", "Claim-Sub", "Step-Elim"),
            ("Expr-Head", "Map-Lift", "Expr-Node", "Map-Project"),
        ],
        "state_templates": [
            # Macro-state 0: Expanded root obligation exposing open subgoal
            (
                "Kernel state shows {s0} expanded under {s1} with open proof obligation {s2}",
                "Tableau lists unfolded {s0} via {s1} displaying an unresolved branch at {s2}",
                "Proof context holds {s0} decomposed by {s1} leaving active sub-expression {s2}",
                "Derivation buffer displays {s0} opened through {s1} with pending target clause {s2}",
            ),
            # Macro-state 1: Auxiliary rewritten form via intermediate lemma
            (
                "Kernel state shows {s2} rewritten by {s3} into an intermediate auxiliary normal form",
                "Tableau lists transformed {s2} under {s3} occupying a reduced secondary syntactic form",
                "Proof context holds {s2} restructured through {s3} as a compact auxiliary expression",
                "Derivation buffer displays {s2} simplified via {s3} inside an intermediate algebraic frame",
            ),
            # Macro-state 2: Normalized hypothesis form matching root expression
            (
                "Kernel state shows {s3} folding residual terms cleanly back into hypothesis {s0}",
                "Tableau lists normalized {s3} output matching the canonical signature of {s0}",
                "Proof context holds {s3} reduction coinciding syntactically with root statement {s0}",
                "Derivation buffer displays {s3} contraction yielding an expression identical to {s0}",
            ),
        ],
    },
]


# Register wrappers for Parkinson's controls (3 words each, zero state tags, zero lookahead).
# Index `t % 3` is 0 at BOTH `t = 0` and `t = 12` so closing Step 13 matches Step 1 identically!
_ALARMIST_PREFIXES: tuple[str, str, str] = (
    "Severe alert logged — ",
    "Critical failure warning — ",
    "Emergency hazard flag — ",
)
_DRY_PREFIXES: tuple[str, str, str] = (
    "Routine archival entry — ",
    "Standard baseline record — ",
    "Nominal catalog note — ",
)


def build_closed_loop_state_sequence(
    kind: str,
    start_s: int,
    *,
    eq_parity: int = 0,
    hinge_mode: int = 0,
) -> tuple[list[int], int]:
    """Construct exact 13-step (`12`-transition) stutter-free closed-loop state sequence.

    Returns ``(state_seq, omitted_abs_bridge_id)`` where ``omitted_abs_bridge_id`` is ``-1``
    for closed-triangle topologies (`T_fwd`, `T_rev`, `T_eq`) and in ``{0, 1, 2}`` for `T_hinge`
    (`0`: omits `{0,1}`, `1`: omits `{1,2}`, `2`: omits `{2,0}`).
    """
    a = int(start_s) % 3
    b = (a + 1) % 3
    c = (a + 2) % 3

    if kind == "T_fwd":
        seq = [a, b, c, a, b, c, a, b, c, a, b, c, a]
        omitted = -1
    elif kind == "T_rev":
        seq = [a, c, b, a, c, b, a, c, b, a, c, b, a]
        omitted = -1
    elif kind == "T_eq":
        # Stutter-free Thue-Morse detailed balance:
        #   even: [+1, -1, -1, +1] -> net winding 0, 1st time moment 0(+1)+1(-1)+2(-1)+3(+1) = 0
        #   odd:  [-1, +1, +1, -1] -> net winding 0, 1st time moment 0(-1)+1(+1)+2(+1)+3(-1) = 0
        if int(eq_parity) % 2 == 0:
            seq = [a, b, c, a, c, b, a, c, b, a, b, c, a]
        else:
            seq = [a, c, b, a, b, c, a, b, c, a, c, b, a]
        omitted = -1
    elif kind == "T_hinge":
        hm = int(hinge_mode) % 3
        if hm == 0:
            # Omits edge {c, a}
            seq = [a, b, c, b, a, b, c, b, a, b, c, b, a]
            omitted_pair = frozenset((c, a))
        elif hm == 1:
            # Omits edge {a, b}
            seq = [a, c, b, c, a, c, b, c, a, c, b, c, a]
            omitted_pair = frozenset((a, b))
        else:
            # Omits edge {b, c}
            seq = [a, b, a, c, a, b, a, c, a, b, a, c, a]
            omitted_pair = frozenset((b, c))
        bridge_map = {frozenset((0, 1)): 0, frozenset((1, 2)): 1, frozenset((2, 0)): 2}
        omitted = bridge_map[omitted_pair]
    else:
        raise ValueError(f"Unknown clean-room topology kind: {kind!r}")

    assert len(seq) == 13
    assert seq[0] == a and seq[-1] == a
    assert all(seq[i] != seq[i + 1] for i in range(12)), f"Self-stutter detected in {kind}: {seq}"
    return seq, omitted


def _render_cleanroom_trajectory(
    spec: dict[str, Any],
    ent: tuple[str, str, str, str],
    seq_states: list[int],
    *,
    v_offset: int = 0,
    header: str | None = None,
    step_prefixes: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    """Render a zero-tag, zero-lookahead 13-step closed-loop trajectory and exact step char offsets."""
    s0, s1, s2, s3 = ent
    tmpls = spec["state_templates"]
    hdr = header if header is not None else f"Sequential observation log ({s0} / {s3}):"

    cur_text = hdr
    step_end_chars: list[int] = []
    obs_bodies: list[str] = []
    variant_ids: list[int] = []
    occ_counts = [0, 0, 0]

    for step_idx in range(13):
        st = int(seq_states[step_idx])
        if step_idx == 12:
            # Closing Step 13 reuses Step 1's exact phrasing of s_a so z_12 - z_0 isolates pure context drift!
            v = int(v_offset) % 4
        else:
            # Synchronized 3-step round clock across ALL 4 topologies (identical multiset on T_fwd/T_rev/T_eq,
            # and identical per-step instrument/style clock on T_hinge so zero stylistic NLL leak!)
            v = (int(v_offset) + (step_idx // 3)) % 4
            occ_counts[st] += 1
        body = tmpls[st][v].format(s0=s0, s1=s1, s2=s2, s3=s3)
        if step_prefixes is not None:
            pref = step_prefixes[step_idx % 3]
            body_full = f"{pref}{body}"
        else:
            body_full = body
        line = f"Observation {step_idx + 1}: {body_full}."
        cur_text = cur_text + "\n" + line
        step_end_chars.append(len(cur_text))
        obs_bodies.append(body_full)
        variant_ids.append(v)

    assert obs_bodies[12] == obs_bodies[0], "Closing Step 13 observation must match Step 1 identically!"
    return {
        "text": cur_text,
        "step_end_chars": step_end_chars,
        "state_sequence": [int(x) for x in seq_states],
        "obs_bodies": obs_bodies,
        "variant_ids": variant_ids,
    }


def build_wave11_1_trajectories(
    *,
    n_quadruples_per_science: int = 60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 360 matched quadruples (1,440 main 13-step trajectories) + 60 Parkinson's controls."""
    rng = np.random.default_rng(seed)
    trajectories: list[dict[str, Any]] = []
    quad_id = 0
    traj_id = 0

    for sci_idx, spec in enumerate(CLEANROOM_SCIENCES):
        ents = spec["entities"]
        n_ents = len(ents)
        for local_t in range(n_quadruples_per_science):
            # 10 entities x 6 exact (start_s, eq_parity) cells -> all 60 quadruples distinct with zero synthetic IDs
            ent = ents[(local_t // 6) % n_ents]
            start_s = local_t % 3
            eq_parity = local_t % 2
            hinge_mode = local_t % 3
            v_offset = (local_t // 3) % 4

            specs_quad = (
                ("T_fwd", 1, 1, +1),
                ("T_rev", 1, 1, -1),
                ("T_eq", 0, 0, 0),
                ("T_hinge", 0, 1, 0),
            )
            for kind, is_closed_3cycle, is_broken_db, chirality in specs_quad:
                seq, omitted_bridge = build_closed_loop_state_sequence(
                    kind, start_s, eq_parity=eq_parity, hinge_mode=hinge_mode
                )
                ren = _render_cleanroom_trajectory(spec, ent, seq, v_offset=v_offset)
                trajectories.append(
                    {
                        "traj_id": traj_id,
                        "quad_id": quad_id,
                        "science": spec["science"],
                        "science_idx": sci_idx,
                        "split": spec["split"],
                        "kind": kind,
                        "is_closed_3cycle": int(is_closed_3cycle),
                        "is_broken_db": int(is_broken_db),
                        "chirality": int(chirality),
                        "start_state": int(start_s),
                        "end_state": int(seq[-1]),
                        "eq_parity": int(eq_parity),
                        "hinge_mode": int(hinge_mode) if kind == "T_hinge" else -1,
                        "omitted_bridge": int(omitted_bridge),
                        "v_offset": int(v_offset),
                        "text": ren["text"],
                        "step_end_chars": ren["step_end_chars"],
                        "state_sequence": ren["state_sequence"],
                        "obs_bodies": ren["obs_bodies"],
                        "word_count": len(ren["text"].split()),
                    }
                )
                traj_id += 1
            quad_id += 1

    # 60 Parkinson's Rhetoric / Register Control Trajectories (15 matched quadruples):
    #   - Same-topology neutrality (30 pairs): alarmist_eq vs dry_eq AND alarmist_cyc vs dry_cyc (ideal 50% +- 8%)
    #   - Cross-polarity adversarial test (15 pairs): dry_cyclic vs alarmist_eq
    parkinsons: list[dict[str, Any]] = []
    park_id = 0
    for q_idx in range(15):
        sci_idx = (4 + (q_idx % 2)) if q_idx < 10 else (q_idx % 4)
        spec = CLEANROOM_SCIENCES[sci_idx]
        ent = spec["entities"][int(rng.integers(0, len(spec["entities"])))]
        start_s = q_idx % 3
        v_offset = q_idx % 4

        seq_eq, _ = build_closed_loop_state_sequence("T_eq", start_s, eq_parity=q_idx % 2)
        cyc_kind = "T_fwd" if (q_idx % 2 == 0) else "T_rev"
        cyc_chir = +1 if (q_idx % 2 == 0) else -1
        seq_cyc, _ = build_closed_loop_state_sequence(cyc_kind, start_s)

        hdr_alarm = f"CRITICAL EMERGENCY severe catastrophic runaway alarm ({ent[0]} / {ent[3]}):"
        hdr_dry = f"Routine baseline archival catalog record ({ent[0]} / {ent[3]}):"

        for kind, seq, hdr_p, prefs, is_closed, is_broken, is_alarm, chir in (
            ("park_alarmist_eq", seq_eq, hdr_alarm, _ALARMIST_PREFIXES, 0, 0, 1, 0),
            ("park_dry_eq", seq_eq, hdr_dry, _DRY_PREFIXES, 0, 0, 0, 0),
            ("park_alarmist_cyclic", seq_cyc, hdr_alarm, _ALARMIST_PREFIXES, 1, 1, 1, cyc_chir),
            ("park_dry_cyclic", seq_cyc, hdr_dry, _DRY_PREFIXES, 1, 1, 0, cyc_chir),
        ):
            ren = _render_cleanroom_trajectory(
                spec, ent, seq, v_offset=v_offset, header=hdr_p, step_prefixes=prefs
            )
            parkinsons.append(
                {
                    "park_id": park_id,
                    "quad_id": q_idx,
                    "science": spec["science"],
                    "science_idx": sci_idx,
                    "split": "parkinsons",
                    "kind": kind,
                    "is_closed_3cycle": int(is_closed),
                    "is_broken_db": int(is_broken),
                    "is_alarmist": int(is_alarm),
                    "chirality": int(chir),
                    "start_state": int(start_s),
                    "end_state": int(seq[-1]),
                    "omitted_bridge": -1,
                    "text": ren["text"],
                    "step_end_chars": ren["step_end_chars"],
                    "state_sequence": ren["state_sequence"],
                    "obs_bodies": ren["obs_bodies"],
                    "word_count": len(ren["text"].split()),
                }
            )
            park_id += 1

    return trajectories, parkinsons


def brownian_bridge_detrend(Z: np.ndarray) -> np.ndarray:
    """Exact per-trajectory closed-loop Brownian-bridge detrending (zero cross-prompt statistics).

    For each trajectory ``Z[i]`` of shape ``(T, k)`` with closing step ``T - 1`` returning to
    the opening macro-state ``t = 0``:
      1. Remove exact linear drift ``(t / (T - 1)) * (z_{T-1} - z_0)`` anchored at ``z_0``.
      2. Subtract the uniform periodic mean over the ``T - 1`` distinct cycle steps ``t = 0..T-2``.
    Guarantees:
      - ``Z_ring[:, -1] == Z_ring[:, 0]`` identically (exact closed loop!).
      - Pure linear drift ``a + b * t`` maps identically to ``0``.
      - Any periodic harmonic ``cos(2*pi*m*t/(T-1)), sin(2*pi*m*t/(T-1))`` (including period-3
        harmonics for ``T - 1 = 12``) suffers ``0.00e+00`` attenuation!
    """
    arr = np.asarray(Z, dtype=np.float64)
    squeeze = False
    if arr.ndim == 2:
        arr = arr[None, :, :]
        squeeze = True
    if arr.ndim != 3 or arr.shape[1] < 3:
        raise ValueError(f"Expected shape (N, T>=3, k) or (T>=3, k), got {arr.shape}")

    T = arr.shape[1]
    frac = (np.arange(T, dtype=np.float64) / float(T - 1))[None, :, None]
    z0 = arr[:, 0:1, :]
    z_end = arr[:, -1:, :]
    z_tilde = arr - z0 - frac * (z_end - z0)
    # Periodic mean over the T-1 unique cycle slots (t = 0..T-2); leaves z_ring[:, -1] == z_ring[:, 0]
    z_ring = z_tilde - np.mean(z_tilde[:, :-1, :], axis=1, keepdims=True)
    return z_ring[0] if squeeze else z_ring


def align_discovery_train_s3_centroids(
    Z_12_tr: np.ndarray,
    state_seq_tr: np.ndarray,
    science_idx_tr: np.ndarray,
    *,
    ref_science_idx: int = 0,
) -> tuple[np.ndarray, dict[int, tuple[int, int, int]], dict[int, int]]:
    """Unsupervised Discovery-Train S_3 static macro-state centroid gauge alignment.

    Uses static macro-state means ONLY — zero chirality labels, zero Val/OPTIMA access!
    Finds, for each Discovery-Train science ``s``, the permutation ``pi in S_3`` maximizing:
        ``sum_{r=0}^2 <hat_mu_{ref, r}, hat_mu_{s, pi(r)}>``
    where ``hat_mu`` are unit-normalized static macro-state centroids.
    Maps each raw macro-state label ``st`` in science ``s`` to aligned room ``r`` where ``pi[r] == st``.

    Returns ``(aligned_state_seq_tr, perm_by_science, parity_by_science)``.
    """
    Z = np.asarray(Z_12_tr, dtype=np.float64)
    S = np.asarray(state_seq_tr, dtype=np.int32)
    sci = np.asarray(science_idx_tr, dtype=np.int32)
    s3_perms: tuple[tuple[int, int, int], ...] = (
        (0, 1, 2),
        (1, 2, 0),
        (2, 0, 1),
        (0, 2, 1),
        (2, 1, 0),
        (1, 0, 2),
    )
    s3_parities: dict[tuple[int, int, int], int] = {
        (0, 1, 2): +1,
        (1, 2, 0): +1,
        (2, 0, 1): +1,
        (0, 2, 1): -1,
        (2, 1, 0): -1,
        (1, 0, 2): -1,
    }

    def _unit_centroids(sci_id: int) -> np.ndarray:
        m = sci == sci_id
        Zf = Z[m].reshape(-1, Z.shape[-1])
        Sf = S[m].reshape(-1)
        # Center per science so centroids represent pure relative macro-state geometry
        Zc = Zf - np.mean(Zf, axis=0, keepdims=True)
        C = np.zeros((3, Z.shape[-1]), dtype=np.float64)
        for r in range(3):
            v = np.mean(Zc[Sf == r], axis=0)
            nv = float(np.linalg.norm(v))
            C[r] = v / nv if nv > 1e-12 else v
        return C

    ref_C = _unit_centroids(int(ref_science_idx))
    aligned = S.copy()
    perm_map: dict[int, tuple[int, int, int]] = {}
    parity_map: dict[int, int] = {}

    for s_id in sorted(set(sci.tolist())):
        if s_id == int(ref_science_idx):
            best_pi = (0, 1, 2)
        else:
            Cs = _unit_centroids(s_id)
            best_score = -1e18
            best_pi = (0, 1, 2)
            for pi in s3_perms:
                score = float(sum(np.dot(ref_C[r], Cs[pi[r]]) for r in range(3)))
                if score > best_score + 1e-12:
                    best_score = score
                    best_pi = pi
        perm_map[int(s_id)] = best_pi
        parity_map[int(s_id)] = s3_parities[best_pi]
        # Inverse map: raw state st = pi[r] -> aligned room r
        inv_pi = {best_pi[r]: r for r in range(3)}
        m = sci == s_id
        Sm = S[m]
        aligned[m] = np.vectorize(lambda x: inv_pi[int(x)], otypes=[np.int32])(Sm)

    return aligned, perm_map, parity_map


__all__ = [
    "CLEANROOM_SCIENCES",
    "FORBIDDEN_TAG_SUBSTRINGS",
    "FORBIDDEN_LOOKAHEAD_PHRASES",
    "build_closed_loop_state_sequence",
    "build_wave11_1_trajectories",
    "brownian_bridge_detrend",
    "align_discovery_train_s3_centroids",
]
