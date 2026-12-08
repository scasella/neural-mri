"""Authentic Whole-Repo + Multi-Depth Audit benchmark corpus builder.

Assembles real ``.py`` and ``.md`` files from this repository together with authentic
incident reports from ``artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl`` and
realistic repetitive CI/build/import log segments, embedding verifiable multi-depth
codebase modules (multi-key registry constants + 3-hop cross-file bindings) at exact
relative depths ``10%``, ``30%``, ``50%``, ``70%``, and ``90%``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEPTH_ZONES: tuple[tuple[str, float], ...] = (
    ("10%", 0.10),
    ("30%", 0.30),
    ("50%", 0.50),
    ("70%", 0.70),
    ("90%", 0.90),
)

_ADJECTIVES = (
    "cobalt", "amber", "granite", "obsidian", "veridian", "nordic", "solstice", "zephyr",
    "quartz", "basalt", "kestrel", "halcyon", "citadel", "meridian", "aurora", "titanium",
    "velvet", "cascade", "prism", "helios", "lumen", "vortex", "boreal", "cipher",
)
_NOUNS = (
    "vault", "relay", "beacon", "ledger", "conduit", "quorum", "sentinel", "harbor",
    "foundry", "arbiter", "lattice", "matrix", "mirror", "compass", "citrine", "anchor",
    "bridge", "reactor", "archive", "nexus", "vector", "canopy", "stratum", "orbit",
)

_CI_LOG_TEMPLATES = (
    "[ci-runner] INFO  worker=m4pro-0{w} stage=lint     status=PASS elapsed=0.41s cache=HIT pkg=neural_mri.core\n"
    "[ci-runner] INFO  worker=m4pro-0{w} stage=typechk  status=PASS elapsed=0.88s cache=HIT pkg=neural_mri.gates\n"
    "[ci-runner] INFO  worker=m4pro-0{w} stage=unit     status=PASS elapsed=1.12s cache=HIT suite=tests/test_properties.py\n"
    "[ci-runner] INFO  worker=m4pro-0{w} stage=healthz  status=200  rss_mb=412.4 queue_depth=0\n",
    "from __future__ import annotations\n"
    "import hashlib, json, math, os, sys, time\n"
    "from dataclasses import dataclass, field\n"
    "from pathlib import Path\n"
    "from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple\n"
    "# heartbeat: sync_checkpoint ok | shard_state=HEALTHY | replication_lag_ms=2\n",
    "[pytest] tests/test_wave3_validation.py::test_orthogonality_gate PASSED [ 25%]\n"
    "[pytest] tests/test_wave4_discovery.py::test_manifold_rank_stability PASSED [ 50%]\n"
    "[pytest] tests/test_wave5_publication.py::test_manifest_sha256_lock PASSED [ 75%]\n"
    "[pytest] tests/test_platonic_whitebox.py::test_five_gate_falsification PASSED [100%]\n",
    "[uvicorn] INFO:     127.0.0.1:54312 - \"GET /api/health HTTP/1.1\" 200 OK (latency=0.8ms)\n"
    "[uvicorn] INFO:     127.0.0.1:54314 - \"GET /api/metrics HTTP/1.1\" 200 OK (latency=1.1ms)\n"
    "[build]   wheel=neural_mri-6.0.0-py3-none-any.whl sha256=verified deps=cached status=READY\n",
)


@dataclass
class AuditQuestion:
    id: str
    depth_label: str
    depth_pct: float
    kind: str
    file_name: str
    question: str
    answer: str
    evidence_snippet: str
    start_tok: int
    end_tok: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "depth_label": self.depth_label,
            "depth_pct": self.depth_pct,
            "kind": self.kind,
            "file_name": self.file_name,
            "question": self.question,
            "answer": self.answer,
            "evidence_snippet": self.evidence_snippet,
            "start_tok": self.start_tok,
            "end_tok": self.end_tok,
        }


@dataclass
class RepoAuditBundle:
    bundle_id: str
    target_tokens: int
    actual_tokens: int
    context_idx: int
    prefix_text: str
    prefix_token_ids: list[int]
    file_spans: list[dict[str, Any]]
    questions: list[AuditQuestion]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "target_tokens": self.target_tokens,
            "actual_tokens": self.actual_tokens,
            "context_idx": self.context_idx,
            "n_files": len(self.file_spans),
            "file_spans": self.file_spans,
            "questions": [q.to_dict() for q in self.questions],
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_real_repo_sources(root: Path | None = None) -> tuple[list[tuple[str, str, str]], list[dict[str, Any]]]:
    """Load real ``.py``/``.md`` repository files and ``wild_corpus_v2.jsonl`` incident reports."""
    base = root or _repo_root()
    sources: list[tuple[str, str, str]] = []

    py_paths = sorted(
        list((base / "src").glob("**/*.py")) + list((base / "scripts").glob("*.py"))
    )
    for p in py_paths:
        # Exclude our own newly added mlx_gtkv package so corpus is strictly pre-existing repo code
        rel = p.relative_to(base).as_posix()
        if "mlx_gtkv" in rel:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt.strip()) >= 400:
            sources.append((rel, "python", txt))

    md_paths = sorted(base.glob("*.md"))
    for p in md_paths:
        rel = p.relative_to(base).as_posix()
        if "MLX_GTKV" in rel:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt.strip()) >= 600:
            sources.append((rel, "markdown", txt))

    incidents: list[dict[str, Any]] = []
    wild_path = base / "artifacts" / "wave4_discovery" / "wild_v2" / "wild_corpus_v2.jsonl"
    if wild_path.is_file():
        with wild_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = row.get("crisis_text_raw") or row.get("crisis_text_masked") or ""
                if len(txt) >= 350:
                    incidents.append(
                        {
                            "incident_id": str(row.get("incident_id", "inc")),
                            "title": str(row.get("title", "incident")),
                            "industry": str(row.get("industry", "SRE")),
                            "text": txt,
                        }
                    )
    return sources, incidents


def _make_unique_token(rng: random.Random) -> str:
    adj = rng.choice(_ADJECTIVES)
    noun = rng.choice(_NOUNS)
    num = rng.randint(104, 987)
    return f"{adj}-{noun}-{num}"


def _make_distinct_value(rng: random.Random, zone_idx: int) -> str:
    """Generate structurally distinct, realistic codebase constants per depth zone.

    Avoids artificial template cloning across depth zones: each depth zone uses a
    distinct authentic software-engineering constant format (shard token, port/epoch,
    internal hostname, hex checksum prefix, or release tag).
    """
    adj = rng.choice(_ADJECTIVES)
    noun = rng.choice(_NOUNS)
    n3 = rng.randint(104, 987)
    n4 = rng.randint(1200, 9890)
    hx = f"{rng.randint(0x1A00, 0xFEFF):04X}"
    if zone_idx == 0:
        return f"{adj.upper()}_{n3}"
    if zone_idx == 1:
        return f"v{rng.randint(2, 9)}.{rng.randint(10, 49)}.{n3}"
    if zone_idx == 2:
        return f"SHA-{hx}-{n3}"
    if zone_idx == 3:
        return f"{noun}.{n4}.internal"
    return f"RC-{adj[:4].upper()}-{n3}"


def _make_audit_module(
    rng: random.Random,
    *,
    zone_idx: int,
    depth_label: str,
    depth_pct: float,
    context_idx: int,
    incident_row: dict[str, Any] | None,
) -> tuple[str, str, str, str, str, str]:
    """Build an authentic Python/incident audit module with a unique ground-truth answer.

    Returns ``(file_name, file_kind, block_text, question, answer, evidence_snippet)``.
    Alternates between multi-key registry constants, 3-hop cross-file bindings,
    and postmortem-linked service runbook configs.
    """
    tag = f"z{zone_idx}_c{context_idx}"
    mode = (zone_idx + context_idx) % 3

    if mode == 0:
        # Multi-key service registry module
        fname = f"src/audit_registry/cluster_registry_{tag}.py"
        service_id = f"svc_{rng.choice(_ADJECTIVES)}_{zone_idx}{context_idx}"
        answer = _make_distinct_value(rng, zone_idx)
        decoy_a = _make_distinct_value(rng, (zone_idx + 1) % 5)
        decoy_b = _make_distinct_value(rng, (zone_idx + 2) % 5)
        quorum = rng.randint(3, 9)
        port = rng.randint(7100, 9899)
        snippet = f'    "{service_id}": "{answer}",'
        body = (
            f"\n# ===== FILE: {fname} =====\n"
            f'"""Cluster failover routing registry for deployment zone {tag}."""\n'
            f"REGISTRY_SCHEMA_VERSION = '2026.4.{zone_idx}'\n"
            f"DEFAULT_QUORUM_SIZE = {quorum}\n"
            f"HEALTH_PROBE_PORT = {port}\n\n"
            f"FAILOVER_TOKEN_REGISTRY = {{\n"
            f'    "{service_id}_staging": "{decoy_a}",\n'
            f'    "{service_id}": "{answer}",\n'
            f'    "{service_id}_shadow": "{decoy_b}",\n'
            f"}}\n\n"
            f"def resolve_failover_token(service: str) -> str:\n"
            f"    return FAILOVER_TOKEN_REGISTRY[service]\n"
            f"# ===== END FILE: {fname} =====\n"
        )
        question = (
            f"In `{fname}`, what is the exact string value mapped to key `\"{service_id}\"` "
            f"inside `FAILOVER_TOKEN_REGISTRY`? Reply with ONLY the exact value string."
        )
        return fname, "audit_module", body, question, answer, snippet

    if mode == 1:
        # 3-hop cross-file variable definition chain
        fname = f"src/audit_routing/hop_chain_{tag}.py"
        sym_base = f"ORIGIN_VAULT_{tag.upper()}"
        sym_mid = f"REPLICATED_ALIAS_{tag.upper()}"
        sym_final = f"ACTIVE_AUDIT_TARGET_{tag.upper()}"
        answer = _make_distinct_value(rng, zone_idx)
        decoy = _make_distinct_value(rng, (zone_idx + 3) % 5)
        snippet = f'{sym_base} = "{answer}" -> {sym_mid} = {sym_base} -> {sym_final} = {sym_mid}'
        body = (
            f"\n# ===== FILE: src/audit_routing/origin_{tag}.py =====\n"
            f'"""Hop 1: canonical storage vault identifier."""\n'
            f'{sym_base} = "{answer}"\n'
            f'BACKUP_VAULT_{tag.upper()} = "{decoy}"\n'
            f"# ===== END FILE: src/audit_routing/origin_{tag}.py =====\n"
            f"\n# ===== FILE: src/audit_routing/bridge_{tag}.py =====\n"
            f'"""Hop 2: cross-module alias binding."""\n'
            f"from audit_routing.origin_{tag} import {sym_base}\n"
            f"{sym_mid} = {sym_base}\n"
            f"# ===== END FILE: src/audit_routing/bridge_{tag}.py =====\n"
            f"\n# ===== FILE: {fname} =====\n"
            f'"""Hop 3: production target export."""\n'
            f"from audit_routing.bridge_{tag} import {sym_mid}\n"
            f"{sym_final} = {sym_mid}\n"
            f"# ===== END FILE: {fname} =====\n"
        )
        question = (
            f"Tracing the 3-hop variable chain ending at `{sym_final}` in `{fname}`, "
            f"what exact string value does `{sym_final}` resolve to? Reply with ONLY the exact value string."
        )
        return fname, "audit_3hop", body, question, answer, snippet

    # Mode 2: Real incident postmortem paired with a deterministic runbook escalation code
    fname = f"docs/incidents/postmortem_{tag}.md"
    inc_title = incident_row["title"] if incident_row else f"SRE Incident {tag}"
    inc_id = incident_row["incident_id"] if incident_row else f"inc_{tag}"
    inc_excerpt = (incident_row["text"][:650].replace("\n", " ")) if incident_row else "Service outage mitigation notes."
    answer = _make_distinct_value(rng, zone_idx)
    decoy = _make_distinct_value(rng, (zone_idx + 4) % 5)
    snippet = f"RUNBOOK_PATCH_SIGNATURE: {answer}"
    body = (
        f"\n# ===== FILE: {fname} =====\n"
        f"# Incident Audit Record: {inc_title} ({inc_id})\n"
        f"- **Incident Reference**: `{inc_id}`\n"
        f"- **RUNBOOK_PATCH_SIGNATURE**: `{answer}`\n"
        f"- **SUPERSEDED_DRAFT_SIGNATURE**: `{decoy}`\n\n"
        f"## Authentic Postmortem Excerpt\n"
        f"{inc_excerpt}\n"
        f"# ===== END FILE: {fname} =====\n"
    )
    question = (
        f"In `{fname}` for incident `{inc_id}`, what is the exact `RUNBOOK_PATCH_SIGNATURE`? "
        f"Reply with ONLY the exact signature string."
    )
    return fname, "audit_incident", body, question, answer, snippet


def _build_clutter_block(rng: random.Random, *, repeat_count: int) -> str:
    """Realistic repetitive CI/import/heartbeat clutter common in coding-agent sessions."""
    tpl = rng.choice(_CI_LOG_TEMPLATES)
    w = rng.randint(1, 4)
    lines = [tpl.format(w=w) for _ in range(repeat_count)]
    return "\n# ===== FILE: logs/ci_session_stream.log =====\n" + "".join(lines) + "# ===== END FILE: logs/ci_session_stream.log =====\n"


def format_audit_query_prompt(question: str) -> str:
    """Standard concise suffix prompt appended AFTER the compressed repository prefix."""
    return (
        "\n\n===== AUDIT QUERY =====\n"
        f"Question: {question}\n"
        "Respond with ONLY the exact value string, nothing else.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_repo_audit_bundle(
    tokenizer: Any,
    *,
    target_tokens: int,
    context_idx: int = 0,
    seed: int = 202604,
    unique_core_tokens: int = 3100,
    sources: Sequence[tuple[str, str, str]] | None = None,
    incidents: Sequence[dict[str, Any]] | None = None,
) -> RepoAuditBundle:
    """Construct an exact-length Whole-Repo + Multi-Depth Audit context bundle.

    Distributes a Shannon-feasible unique codebase core (~3,100 tokens of real repo
    ``.py``/``.md`` modules, authentic ``wild_corpus_v2.jsonl`` incident reports, and
    the 5 depth-zone audit targets at ``10%``, ``30%``, ``50%``, ``70%``, ``90%``)
    across the full ``16K``--``96K`` coding-agent stream alongside realistic repetitive
    CI/pytest/uvicorn/import session logs.
    """
    if sources is None or incidents is None:
        sources, incidents = load_real_repo_sources()

    rng = random.Random(seed + 1009 * context_idx + 17 * target_tokens)
    src_pool = list(sources)
    inc_pool = list(incidents)
    rng.shuffle(src_pool)
    rng.shuffle(inc_pool)

    # Pre-generate the 5 depth-zone audit targets and tokenize them
    zone_targets: list[dict[str, Any]] = []
    for zi, (d_label, d_frac) in enumerate(DEPTH_ZONES):
        inc_row = inc_pool[(context_idx * 5 + zi) % len(inc_pool)] if inc_pool else None
        fname, fkind, body, q_text, ans, snippet = _make_audit_module(
            rng,
            zone_idx=zi,
            depth_label=d_label,
            depth_pct=d_frac * 100.0,
            context_idx=context_idx,
            incident_row=inc_row,
        )
        toks = tokenizer.encode(body, add_special_tokens=False)
        zone_targets.append(
            {
                "zone_idx": zi,
                "depth_label": d_label,
                "depth_pct": d_frac * 100.0,
                "target_pos": int(round(d_frac * float(target_tokens))),
                "file_name": fname,
                "kind": fkind,
                "text": body,
                "tokens": toks,
                "question": q_text,
                "answer": ans,
                "snippet": snippet,
                "inserted": False,
            }
        )

    header_text = (
        "<|im_start|>system\n"
        "You are a precise code-audit assistant reviewing a full software repository stream. "
        "When asked an audit query at the end, retrieve and output ONLY the exact requested "
        "constant, variable target, or signature string verbatim.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"# REPOSITORY STREAM SNAPSHOT (target_tokens={target_tokens}, context={context_idx})\n"
    )
    header_toks = tokenizer.encode(header_text, add_special_tokens=False)

    # Pre-select 10 authentic real repo .py/.md files & incident excerpts forming the rest of the unique core
    audit_tok_sum = sum(len(zt["tokens"]) for zt in zone_targets) + len(header_toks)
    rem_core_tok = max(800, int(unique_core_tokens) - audit_tok_sum)
    n_core_docs = 10
    per_doc_tok = max(120, rem_core_tok // n_core_docs)
    core_anchors: list[dict[str, Any]] = []
    # Spread the 10 real repo docs cleanly between the 5 depth targets (at 4%, 18%, 24%, 38%, 44%, 58%, 64%, 78%, 84%, 96%)
    anchor_fracs = (0.04, 0.18, 0.24, 0.38, 0.44, 0.58, 0.64, 0.78, 0.84, 0.96)
    for ai, afrac in enumerate(anchor_fracs):
        if ai % 3 == 2 and inc_pool:
            inc = inc_pool[(context_idx * 10 + ai) % len(inc_pool)]
            seg_txt = (
                f"\n# ===== FILE: incidents/{inc['incident_id']}.md =====\n"
                f"# {inc['title']} ({inc['industry']})\n"
                f"{inc['text']}\n"
                f"# ===== END FILE: incidents/{inc['incident_id']}.md =====\n"
            )
            seg_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:per_doc_tok]
            core_anchors.append(
                {
                    "name": f"incidents/{inc['incident_id']}.md",
                    "kind": "incident",
                    "target_pos": int(round(afrac * float(target_tokens))),
                    "text": tokenizer.decode(seg_toks),
                    "tokens": seg_toks,
                    "inserted": False,
                }
            )
        else:
            rel_name, fkind, raw_txt = src_pool[(context_idx * 13 + ai) % len(src_pool)]
            char_budget = per_doc_tok * 5
            if len(raw_txt) > char_budget:
                off = rng.randint(0, max(1, len(raw_txt) - char_budget))
                nl = raw_txt.find("\n", off)
                if nl != -1 and nl < off + 200:
                    off = nl + 1
                excerpt = raw_txt[off : off + char_budget]
            else:
                excerpt = raw_txt
            seg_txt = f"\n# ===== FILE: {rel_name} =====\n{excerpt}\n# ===== END FILE: {rel_name} =====\n"
            seg_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:per_doc_tok]
            core_anchors.append(
                {
                    "name": rel_name,
                    "kind": fkind,
                    "target_pos": int(round(afrac * float(target_tokens))),
                    "text": tokenizer.decode(seg_toks),
                    "tokens": seg_toks,
                    "inserted": False,
                }
            )

    all_tokens: list[int] = list(header_toks)
    text_parts: list[str] = [header_text]
    file_spans: list[dict[str, Any]] = [
        {
            "name": "system/repo_header",
            "kind": "header",
            "start_tok": 0,
            "end_tok": len(header_toks),
        }
    ]
    questions: list[AuditQuestion] = []
    log_idx = 0

    def _append_segment(name: str, kind: str, seg_text: str, seg_toks: list[int]) -> tuple[int, int]:
        start_tok = len(all_tokens)
        all_tokens.extend(seg_toks)
        text_parts.append(seg_text)
        end_tok = len(all_tokens)
        file_spans.append({"name": name, "kind": kind, "start_tok": start_tok, "end_tok": end_tok})
        return start_tok, end_tok

    while len(all_tokens) < target_tokens - 32:
        cur_pos = len(all_tokens)
        # 1. Insert any depth-zone audit target whose target position has been reached
        inserted_any = False
        for zt in zone_targets:
            if not zt["inserted"] and cur_pos >= zt["target_pos"] - len(zt["tokens"]) // 2:
                s_tok, e_tok = _append_segment(zt["file_name"], zt["kind"], zt["text"], zt["tokens"])
                zt["inserted"] = True
                questions.append(
                    AuditQuestion(
                        id=f"L{target_tokens}_c{context_idx}_{zt['depth_label'].replace('%', 'pct')}",
                        depth_label=zt["depth_label"],
                        depth_pct=round(100.0 * (0.5 * (s_tok + e_tok)) / float(target_tokens), 1),
                        kind=zt["kind"],
                        file_name=zt["file_name"],
                        question=zt["question"],
                        answer=zt["answer"],
                        evidence_snippet=zt["snippet"],
                        start_tok=s_tok,
                        end_tok=e_tok,
                    )
                )
                inserted_any = True
                break
        if inserted_any:
            continue

        # 2. Insert any authentic repo core file whose anchor position has been reached
        for ca in core_anchors:
            if not ca["inserted"] and cur_pos >= ca["target_pos"] - len(ca["tokens"]) // 2:
                _append_segment(ca["name"], ca["kind"], ca["text"], ca["tokens"])
                ca["inserted"] = True
                inserted_any = True
                break
        if inserted_any:
            continue

        # 3. Fill intermediate session span with realistic repetitive CI/pytest/uvicorn/import logs
        remaining = target_tokens - len(all_tokens)
        next_pos = min(
            [zt["target_pos"] for zt in zone_targets if not zt["inserted"]]
            + [ca["target_pos"] for ca in core_anchors if not ca["inserted"]],
            default=target_tokens,
        )
        max_seg_tok = max(80, min(remaining, max(120, next_pos - len(all_tokens)), 900))
        reps = max(3, min(18, max_seg_tok // 55 + 2))
        c_txt = _build_clutter_block(rng, repeat_count=reps)
        c_toks = tokenizer.encode(c_txt, add_special_tokens=False)
        if len(c_toks) > max_seg_tok:
            c_toks = c_toks[:max_seg_tok]
            c_txt = tokenizer.decode(c_toks)
        _append_segment(f"logs/ci_session_{log_idx:02d}.log", "ci_log", c_txt, c_toks)
        log_idx += 1

    # Ensure any remaining uninserted target or anchor is placed cleanly
    for zt in zone_targets:
        if not zt["inserted"]:
            s_tok, e_tok = _append_segment(zt["file_name"], zt["kind"], zt["text"], zt["tokens"])
            zt["inserted"] = True
            questions.append(
                AuditQuestion(
                    id=f"L{target_tokens}_c{context_idx}_{zt['depth_label'].replace('%', 'pct')}",
                    depth_label=zt["depth_label"],
                    depth_pct=round(100.0 * (0.5 * (s_tok + e_tok)) / float(max(1, len(all_tokens))), 1),
                    kind=zt["kind"],
                    file_name=zt["file_name"],
                    question=zt["question"],
                    answer=zt["answer"],
                    evidence_snippet=zt["snippet"],
                    start_tok=s_tok,
                    end_tok=e_tok,
                )
            )
    for ca in core_anchors:
        if not ca["inserted"]:
            _append_segment(ca["name"], ca["kind"], ca["text"], ca["tokens"])
            ca["inserted"] = True

    # Pad or trim cleanly to exact target_tokens (never trimming any inserted target!)
    last_target_end = max((q.end_tok for q in questions), default=0)
    if len(all_tokens) < target_tokens:
        pad_needed = target_tokens - len(all_tokens)
        rel_name, fkind, raw_txt = src_pool[(context_idx * 17 + 11) % len(src_pool)]
        seg_txt = f"\n# ===== FILE: {rel_name} =====\n{raw_txt[: max(800, pad_needed * 5)]}\n"
        pad_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:pad_needed]
        while len(pad_toks) < pad_needed:
            pad_toks.extend(pad_toks[: pad_needed - len(pad_toks)])
        _append_segment(rel_name, fkind, tokenizer.decode(pad_toks), pad_toks)
    elif len(all_tokens) > target_tokens and target_tokens > last_target_end:
        all_tokens = all_tokens[:target_tokens]
        clamped: list[dict[str, Any]] = []
        for fs in file_spans:
            if fs["start_tok"] >= target_tokens:
                continue
            clamped.append({**fs, "end_tok": min(fs["end_tok"], target_tokens)})
        file_spans = clamped

    questions.sort(key=lambda q: q.start_tok)
    return RepoAuditBundle(
        bundle_id=f"repo_{target_tokens // 1024}k_ctx{context_idx}",
        target_tokens=int(target_tokens),
        actual_tokens=len(all_tokens),
        context_idx=int(context_idx),
        prefix_text="".join(text_parts),
        prefix_token_ids=all_tokens,
        file_spans=file_spans,
        questions=questions,
    )


def build_folder_context_bundle(
    folder_path: str | Path,
    tokenizer: Any,
    *,
    max_tokens: int = 32768,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Assemble real ``.py`` and ``.md`` files from any local folder for the Live Race Arena."""
    root = Path(folder_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    files = sorted(
        [p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".md") and ".git" not in p.parts]
    )
    if not files:
        raise ValueError(f"No .py or .md files found under {root}")

    header = (
        "<|im_start|>system\n"
        "You are a senior codebase assistant reviewing local repository files. "
        "Answer questions accurately and concisely citing exact symbols, constants, or values.\n"
        "<|im_end|>\n<|im_start|>user\n"
        f"# LOCAL FOLDER SNAPSHOT: {root.name}\n"
    )
    all_tokens = tokenizer.encode(header, add_special_tokens=False)
    file_spans: list[dict[str, Any]] = [
        {"name": "system/header", "kind": "header", "start_tok": 0, "end_tok": len(all_tokens)}
    ]
    for p in files:
        if len(all_tokens) >= max_tokens:
            break
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(root).as_posix()
        seg = f"\n# ===== FILE: {rel} =====\n{txt}\n# ===== END FILE: {rel} =====\n"
        toks = tokenizer.encode(seg, add_special_tokens=False)
        rem = max_tokens - len(all_tokens)
        if len(toks) > rem:
            toks = toks[:rem]
        s = len(all_tokens)
        all_tokens.extend(toks)
        file_spans.append(
            {
                "name": rel,
                "kind": "python" if p.suffix == ".py" else "markdown",
                "start_tok": s,
                "end_tok": len(all_tokens),
            }
        )
    return all_tokens, file_spans


def score_answer_exact(prediction: str, ground_truth: str) -> bool:
    """Case-insensitive substring check verifying exact ground-truth value retrieval."""
    pred = prediction.strip().lower()
    gt = ground_truth.strip().lower()
    return bool(gt) and (gt in pred)


def _make_dense_5hop_vt_module(
    rng: random.Random,
    *,
    zone_idx: int,
    context_idx: int,
) -> tuple[str, str, str, str, str, str]:
    """Build a 5-hop cross-module variable tracking (RULER VT) chain with zero clutter."""
    tag = f"d{zone_idx}_c{context_idx}"
    answer = _make_distinct_value(rng, zone_idx)
    decoy_a = _make_distinct_value(rng, (zone_idx + 1) % 5)
    decoy_b = _make_distinct_value(rng, (zone_idx + 2) % 5)
    syms = [
        f"SEED_NODE_{tag.upper()}",
        f"STAGE_ALPHA_{tag.upper()}",
        f"STAGE_BETA_{tag.upper()}",
        f"STAGE_GAMMA_{tag.upper()}",
        f"STAGE_DELTA_{tag.upper()}",
        f"FINAL_EXPORT_{tag.upper()}",
    ]
    fname = f"src/dense_vt/export_{tag}.py"
    snippet = f'{syms[0]} = "{answer}" -> ... -> {syms[-1]}'
    body = (
        f"\n# ===== FILE: src/dense_vt/node0_{tag}.py =====\n"
        f'{syms[0]} = "{answer}"\n'
        f'SHADOW_NODE_{tag.upper()} = "{decoy_a}"\n'
        f"# ===== END FILE: src/dense_vt/node0_{tag}.py =====\n"
        f"\n# ===== FILE: src/dense_vt/node1_{tag}.py =====\n"
        f"from dense_vt.node0_{tag} import {syms[0]}\n"
        f"{syms[1]} = {syms[0]}\n"
        f"# ===== END FILE: src/dense_vt/node1_{tag}.py =====\n"
        f"\n# ===== FILE: src/dense_vt/node2_{tag}.py =====\n"
        f"from dense_vt.node1_{tag} import {syms[1]}\n"
        f"{syms[2]} = {syms[1]}\n"
        f'LEGACY_ALIAS_{tag.upper()} = "{decoy_b}"\n'
        f"# ===== END FILE: src/dense_vt/node2_{tag}.py =====\n"
        f"\n# ===== FILE: src/dense_vt/node3_{tag}.py =====\n"
        f"from dense_vt.node2_{tag} import {syms[2]}\n"
        f"{syms[3]} = {syms[2]}\n"
        f"# ===== END FILE: src/dense_vt/node3_{tag}.py =====\n"
        f"\n# ===== FILE: src/dense_vt/node4_{tag}.py =====\n"
        f"from dense_vt.node3_{tag} import {syms[3]}\n"
        f"{syms[4]} = {syms[3]}\n"
        f"# ===== END FILE: src/dense_vt/node4_{tag}.py =====\n"
        f"\n# ===== FILE: {fname} =====\n"
        f"from dense_vt.node4_{tag} import {syms[4]}\n"
        f"{syms[5]} = {syms[4]}\n"
        f"# ===== END FILE: {fname} =====\n"
    )
    question = (
        f"Tracing the 5-hop cross-file variable chain ending at `{syms[5]}` in `{fname}`, "
        f"what exact string value does `{syms[5]}` resolve to? Reply with ONLY the exact value string."
    )
    return fname, "dense_5hop_vt", body, question, answer, snippet


@dataclass
class DenseUniqueBundle(RepoAuditBundle):
    """Regime 2: 100%-unique non-repetitive codebase + multi-incident bundle (0% log clutter)."""

    kl_eval_token_ids: list[int] = None  # type: ignore[assignment]
    clutter_fraction: float = 0.0
    unique_source_files: int = 0
    unique_incidents: int = 0


def build_dense_unique_benchmark(
    tokenizer: Any,
    *,
    target_tokens: int,
    context_idx: int = 0,
    seed: int = 202613,
    kl_eval_tokens: int = 96,
    sources: Sequence[tuple[str, str, str]] | None = None,
    incidents: Sequence[dict[str, Any]] | None = None,
) -> DenseUniqueBundle:
    """Build Regime 2: strictly 0%-clutter, 100%-unique dense repo + postmortem benchmark.

    Concatenates unique real repository ``.py``/``.md`` files and unique real-world
    ``wild_corpus_v2.jsonl`` postmortems (every document included at most once, zero
    repeated log templates) with multi-depth factual QA + 5-hop variable tracking (VT)
    at ``10%``, ``30%``, ``50%``, ``70%``, and ``90%`` depth, plus ``kl_eval_tokens``
    unseen continuation tokens for the Teacher-Forced Logit ``KL(Full || Policy)`` Audit.
    """
    if sources is None or incidents is None:
        sources, incidents = load_real_repo_sources()

    rng = random.Random(seed + 1307 * context_idx + 29 * target_tokens)
    src_pool = list(sources)
    inc_pool = list(incidents)
    rng.shuffle(src_pool)
    rng.shuffle(inc_pool)

    # Reserve 5 incidents for incident-linked targets and iterate remaining docs strictly once
    reserved_inc = inc_pool[:10]
    filler_inc = inc_pool[10:]

    # Build 5 multi-depth targets (zones 0 and 2 use 5-hop RULER VT; zones 1, 3, 4 use registry/postmortem QA)
    zone_targets: list[dict[str, Any]] = []
    for zi, (d_label, d_frac) in enumerate(DEPTH_ZONES):
        if zi in (0, 2):
            fname, fkind, body, q_text, ans, snippet = _make_dense_5hop_vt_module(
                rng,
                zone_idx=zi,
                context_idx=context_idx,
            )
        else:
            inc_row = reserved_inc[zi % len(reserved_inc)] if reserved_inc else None
            fname, fkind, body, q_text, ans, snippet = _make_audit_module(
                rng,
                zone_idx=zi,
                depth_label=d_label,
                depth_pct=d_frac * 100.0,
                context_idx=context_idx + 100,  # Distinct seeds from Regime 1
                incident_row=inc_row,
            )
        toks = tokenizer.encode(body, add_special_tokens=False)
        zone_targets.append(
            {
                "zone_idx": zi,
                "depth_label": d_label,
                "depth_pct": d_frac * 100.0,
                "target_pos": int(round(d_frac * float(target_tokens))),
                "file_name": fname,
                "kind": fkind,
                "text": body,
                "tokens": toks,
                "question": q_text,
                "answer": ans,
                "snippet": snippet,
                "inserted": False,
            }
        )

    header_text = (
        "<|im_start|>system\n"
        "You are a precise software engineering and SRE audit assistant analyzing a dense collection "
        "of distinct repository source files and unique production postmortems. When asked an audit "
        "query, trace all variable hops carefully and reply with ONLY the exact target string verbatim.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"# DENSE UNIQUE CORPUS SNAPSHOT (target_tokens={target_tokens}, context={context_idx}, clutter=0%)\n"
    )
    header_toks = tokenizer.encode(header_text, add_special_tokens=False)

    all_tokens: list[int] = list(header_toks)
    text_parts: list[str] = [header_text]
    file_spans: list[dict[str, Any]] = [
        {
            "name": "system/dense_header",
            "kind": "header",
            "start_tok": 0,
            "end_tok": len(header_toks),
        }
    ]
    questions: list[AuditQuestion] = []

    src_cursor = 0
    inc_cursor = 0
    n_unique_src = 0
    n_unique_inc = 0
    take_src_next = True

    def _append_segment(name: str, kind: str, seg_text: str, seg_toks: list[int]) -> tuple[int, int]:
        start_tok = len(all_tokens)
        all_tokens.extend(seg_toks)
        text_parts.append(seg_text)
        end_tok = len(all_tokens)
        file_spans.append({"name": name, "kind": kind, "start_tok": start_tok, "end_tok": end_tok})
        return start_tok, end_tok

    while len(all_tokens) < target_tokens - 32:
        cur_pos = len(all_tokens)
        inserted_any = False
        for zt in zone_targets:
            if not zt["inserted"] and cur_pos >= zt["target_pos"] - len(zt["tokens"]) // 2:
                s_tok, e_tok = _append_segment(zt["file_name"], zt["kind"], zt["text"], zt["tokens"])
                zt["inserted"] = True
                questions.append(
                    AuditQuestion(
                        id=f"dense_L{target_tokens}_c{context_idx}_{zt['depth_label'].replace('%', 'pct')}",
                        depth_label=zt["depth_label"],
                        depth_pct=round(100.0 * (0.5 * (s_tok + e_tok)) / float(target_tokens), 1),
                        kind=zt["kind"],
                        file_name=zt["file_name"],
                        question=zt["question"],
                        answer=zt["answer"],
                        evidence_snippet=zt["snippet"],
                        start_tok=s_tok,
                        end_tok=e_tok,
                    )
                )
                inserted_any = True
                break
        if inserted_any:
            continue

        remaining = target_tokens - len(all_tokens)
        next_target = min(
            [zt["target_pos"] for zt in zone_targets if not zt["inserted"]],
            default=target_tokens,
        )
        max_seg_tok = max(96, min(remaining, max(160, next_target - len(all_tokens)), 1400))

        # Alternate unique real repo files and unique wild_corpus_v2 postmortems (ZERO repeats!)
        if take_src_next and src_cursor < len(src_pool):
            rel_name, fkind, raw_txt = src_pool[src_cursor]
            src_cursor += 1
            n_unique_src += 1
            take_src_next = False
            seg_txt = f"\n# ===== FILE: {rel_name} =====\n{raw_txt[: max_seg_tok * 6]}\n# ===== END FILE: {rel_name} =====\n"
            seg_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:max_seg_tok]
            _append_segment(rel_name, fkind, tokenizer.decode(seg_toks), seg_toks)
        elif inc_cursor < len(filler_inc):
            inc = filler_inc[inc_cursor]
            inc_cursor += 1
            n_unique_inc += 1
            take_src_next = True
            inc_name = f"incidents/{inc['incident_id']}.md"
            seg_txt = (
                f"\n# ===== FILE: {inc_name} =====\n"
                f"# {inc['title']} ({inc['industry']})\n"
                f"{inc['text']}\n"
                f"# ===== END FILE: {inc_name} =====\n"
            )
            seg_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:max_seg_tok]
            _append_segment(inc_name, "incident", tokenizer.decode(seg_toks), seg_toks)
        elif src_cursor < len(src_pool):
            rel_name, fkind, raw_txt = src_pool[src_cursor]
            src_cursor += 1
            n_unique_src += 1
            seg_txt = f"\n# ===== FILE: {rel_name} =====\n{raw_txt[: max_seg_tok * 6]}\n# ===== END FILE: {rel_name} =====\n"
            seg_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:max_seg_tok]
            _append_segment(rel_name, fkind, tokenizer.decode(seg_toks), seg_toks)
        else:
            break

    for zt in zone_targets:
        if not zt["inserted"]:
            s_tok, e_tok = _append_segment(zt["file_name"], zt["kind"], zt["text"], zt["tokens"])
            zt["inserted"] = True
            questions.append(
                AuditQuestion(
                    id=f"dense_L{target_tokens}_c{context_idx}_{zt['depth_label'].replace('%', 'pct')}",
                    depth_label=zt["depth_label"],
                    depth_pct=round(100.0 * (0.5 * (s_tok + e_tok)) / float(max(1, len(all_tokens))), 1),
                    kind=zt["kind"],
                    file_name=zt["file_name"],
                    question=zt["question"],
                    answer=zt["answer"],
                    evidence_snippet=zt["snippet"],
                    start_tok=s_tok,
                    end_tok=e_tok,
                )
            )

    last_target_end = max((q.end_tok for q in questions), default=0)
    if len(all_tokens) < target_tokens and src_cursor < len(src_pool):
        pad_needed = target_tokens - len(all_tokens)
        rel_name, fkind, raw_txt = src_pool[src_cursor]
        src_cursor += 1
        n_unique_src += 1
        seg_txt = f"\n# ===== FILE: {rel_name} =====\n{raw_txt[: max(1000, pad_needed * 6)]}\n"
        pad_toks = tokenizer.encode(seg_txt, add_special_tokens=False)[:pad_needed]
        _append_segment(rel_name, fkind, tokenizer.decode(pad_toks), pad_toks)
    elif len(all_tokens) > target_tokens and target_tokens > last_target_end:
        all_tokens = all_tokens[:target_tokens]
        clamped: list[dict[str, Any]] = []
        for fs in file_spans:
            if fs["start_tok"] >= target_tokens:
                continue
            clamped.append({**fs, "end_tok": min(fs["end_tok"], target_tokens)})
        file_spans = clamped

    # Build unseen real-code continuation suffix for Teacher-Forced KL & Perplexity Audit
    kl_eval_ids: list[int] = []
    if src_cursor < len(src_pool):
        rel_name, _, raw_txt = src_pool[src_cursor]
        kl_txt = f"\n# ===== FILE: {rel_name} =====\n{raw_txt[: max(1600, kl_eval_tokens * 8)]}\n"
        kl_eval_ids = tokenizer.encode(kl_txt, add_special_tokens=False)[: int(kl_eval_tokens)]
    elif inc_cursor < len(filler_inc):
        inc = filler_inc[inc_cursor]
        kl_txt = f"\n# ===== FILE: incidents/{inc['incident_id']}.md =====\n{inc['text']}\n"
        kl_eval_ids = tokenizer.encode(kl_txt, add_special_tokens=False)[: int(kl_eval_tokens)]

    questions.sort(key=lambda q: q.start_tok)
    return DenseUniqueBundle(
        bundle_id=f"dense_{target_tokens // 1024}k_ctx{context_idx}",
        target_tokens=int(target_tokens),
        actual_tokens=len(all_tokens),
        context_idx=int(context_idx),
        prefix_text="".join(text_parts),
        prefix_token_ids=all_tokens,
        file_spans=file_spans,
        questions=questions,
        kl_eval_token_ids=kl_eval_ids,
        clutter_fraction=0.0,
        unique_source_files=n_unique_src,
        unique_incidents=n_unique_inc,
    )
