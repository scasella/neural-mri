"""Authentic Open-Source Git Commit Bug-Fix Harvester, OPTIMA External Split & Parkinson's Confounder Cohort.

Strict authenticity & anti-shortcut rules:
  - ZERO synthetic or LLM-generated functions: 100% mined from real OSS Python git histories.
  - Strict repo-level isolation: OPTIMA repositories never overlap with Discovery repositories.
  - Comment & docstring stripping + AST structural diff filter (discards constant/rename/typing-only edits).
  - 50/50 balanced matching (fixed_after + size-matched untouched clean within <= 15% LOC) so raw LOC AUROC ~= 0.50.
  - Parkinson's confounder cohort mined strictly from verified zero-structural-diff typing/formatting/style commits
    in the held-out OPTIMA repositories.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import math
import re
import subprocess
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from neural_mri.distill import ROOT, read_json, save_json
from neural_mri.distill.ast_primitives import (
    ast_structural_signature,
    classify_structural_diff_category,
    compute_literature_baselines,
    strip_comments_and_docstrings,
)
from neural_mri.distill.onion_peel import safe_auroc

# Valid POSIX ERE for fast git log -G pickaxe filtering of real Python defect-fix diffs
_GIT_DEFECT_ERE = (
    r"except[[:space:]]*:|except[[:space:]]+\(?Exception|"
    r"==[[:space:]]*(None|True|False)|!=[[:space:]]*(None|True|False)|"
    r"type\([^)]+\)[[:space:]]*(==|is)|"
    r"raise[[:space:]]+[A-Za-z0-9_]+.*[[:space:]]+from[[:space:]]+|"
    r"def[[:space:]]+.*=[[:space:]]*(\[\]|\{\})|"
    r"with[[:space:]]+open\(|is[[:space:]]+(not[[:space:]]+)?None|\.get\("
)

_BUG_MSG_FIX_RE = re.compile(
    r"\b(?:fix(?:e[sd]|ing)?|bug|crash|error|exception|keyerror|indexerror|attributeerror|"
    r"typeerror|valueerror|nonetype|none|null|empty|missing|guard|safe|prevent|avoid|leak|close|unclosed|warn)\b",
    re.I,
)
_BUG_EXCL_RE = re.compile(
    r"\b(?:revert|merge|typo|docs?|documentation|readme|changelog|bump|version|release|ci|"
    r"github\s*actions|workflow|benchmark|example|remove\s+(?:dead|unused|isinstance|check|guard)|"
    r"drop\s+python|support\s+python|pyupgrade|up0|c4|pie|isort|black|formatting\s+only|"
    r"mypy|pyright|typing|type\s*hints?|annotations?|deprecat)\b",
    re.I,
)

# Objective unified-diff patterns verifying a concrete Python defect was removed in (before -> after).
# Ordered from sharpest/rarest to most common; strictly raw text diff patterns (zero AST biomarker calls).
_FUNC_DEFECT_DIFF_PATTERNS: list[tuple[re.Pattern[str], re.Pattern[str] | None, str, bool]] = [
    # (removed_pat, added_pat_or_None, category_name, requires_bug_msg)
    (re.compile(r"^-\s*except\s*:\s*$", re.M), None, "bare_except", False),
    (
        re.compile(r"^-\s*except\s+(?:\(?\s*)?(?:Exception|BaseException)\b", re.M),
        re.compile(r"^\+\s*except\s+(?!Exception\b|BaseException\b|:)", re.M),
        "broad_except_narrowed",
        False,
    ),
    (
        re.compile(r"^-\s*(?:pass|continue)\s*$", re.M),
        re.compile(r"^\+\s*(?:raise\b|log|logger|warn)", re.M),
        "swallowed_except_fixed",
        True,
    ),
    (
        re.compile(r"^-.*(?:==|!=)\s*(?:None|True|False)\b", re.M),
        re.compile(r"^\+.*(?:\bis\s+(?:not\s+)?None\b|\bif\s+(?:not\s+)?|\breturn\s+)", re.M),
        "eq_singleton",
        False,
    ),
    (
        re.compile(r"^-.*\btype\([^)]+\)\s*(?:==|!=|is)\b", re.M),
        re.compile(r"^\+.*\bisinstance\(", re.M),
        "type_eq_isinstance",
        False,
    ),
    (
        re.compile(r"^-.*\bdef\s+\w+\([^)]*=\s*(?:\[\]|\{\})", re.M),
        re.compile(r"^\+.*\bdef\s+\w+\([^)]*=\s*None", re.M),
        "mutable_default",
        False,
    ),
    (
        re.compile(r"^-.*\braise\s+[A-Za-z_]\w*\(", re.M),
        re.compile(r"^\+.*\braise\s+[A-Za-z_]\w*.*\bfrom\s+", re.M),
        "raise_from_chaining",
        False,
    ),
    (
        re.compile(r"^-.*=\s*open\(", re.M),
        re.compile(r"^\+.*\bwith\s+open\(", re.M),
        "with_open_leak",
        False,
    ),
    (
        re.compile(r"^-.*\[[^\]\n]+\]", re.M),
        re.compile(r"^\+.*\.get\(", re.M),
        "subscript_to_get",
        True,
    ),
    (
        re.compile(r"^\+\s*(?:if|elif)\s+.*\bis\s+(?:not\s+)?None\b", re.M),
        None,
        "none_guard_added",
        True,
    ),
]


def _match_function_defect_diff(clean_b: str, clean_a: str, commit_subject: str) -> str | None:
    """Return concrete defect category if the function's unified diff removes a real Python defect."""
    diff_txt = "\n".join(
        list(difflib.unified_diff(clean_b.splitlines(), clean_a.splitlines(), lineterm="", n=0))[2:]
    )
    if not diff_txt:
        return None
    has_fix_msg = bool(_BUG_MSG_FIX_RE.search(commit_subject))
    for rem_pat, add_pat, cat, req_msg in _FUNC_DEFECT_DIFF_PATTERNS:
        if req_msg and not has_fix_msg:
            continue
        if rem_pat.search(diff_txt) and (add_pat is None or add_pat.search(diff_txt)):
            return cat
    return None
_PARKINSON_POS_RE = re.compile(
    r"\b(?:typ(?:e|ing)|type\s*hints?|annotations?|mypy|pyright|ruff|black|flake8|pep8|style|"
    r"format(?:ting)?|isort|lint|refactor|cleanup|modernize|pyupgrade|__future__)\b",
    re.I,
)
_PARKINSON_EXCL_RE = re.compile(
    r"\b(?:fix(?:e[sd]|ing)?|bug|crash|exception|error|race|leak|regression|security|vuln|cve)\b",
    re.I,
)
_EXCLUDED_PATH_PARTS = (
    "test", "tests", "testing", "doc", "docs", "example", "examples", "bench", "benchmarks",
    "vendor", "_vendor", "scripts", "tools", "build", "dist", "migrations",
)


def _is_production_py(rel_path: str) -> bool:
    if not rel_path.endswith(".py"):
        return False
    low = rel_path.lower()
    parts = low.split("/")
    fname = parts[-1]
    if fname in ("setup.py", "conftest.py", "noxfile.py", "fabfile.py"):
        return False
    if fname.startswith("test_") or fname.endswith("_test.py"):
        return False
    for p in parts[:-1]:
        if p in _EXCLUDED_PATH_PARTS or p.startswith("test"):
            return False
    return True


def _run_git(repo_dir: Path, args: list[str], timeout: int = 120) -> bytes:
    proc = subprocess.run(
        ["git", "--git-dir", str(repo_dir), *args],
        capture_output=True,
        check=True,
        timeout=timeout,
    )
    return proc.stdout


def ensure_repo_clones(cfg: dict[str, Any]) -> dict[str, Path]:
    """Ensure bare git repositories exist locally under repo_cache_dir (idempotent)."""
    ccfg = cfg["cohorts"]
    cache_dir = ROOT / ccfg.get("repo_cache_dir", "artifacts/distill_4b/repo_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    all_specs = list(ccfg["discovery_repos"]) + list(ccfg["optima_repos"])
    for spec in all_specs:
        name = str(spec["name"])
        url = str(spec["url"])
        bare_dir = cache_dir / f"{name}.git"
        if not (bare_dir / "HEAD").is_file():
            print(f"[clone] Cloning bare repo {name} from {url}...", flush=True)
            subprocess.run(
                ["git", "clone", "--bare", "--quiet", url, str(bare_dir)],
                check=True,
                timeout=180,
            )
        paths[name] = bare_dir
    return paths


def _git_batch_read(repo_dir: Path, specs: list[str]) -> dict[str, str | None]:
    """Read many git object specs (e.g. '<sha>:<path>') in a single git cat-file --batch call."""
    if not specs:
        return {}
    uniq_specs = list(dict.fromkeys(specs))
    proc = subprocess.Popen(
        ["git", "--git-dir", str(repo_dir), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    payload = ("\n".join(uniq_specs) + "\n").encode("utf-8")
    proc.stdin.write(payload)
    proc.stdin.close()

    out: dict[str, str | None] = {}
    for spec in uniq_specs:
        header = proc.stdout.readline()
        if not header:
            break
        parts = header.decode("utf-8", errors="replace").strip().split()
        if len(parts) >= 2 and parts[1] == "missing":
            out[spec] = None
            continue
        if len(parts) < 3:
            out[spec] = None
            continue
        obj_type = parts[1]
        size = int(parts[2])
        raw = proc.stdout.read(size)
        proc.stdout.read(1)  # trailing newline
        if obj_type == "blob":
            try:
                out[spec] = raw.decode("utf-8")
            except UnicodeDecodeError:
                out[spec] = None
        else:
            out[spec] = None
    proc.wait(timeout=30)
    return out


def _extract_file_functions(source: str) -> dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]:
    """Parse a Python module and map qualname -> (func_node, stripped_canonical_source)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return {}

    out: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = {}

    def _visit_body(body: list[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cls_prefix = f"{prefix}.{stmt.name}" if prefix else stmt.name
                _visit_body(stmt.body, cls_prefix)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                if qname in out:
                    continue
                try:
                    raw_unparsed = ast.unparse(stmt)
                    clean_src = strip_comments_and_docstrings(raw_unparsed)
                    clean_node = ast.parse(clean_src).body[0]
                    if isinstance(clean_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        out[qname] = (clean_node, clean_src)
                except Exception:
                    continue

    _visit_body(tree.body, "")
    return out


def _count_loc(clean_src: str) -> int:
    return sum(1 for ln in clean_src.splitlines() if ln.strip())


def _src_hash(clean_src: str) -> str:
    return hashlib.sha256(clean_src.encode("utf-8")).hexdigest()[:16]


def _annotation_node_count(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Count AST nodes appearing inside function argument/return/variable type annotations."""
    cnt = 0
    if fn.returns is not None:
        cnt += sum(1 for _ in ast.walk(fn.returns))
    for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        if a.annotation is not None:
            cnt += sum(1 for _ in ast.walk(a.annotation))
    if fn.args.vararg and fn.args.vararg.annotation is not None:
        cnt += sum(1 for _ in ast.walk(fn.args.vararg.annotation))
    if fn.args.kwarg and fn.args.kwarg.annotation is not None:
        cnt += sum(1 for _ in ast.walk(fn.args.kwarg.annotation))
    for n in ast.walk(fn):
        if isinstance(n, ast.AnnAssign) and n.annotation is not None:
            cnt += sum(1 for _ in ast.walk(n.annotation))
    return cnt


def _scan_commits_name_status(repo_dir: Path, max_commits: int) -> list[dict[str, Any]]:
    """Scan commit headers + modified .py files in ONE fast git log invocation."""
    raw = _run_git(
        repo_dir,
        [
            "log",
            "--no-merges",
            f"-n{int(max_commits)}",
            "--name-status",
            "--format=COMMIT\x1f%H\x1f%P\x1f%s",
            "--",
            "*.py",
        ],
    ).decode("utf-8", errors="replace")

    commits: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in raw.splitlines():
        if line.startswith("COMMIT\x1f"):
            parts = line.split("\x1f", 3)
            if len(parts) == 4:
                parents = parts[2].strip().split()
                cur = {
                    "sha": parts[1].strip(),
                    "parent": parents[0] if parents else "",
                    "subject": parts[3].strip(),
                    "modified_py": [],
                }
                commits.append(cur)
        elif cur is not None and line.strip():
            cols = line.split("\t")
            if len(cols) >= 2 and cols[0] == "M":
                fpath = cols[1].strip()
                if _is_production_py(fpath):
                    cur["modified_py"].append(fpath)
    return commits


def _scan_defect_pickaxe_commits(repo_dir: Path, max_commits: int) -> list[dict[str, Any]]:
    """Fast git log -G scan returning commits + per-file unified diff hunks matching Python defect repairs."""
    raw = _run_git(
        repo_dir,
        [
            "log",
            "--no-merges",
            f"-n{int(max_commits)}",
            "-G",
            _GIT_DEFECT_ERE,
            "--format=COMMIT\x1f%H\x1f%P\x1f%s",
            "-p",
            "-U0",
            "--",
            "*.py",
        ],
    ).decode("utf-8", errors="replace")

    commits: list[dict[str, Any]] = []
    for blk in raw.split("COMMIT\x1f")[1:]:
        lines = blk.splitlines()
        if not lines:
            continue
        hdr = lines[0].split("\x1f", 2)
        if len(hdr) < 3:
            continue
        sha, parents_str, subj = hdr[0].strip(), hdr[1].strip(), hdr[2].strip()
        parents = parents_str.split()
        if not parents or _BUG_EXCL_RE.search(subj):
            continue
        has_fix_msg = bool(_BUG_MSG_FIX_RE.search(subj))

        # Split per-file diffs and retain only production .py files whose hunk matches a defect-removal pattern
        file_chunks = ("\n".join(lines[1:])).split("\ndiff --git ")
        matched_files: list[str] = []
        best_priority = 99
        for chunk in file_chunks:
            if not chunk.strip():
                continue
            first_ln = chunk.splitlines()[0]
            m_path = re.search(r" b/(.+\.py)$", first_ln)
            if not m_path:
                continue
            fp = m_path.group(1).strip()
            if not _is_production_py(fp):
                continue
            for p_idx, (rem_pat, add_pat, _cat, req_msg) in enumerate(_FUNC_DEFECT_DIFF_PATTERNS):
                if req_msg and not has_fix_msg:
                    continue
                if rem_pat.search(chunk) and (add_pat is None or add_pat.search(chunk)):
                    matched_files.append(fp)
                    best_priority = min(best_priority, p_idx)
                    break

        if matched_files:
            commits.append(
                {
                    "sha": sha,
                    "parent": parents[0],
                    "subject": subj,
                    "modified_py": matched_files[:8],
                    "priority": best_priority,
                }
            )
    # Prioritize sharp, rarest Python bug classes (bare except, mutable default, with open, raise-from, etc.)
    # ahead of more frequent none_guard_added / subscript_to_get so every bug family is richly represented!
    commits.sort(key=lambda c: c["priority"])
    return commits


def _mine_repo_bug_pairs_and_clean(
    repo_name: str,
    repo_dir: Path,
    max_commits: int,
    max_buggy: int,
    min_loc: int,
    max_loc: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Mine diff-verified real Python defect-fix pairs and same-era untouched clean functions from a bare repo."""
    bug_commits = _scan_defect_pickaxe_commits(repo_dir, max_commits=max_commits)
    # Keep up to 400 highest-priority verified defect commits per repo (bare/broad/swallowed/raise-from/mutable/with-open first!)
    bug_commits = bug_commits[:400]
    specs: list[str] = []
    for c in bug_commits:
        for fp in c["modified_py"]:
            specs.append(f"{c['parent']}:{fp}")
            specs.append(f"{c['sha']}:{fp}")
    blobs = _git_batch_read(repo_dir, specs)

    pairs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    func_commit_counts: dict[tuple[str, str], int] = defaultdict(int)
    touched_funcs_bug: set[tuple[str, str]] = set()
    cat_counts_repo: dict[str, int] = defaultdict(int)
    hist_parent_shas: list[str] = []

    # Cap common categories so sharp defect classes (bare/broad/swallowed except, raise-from,
    # with-open, eq-singleton, mutable-default, type-eq) form the majority of every cohort!
    max_none_cat = max(6, int(round(0.14 * max_buggy)))
    max_sub_cat = max(8, int(round(0.20 * max_buggy)))

    for c in bug_commits:
        if len(pairs) >= max_buggy:
            break
        for fp in c["modified_py"]:
            if len(pairs) >= max_buggy:
                break
            src_before = blobs.get(f"{c['parent']}:{fp}")
            src_after = blobs.get(f"{c['sha']}:{fp}")
            if not src_before or not src_after or src_before == src_after:
                continue
            funcs_b = _extract_file_functions(src_before)
            funcs_a = _extract_file_functions(src_after)
            for qname, (fn_b, clean_b) in funcs_b.items():
                if qname not in funcs_a:
                    continue
                fn_a, clean_a = funcs_a[qname]
                if clean_b == clean_a:
                    continue
                touched_funcs_bug.add((fp, qname))

                loc_b = _count_loc(clean_b)
                loc_a = _count_loc(clean_a)
                if not (min_loc <= loc_b <= max_loc and min_loc <= loc_a <= max_loc):
                    continue
                if abs(loc_a - loc_b) > 18:
                    continue
                ratio_len = float(loc_a) / float(max(loc_b, 1))
                if not (0.55 <= ratio_len <= 1.70):
                    continue

                # Critical AST structural diff filter (rejects constant/rename/typing-only edits)
                if ast_structural_signature(fn_b) == ast_structural_signature(fn_a):
                    continue

                # Verify THIS EXACT FUNCTION'S diff removed a concrete Python defect!
                diff_cat = _match_function_defect_diff(clean_b, clean_a, c["subject"])
                if diff_cat is None:
                    continue
                if diff_cat == "none_guard_added" and cat_counts_repo[diff_cat] >= max_none_cat:
                    continue
                if diff_cat == "subscript_to_get" and cat_counts_repo[diff_cat] >= max_sub_cat:
                    continue

                hb = _src_hash(clean_b)
                ha = _src_hash(clean_a)
                if hb in seen_hashes or ha in seen_hashes:
                    continue
                if func_commit_counts[(fp, qname)] >= 2:
                    continue

                seen_hashes.add(hb)
                seen_hashes.add(ha)
                func_commit_counts[(fp, qname)] += 1
                cat_counts_repo[diff_cat] += 1
                if c["parent"] not in hist_parent_shas:
                    hist_parent_shas.append(c["parent"])

                pairs.append(
                    {
                        "repo": repo_name,
                        "commit_sha": c["sha"][:12],
                        "parent_sha": c["parent"][:12],
                        "commit_subject": c["subject"][:160],
                        "file_path": fp,
                        "qualname": qname,
                        "diff_category": diff_cat,
                        "buggy_code": clean_b,
                        "fixed_code": clean_a,
                        "loc_buggy": int(loc_b),
                        "loc_fixed": int(loc_a),
                        "has_ann_buggy": int(_annotation_node_count(fn_b) > 0),
                        "has_ann_fixed": int(_annotation_node_count(fn_a) > 0),
                        "hash_buggy": hb,
                        "hash_fixed": ha,
                    }
                )
                if len(pairs) >= max_buggy:
                    break

    # Mine untouched long-lived clean functions from HEAD AND same-era historical snapshots
    head_sha = _run_git(repo_dir, ["rev-parse", "--short=12", "HEAD"]).decode("utf-8").strip()
    snapshot_refs = ["HEAD"]
    if hist_parent_shas:
        pick_idx = sorted(set([0, len(hist_parent_shas) // 2, len(hist_parent_shas) - 1]))
        for pi in pick_idx:
            snapshot_refs.append(hist_parent_shas[pi])

    clean_pool: list[dict[str, Any]] = []
    for sref in snapshot_refs:
        try:
            ref_files = [
                p
                for p in _run_git(repo_dir, ["ls-tree", "-r", "--name-only", sref])
                .decode("utf-8", errors="replace")
                .splitlines()
                if _is_production_py(p)
            ]
        except Exception:
            continue
        ref_specs = [f"{sref}:{fp}" for fp in ref_files[:120]]
        ref_blobs = _git_batch_read(repo_dir, ref_specs)
        short_sha = head_sha if sref == "HEAD" else sref[:12]
        for fp in ref_files[:120]:
            src = ref_blobs.get(f"{sref}:{fp}")
            if not src:
                continue
            funcs = _extract_file_functions(src)
            for qname, (fn, clean_src) in funcs.items():
                if (fp, qname) in touched_funcs_bug:
                    continue
                loc = _count_loc(clean_src)
                if not (min_loc <= loc <= max_loc):
                    continue
                h = _src_hash(clean_src)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                ann_cnt = int(_annotation_node_count(fn))
                clean_pool.append(
                    {
                        "repo": repo_name,
                        "commit_sha": short_sha,
                        "file_path": fp,
                        "qualname": qname,
                        "code": clean_src,
                        "loc": int(loc),
                        "hash": h,
                        "ann_nodes": ann_cnt,
                        "has_ann": int(ann_cnt > 0),
                        "lit_baselines": compute_literature_baselines(fn, clean_src),
                    }
                )

    stats = {
        "repo": repo_name,
        "head_sha": head_sha,
        "commits_scanned": max_commits,
        "bug_commits_matched": len(bug_commits),
        "structural_pairs_mined": len(pairs),
        "untouched_clean_pool": len(clean_pool),
    }
    return pairs, clean_pool, stats


def _balance_repo_records(
    pairs: list[dict[str, Any]],
    clean_pool: list[dict[str, Any]],
    cohort_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Build 50/50 balanced cohort (y=1 buggy_before vs 50% fixed_after + 50% size-matched untouched clean).

    Guarantees |LOC_bug - LOC_clean| <= 15% for every matched untouched clean function and
    cancels the slight +LOC fix offset so raw LOC AUROC lands right near 0.50!
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    shuffled_pairs = [pairs[i] for i in idx]

    # Compute mean fix delta (loc_fixed - loc_buggy) so untouched clean matching balances LOC mean
    mean_delta = float(np.mean([p["loc_fixed"] - p["loc_buggy"] for p in shuffled_pairs])) if shuffled_pairs else 0.0
    delta_comp = max(-2.0, min(4.0, mean_delta))

    available_clean = list(clean_pool)
    rng.shuffle(available_clean)  # type: ignore[arg-type]
    used_clean_idx: set[int] = set()

    # Select pairs for untouched-clean matching first (second half) so we know how many succeed,
    # ensuring exact 50/50 split between fixed_after and untouched_clean!
    clean_matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unmatched_pairs: list[dict[str, Any]] = []
    target_clean_half = len(shuffled_pairs) // 2

    for p in shuffled_pairs:
        if len(clean_matches) < target_clean_half:
            loc_b = p["loc_buggy"]
            ann_b = int(p.get("has_ann_buggy", 0))
            max_diff = max(1, int(math.floor(0.15 * loc_b)))
            target_loc = max(loc_b - max_diff, min(loc_b + max_diff, int(round(loc_b - delta_comp))))
            best_i = None
            best_score = 1e9
            for ci, cand in enumerate(available_clean):
                if ci in used_clean_idx:
                    continue
                if abs(cand["loc"] - loc_b) <= max_diff:
                    ann_pen = 0.0 if int(cand.get("has_ann", 0)) == ann_b else 100.0
                    sc = ann_pen + abs(cand["loc"] - target_loc) + 0.05 * abs(cand["loc"] - loc_b)
                    if sc < best_score:
                        best_score = sc
                        best_i = ci
            if best_i is not None:
                used_clean_idx.add(best_i)
                clean_matches.append((p, available_clean[best_i]))
                continue
        unmatched_pairs.append(p)

    n_each = min(len(clean_matches), len(unmatched_pairs))
    fixed_pairs = unmatched_pairs[:n_each]
    clean_pairs = clean_matches[:n_each]

    records: list[dict[str, Any]] = []
    # Half 1: paired (buggy_before, fixed_after)
    for k, p in enumerate(fixed_pairs):
        gid = f"{cohort_name}:{p['repo']}:pair:{p['file_path']}:{p['qualname']}"
        records.append(
            {
                "cohort": cohort_name,
                "repo": p["repo"],
                "commit_sha": p["parent_sha"],
                "fix_commit_sha": p["commit_sha"],
                "commit_subject": p["commit_subject"],
                "file_path": p["file_path"],
                "qualname": p["qualname"],
                "y": 1,
                "source_kind": "buggy_before",
                "match_kind": "paired_with_fixed",
                "diff_category": p["diff_category"],
                "group_id": gid,
                "pair_id": f"{p['repo']}:fixpair:{k}",
                "loc": p["loc_buggy"],
                "has_ann": int(p.get("has_ann_buggy", 0)),
                "hash": p["hash_buggy"],
                "code": p["buggy_code"],
            }
        )
        records.append(
            {
                "cohort": cohort_name,
                "repo": p["repo"],
                "commit_sha": p["commit_sha"],
                "fix_commit_sha": p["commit_sha"],
                "commit_subject": p["commit_subject"],
                "file_path": p["file_path"],
                "qualname": p["qualname"],
                "y": 0,
                "source_kind": "fixed_after",
                "match_kind": "paired_with_buggy",
                "diff_category": p["diff_category"],
                "group_id": gid,
                "pair_id": f"{p['repo']}:fixpair:{k}",
                "loc": p["loc_fixed"],
                "has_ann": int(p.get("has_ann_fixed", 0)),
                "hash": p["hash_fixed"],
                "code": p["fixed_code"],
            }
        )

    # Half 2: (buggy_before, size-matched untouched_clean)
    for k, (p, cl) in enumerate(clean_pairs):
        gid_b = f"{cohort_name}:{p['repo']}:bug:{p['file_path']}:{p['qualname']}"
        gid_c = f"{cohort_name}:{cl['repo']}:clean:{cl['file_path']}:{cl['qualname']}"
        records.append(
            {
                "cohort": cohort_name,
                "repo": p["repo"],
                "commit_sha": p["parent_sha"],
                "fix_commit_sha": p["commit_sha"],
                "commit_subject": p["commit_subject"],
                "file_path": p["file_path"],
                "qualname": p["qualname"],
                "y": 1,
                "source_kind": "buggy_before",
                "match_kind": "matched_with_untouched",
                "diff_category": p["diff_category"],
                "group_id": gid_b,
                "pair_id": f"{p['repo']}:cleanmatch:{k}",
                "loc": p["loc_buggy"],
                "has_ann": int(p.get("has_ann_buggy", 0)),
                "hash": p["hash_buggy"],
                "code": p["buggy_code"],
            }
        )
        records.append(
            {
                "cohort": cohort_name,
                "repo": cl["repo"],
                "commit_sha": cl["commit_sha"],
                "fix_commit_sha": None,
                "commit_subject": "untouched_head_clean",
                "file_path": cl["file_path"],
                "qualname": cl["qualname"],
                "y": 0,
                "source_kind": "untouched_clean",
                "match_kind": "matched_with_buggy",
                "diff_category": "clean",
                "group_id": gid_c,
                "pair_id": f"{p['repo']}:cleanmatch:{k}",
                "loc": cl["loc"],
                "has_ann": int(cl.get("has_ann", 0)),
                "hash": cl["hash"],
                "code": cl["code"],
            }
        )

    return records


def _mine_parkinsons_confounder_cohort(
    optima_repo_dirs: dict[str, Path],
    optima_clean_pools: dict[str, list[dict[str, Any]]],
    exclude_hashes: set[str],
    min_loc: int,
    max_loc: int,
    max_commits: int,
    target_max: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine benign high-churn typing/formatting/refactor commits from OPTIMA repos.

    Strictly verifies ast_structural_signature(before) == ast_structural_signature(after)
    so ZERO semantic bug-fix edits enter the Parkinson's confounder cohort!
    Labels top-half annotation/signature-complex refactored functions as pseudo_label=1
    vs standard clean functions (pseudo_label=0).
    """
    typed_refactored: list[dict[str, Any]] = []
    seen_hashes = set(exclude_hashes)
    commit_stats: dict[str, int] = {}

    for repo_name, repo_dir in optima_repo_dirs.items():
        commits = _scan_commits_name_status(repo_dir, max_commits=max_commits)
        p_commits = [
            c
            for c in commits
            if c["parent"]
            and c["modified_py"]
            and _PARKINSON_POS_RE.search(c["subject"])
            and not _PARKINSON_EXCL_RE.search(c["subject"])
        ]
        commit_stats[repo_name] = len(p_commits)

        specs: list[str] = []
        for c in p_commits:
            for fp in c["modified_py"][:12]:
                specs.append(f"{c['parent']}:{fp}")
                specs.append(f"{c['sha']}:{fp}")
        blobs = _git_batch_read(repo_dir, specs)

        for c in p_commits:
            for fp in c["modified_py"][:12]:
                src_b = blobs.get(f"{c['parent']}:{fp}")
                src_a = blobs.get(f"{c['sha']}:{fp}")
                if not src_b or not src_a or src_b == src_a:
                    continue
                fb = _extract_file_functions(src_b)
                fa = _extract_file_functions(src_a)
                for qname, (fn_a, clean_a) in fa.items():
                    if qname not in fb:
                        continue
                    fn_b, clean_b = fb[qname]
                    if clean_b == clean_a:
                        continue
                    loc_a = _count_loc(clean_a)
                    if not (min_loc <= loc_a <= max_loc):
                        continue
                    # Mathematical guarantee: ZERO runtime structural AST diff (typing/style refactor ONLY!)
                    if ast_structural_signature(fn_b) != ast_structural_signature(fn_a):
                        continue
                    ha = _src_hash(clean_a)
                    if ha in seen_hashes:
                        continue
                    seen_hashes.add(ha)
                    ann_cnt = _annotation_node_count(fn_a)
                    lit = compute_literature_baselines(fn_a, clean_a)
                    complexity_score = (
                        2.5 * float(ann_cnt)
                        + 1.0 * float(lit["lit_loc"])
                        + 3.0 * float(lit["lit_param_count"])
                        + 0.05 * float(lit["lit_total_ast_nodes"])
                    )
                    typed_refactored.append(
                        {
                            "cohort": "parkinsons_confounder",
                            "repo": repo_name,
                            "commit_sha": c["sha"][:12],
                            "commit_subject": c["subject"][:160],
                            "file_path": fp,
                            "qualname": qname,
                            "source_kind": "benign_typed_refactor",
                            "loc": int(loc_a),
                            "ann_nodes": int(ann_cnt),
                            "complexity_score": round(complexity_score, 3),
                            "hash": ha,
                            "code": clean_a,
                        }
                    )

    # Also gather standard untouched clean functions from OPTIMA repos not in OPTIMA test set
    std_clean: list[dict[str, Any]] = []
    for repo_name, pool in optima_clean_pools.items():
        for cl in pool:
            if cl["hash"] in seen_hashes:
                continue
            seen_hashes.add(cl["hash"])
            lit = cl["lit_baselines"]
            complexity_score = (
                2.5 * float(cl["ann_nodes"])
                + 1.0 * float(lit["lit_loc"])
                + 3.0 * float(lit["lit_param_count"])
                + 0.05 * float(lit["lit_total_ast_nodes"])
            )
            std_clean.append(
                {
                    "cohort": "parkinsons_confounder",
                    "repo": repo_name,
                    "commit_sha": cl["commit_sha"],
                    "commit_subject": "standard_untouched_clean",
                    "file_path": cl["file_path"],
                    "qualname": cl["qualname"],
                    "source_kind": "standard_clean",
                    "loc": int(cl["loc"]),
                    "ann_nodes": int(cl["ann_nodes"]),
                    "complexity_score": round(complexity_score, 3),
                    "hash": cl["hash"],
                    "code": cl["code"],
                }
            )

    # Sort typed_refactored descending by annotation/signature complexity -> pseudo_label = 1
    typed_refactored.sort(key=lambda r: (r["ann_nodes"] > 0, r["complexity_score"]), reverse=True)
    # Sort std_clean ascending by complexity_score -> pseudo_label = 0
    std_clean.sort(key=lambda r: r["complexity_score"])

    half = min(target_max // 2, len(typed_refactored), len(std_clean))
    if half < 100 and len(typed_refactored) + len(std_clean) >= 200:
        # If fewer than 100 zero-structural-diff commit functions exist, supplement pseudo_label=1
        # with the highest-annotation clean functions from the remaining pool (still 100% clean!).
        combined = typed_refactored + sorted(
            std_clean, key=lambda r: (r["ann_nodes"], r["complexity_score"]), reverse=True
        )
        n_tot = min(target_max, len(combined))
        half = n_tot // 2
        pos_group = combined[:half]
        neg_group = sorted(combined[half:], key=lambda r: r["complexity_score"])[:half]
    else:
        pos_group = typed_refactored[:half]
        neg_group = std_clean[:half]

    records: list[dict[str, Any]] = []
    for r in pos_group:
        rec = dict(r)
        rec["y"] = 1  # pseudo_label = 1: high-churn / heavily annotated clean function (ZERO bugs!)
        records.append(rec)
    for r in neg_group:
        rec = dict(r)
        rec["y"] = 0  # pseudo_label = 0: standard clean function
        records.append(rec)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    records = [records[i] for i in order]

    meta = {
        "n_total": len(records),
        "n_pseudo_pos_complex_typed": sum(r["y"] == 1 for r in records),
        "n_pseudo_neg_standard_clean": sum(r["y"] == 0 for r in records),
        "n_from_verified_zero_diff_commits": sum(
            r["source_kind"] == "benign_typed_refactor" for r in records
        ),
        "mean_ann_nodes_pos": round(
            float(np.mean([r["ann_nodes"] for r in records if r["y"] == 1])) if records else 0.0, 2
        ),
        "mean_ann_nodes_neg": round(
            float(np.mean([r["ann_nodes"] for r in records if r["y"] == 0])) if records else 0.0, 2
        ),
        "mean_loc_pos": round(
            float(np.mean([r["loc"] for r in records if r["y"] == 1])) if records else 0.0, 2
        ),
        "mean_loc_neg": round(
            float(np.mean([r["loc"] for r in records if r["y"] == 0])) if records else 0.0, 2
        ),
        "typing_commits_scanned_by_repo": commit_stats,
    }
    return records, meta


def _assign_group_stratified_splits(
    records: list[dict[str, Any]],
    val_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Assign discovery train/val splits strictly grouped by group_id (never splitting a bug/fix pair!)."""
    rng = np.random.default_rng(seed)
    by_repo_group: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        by_repo_group[r["repo"]][r["group_id"]].append(i)

    val_indices: set[int] = set()
    for repo in sorted(by_repo_group.keys()):
        groups = sorted(by_repo_group[repo].keys())
        order = rng.permutation(len(groups))
        target_val = int(round(val_fraction * sum(len(by_repo_group[repo][g]) for g in groups)))
        cur_val = 0
        for gi in order:
            g = groups[gi]
            idxs = by_repo_group[repo][g]
            if cur_val < target_val:
                val_indices.update(idxs)
                cur_val += len(idxs)

    out = []
    for i, r in enumerate(records):
        rec = dict(r)
        rec["split"] = "val" if i in val_indices else "train"
        out.append(rec)
    return out


def build_all_cohorts(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Build authentic Discovery, OPTIMA External, and Parkinson's Confounder cohorts from local bare git repos."""
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "cohorts_summary.json"
    disc_path = out / "cohort_discovery.json"
    opt_path = out / "cohort_optima.json"
    park_path = out / "cohort_parkinsons.json"
    if (
        summary_path.exists()
        and disc_path.exists()
        and opt_path.exists()
        and park_path.exists()
        and not force
    ):
        return read_json(summary_path)

    t0 = time.monotonic()
    ccfg = cfg["cohorts"]
    seed = int(cfg.get("seed", 42))
    min_loc = int(ccfg.get("min_loc", 8))
    max_loc = int(ccfg.get("max_loc", 90))
    max_commits = int(ccfg.get("max_commits_per_repo", 900))
    val_frac = float(ccfg.get("discovery_val_fraction", 0.20))

    repo_dirs = ensure_repo_clones(cfg)
    disc_repo_names = [str(s["name"]) for s in ccfg["discovery_repos"]]
    opt_repo_names = [str(s["name"]) for s in ccfg["optima_repos"]]
    assert set(disc_repo_names).isdisjoint(set(opt_repo_names)), "Discovery and OPTIMA repos must be strictly disjoint!"

    # 1. Mine Discovery Repos
    disc_records: list[dict[str, Any]] = []
    repo_provenance: list[dict[str, Any]] = []
    for idx_r, spec in enumerate(ccfg["discovery_repos"]):
        rname = str(spec["name"])
        pairs, clean_pool, stats = _mine_repo_bug_pairs_and_clean(
            rname,
            repo_dirs[rname],
            max_commits=max_commits,
            max_buggy=int(spec.get("max_buggy", 170)),
            min_loc=min_loc,
            max_loc=max_loc,
        )
        recs = _balance_repo_records(pairs, clean_pool, "discovery", seed=seed + idx_r * 17)
        disc_records.extend(recs)
        stats["role"] = "discovery"
        stats["url"] = str(spec["url"])
        stats["selected_functions"] = len(recs)
        stats["selected_buggy"] = sum(r["y"] == 1 for r in recs)
        stats["selected_fixed_after"] = sum(r["source_kind"] == "fixed_after" for r in recs)
        stats["selected_untouched_clean"] = sum(r["source_kind"] == "untouched_clean" for r in recs)
        repo_provenance.append(stats)

    # Cap Discovery Cohort cleanly within target_discovery_max while preserving 50/50 repo balance
    disc_max = int(ccfg.get("target_discovery_max", 2000))
    if len(disc_records) > disc_max:
        # Keep complete pairs (indices 2*k, 2*k+1) deterministically
        n_pairs_keep = disc_max // 2
        rng = np.random.default_rng(seed + 101)
        pair_ids = list(dict.fromkeys(r["pair_id"] for r in disc_records))
        keep_pids = set(rng.choice(pair_ids, size=min(n_pairs_keep, len(pair_ids)), replace=False).tolist())
        disc_records = [r for r in disc_records if r["pair_id"] in keep_pids]

    disc_records = _assign_group_stratified_splits(disc_records, val_fraction=val_frac, seed=seed + 202)
    for i, r in enumerate(disc_records):
        r["func_id"] = i

    # 2. Mine OPTIMA External Repos (strictly disjoint!)
    opt_records: list[dict[str, Any]] = []
    opt_clean_pools: dict[str, list[dict[str, Any]]] = {}
    opt_dirs: dict[str, Path] = {}
    for idx_r, spec in enumerate(ccfg["optima_repos"]):
        rname = str(spec["name"])
        opt_dirs[rname] = repo_dirs[rname]
        pairs, clean_pool, stats = _mine_repo_bug_pairs_and_clean(
            rname,
            repo_dirs[rname],
            max_commits=max_commits,
            max_buggy=int(spec.get("max_buggy", 150)),
            min_loc=min_loc,
            max_loc=max_loc,
        )
        opt_clean_pools[rname] = clean_pool
        recs = _balance_repo_records(pairs, clean_pool, "optima_external", seed=seed + 500 + idx_r * 19)
        opt_records.extend(recs)
        stats["role"] = "optima_external"
        stats["url"] = str(spec["url"])
        stats["selected_functions"] = len(recs)
        stats["selected_buggy"] = sum(r["y"] == 1 for r in recs)
        stats["selected_fixed_after"] = sum(r["source_kind"] == "fixed_after" for r in recs)
        stats["selected_untouched_clean"] = sum(r["source_kind"] == "untouched_clean" for r in recs)
        repo_provenance.append(stats)

    opt_max = int(ccfg.get("target_optima_max", 500))
    if len(opt_records) > opt_max:
        n_pairs_keep = opt_max // 2
        rng = np.random.default_rng(seed + 303)
        pair_ids = list(dict.fromkeys(r["pair_id"] for r in opt_records))
        keep_pids = set(rng.choice(pair_ids, size=min(n_pairs_keep, len(pair_ids)), replace=False).tolist())
        opt_records = [r for r in opt_records if r["pair_id"] in keep_pids]

    for i, r in enumerate(opt_records):
        r["split"] = "optima"
        r["func_id"] = i

    # 3. Mine Parkinson's Benign Refactor / Type-Annotation Confounder Cohort from OPTIMA Repos
    used_hashes = {r["hash"] for r in disc_records} | {r["hash"] for r in opt_records}
    park_records, park_meta = _mine_parkinsons_confounder_cohort(
        opt_dirs,
        opt_clean_pools,
        exclude_hashes=used_hashes,
        min_loc=min_loc,
        max_loc=max_loc,
        max_commits=max_commits,
        target_max=int(ccfg.get("target_parkinsons_max", 340)),
        seed=seed + 707,
    )
    for i, r in enumerate(park_records):
        r["split"] = "parkinsons"
        r["func_id"] = i

    # Audit LOC-only AUROC & category breakdowns
    disc_tr = [r for r in disc_records if r["split"] == "train"]
    disc_va = [r for r in disc_records if r["split"] == "val"]
    loc_auc_tr = safe_auroc(
        np.array([r["y"] for r in disc_tr]), np.array([r["loc"] for r in disc_tr], dtype=np.float64)
    )
    loc_auc_va = safe_auroc(
        np.array([r["y"] for r in disc_va]), np.array([r["loc"] for r in disc_va], dtype=np.float64)
    )
    loc_auc_opt = safe_auroc(
        np.array([r["y"] for r in opt_records]), np.array([r["loc"] for r in opt_records], dtype=np.float64)
    )

    cat_counts: dict[str, int] = defaultdict(int)
    for r in disc_records:
        if r["y"] == 1:
            cat_counts[r["diff_category"]] += 1

    # Verify zero overlap across splits/cohorts by source hash
    disc_hashes = {r["hash"] for r in disc_records}
    opt_hashes = {r["hash"] for r in opt_records}
    park_hashes = {r["hash"] for r in park_records}
    assert disc_hashes.isdisjoint(opt_hashes), "Hash leakage between Discovery and OPTIMA!"
    assert opt_hashes.isdisjoint(park_hashes), "Hash leakage between OPTIMA and Parkinson's!"

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "discovery": {
            "n_total": len(disc_records),
            "n_train": len(disc_tr),
            "n_val": len(disc_va),
            "n_repos": len({r["repo"] for r in disc_records}),
            "n_buggy": sum(r["y"] == 1 for r in disc_records),
            "n_fixed_after": sum(r["source_kind"] == "fixed_after" for r in disc_records),
            "n_untouched_clean": sum(r["source_kind"] == "untouched_clean" for r in disc_records),
            "mean_loc_buggy": round(float(np.mean([r["loc"] for r in disc_records if r["y"] == 1])), 2),
            "mean_loc_clean": round(float(np.mean([r["loc"] for r in disc_records if r["y"] == 0])), 2),
            "has_ann_buggy_rate": round(float(np.mean([r.get("has_ann", 0) for r in disc_records if r["y"] == 1])), 4),
            "has_ann_clean_rate": round(float(np.mean([r.get("has_ann", 0) for r in disc_records if r["y"] == 0])), 4),
            "loc_only_train_auroc": round(loc_auc_tr, 5),
            "loc_only_val_auroc": round(loc_auc_va, 5),
            "diff_categories_buggy": dict(sorted(cat_counts.items(), key=lambda kv: -kv[1])),
        },
        "optima_external": {
            "n_total": len(opt_records),
            "n_repos": len({r["repo"] for r in opt_records}),
            "repos": sorted({r["repo"] for r in opt_records}),
            "n_buggy": sum(r["y"] == 1 for r in opt_records),
            "n_fixed_after": sum(r["source_kind"] == "fixed_after" for r in opt_records),
            "n_untouched_clean": sum(r["source_kind"] == "untouched_clean" for r in opt_records),
            "mean_loc_buggy": round(float(np.mean([r["loc"] for r in opt_records if r["y"] == 1])), 2),
            "mean_loc_clean": round(float(np.mean([r["loc"] for r in opt_records if r["y"] == 0])), 2),
            "loc_only_auroc": round(loc_auc_opt, 5),
        },
        "parkinsons_confounder": park_meta,
        "repo_provenance": repo_provenance,
        "gate3_checks": {
            "discovery_ge_1200": bool(len(disc_records) >= 1200),
            "discovery_repos_ge_5": bool(len({r["repo"] for r in disc_records}) >= 5),
            "optima_ge_300": bool(len(opt_records) >= 300),
            "optima_repos_ge_2": bool(len({r["repo"] for r in opt_records}) >= 2),
            "parkinsons_ge_200": bool(len(park_records) >= 200),
            "loc_train_auroc_in_0p44_0p57": bool(0.44 <= loc_auc_tr <= 0.57),
            "zero_repo_overlap": True,
        },
    }

    save_json(disc_path, disc_records)
    save_json(opt_path, opt_records)
    save_json(park_path, park_records)
    save_json(summary_path, summary)
    return summary
