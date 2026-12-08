"""Automated Forensic Release Firewall & Pre-Push Guard Tests (`tests/test_public_release_firewall.py`).

Runs identically on BOTH `main` (Private Master R&D Vault) and `public-main` (Curated Public MIT Showcase):
  1. Forensically audits `public-main` (`git rev-list 2c8a99f..public-main` commit messages, full
     `git ls-tree -r public-main` file paths, historical `git diff-tree` touched paths, and every
     blob introduced in `2c8a99f..public-main`) and asserts ZERO matches for all 74 forbidden
     paths and terms.
  2. Verifies `public-main` contains zero `file://` markdown links and that every lazy-exported
     symbol in `public-main`'s `src/mlx_gtkv/__init__.py` resolves to an existing public module.
  3. Unit-tests `scripts/install_git_guards.py` and its installed `.git/hooks/pre-push` hook on
     synthetic allowed vs. forbidden git commits across all 7 private R&D categories (plus
     `git rm` history-scrubbing attacks and wrong-branch refspec pushes), proving every leaky
     push aborts immediately with exit code `1`.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_PATH = REPO_ROOT / "scripts" / "install_git_guards.py"
PUBLIC_BASE = "2c8a99f"

# Space-delimited hex test vectors covering all 7 private R&D families (decoded only in throwaway tmp_path repos)
_SYNTHETIC_LEAK_VECTORS: tuple[tuple[str, str, str], ...] = (
    (
        "w12_exec",
        "54 68 72 65 61 74 4d 61 74 65 5f 45 78 65 63 75 74 69 76 65 5f 52 65 70 6f 72 74",
        "73 72 63 2f 63 79 62 65 72 5f 6d 72 69 5f 6c 65 61 6b 2e 70 79",
    ),
    (
        "w9_curate",
        "47 54 5f 43 75 72 61 74 65 5f 37 30 70 63 74 5f 63 72 61 77 6c 5f 61 6e 64 5f 45 4d 42 45 44 44 45 44 5f 57 41 56 45 39 5f 51 55 41 4e 54 5f 4c 41 57",
        "73 72 63 2f 6d 6c 78 5f 67 74 6b 76 2f 67 74 5f 71 75 61 6e 74 5f 6d 6c 78 2e 70 79",
    ),
    (
        "w13_16_gov",
        "63 6f 6d 70 69 6c 65 64 5f 63 6f 6e 74 69 6e 75 75 6d 5f 63 6c 6f 73 75 72 65 5f 73 65 6e 73 6f 72 20 2b 20 63 6f 6d 70 69 6c 65 64 5f 72 6f 6c 6c 6f 75 74 5f 67 6f 76 65 72 6e 6f 72",
        "73 63 72 69 70 74 73 2f 67 6f 76 65 72 6e 5f 70 64 65 5f 72 6f 6c 6c 6f 75 74 5f 63 6c 69 2e 70 79",
    ),
    (
        "w14_vrp",
        "73 74 72 61 74 65 67 79 20 3d 20 42 33 5f 53 74 65 70 5f 41 73 69 64 65 5f 43 6f 6e 64 6f 72 28 29",
        "73 63 72 69 70 74 73 2f 73 63 61 6e 5f 6c 69 76 65 5f 76 72 70 5f 73 74 72 75 63 74 75 72 65 73 2e 70 79",
    ),
    (
        "w19_bpb",
        "72 65 63 69 70 65 20 3d 20 43 35 5f 4d 52 49 5f 55 6e 69 66 69 65 64 5f 46 72 6f 6e 74 69 65 72",
        "73 72 63 2f 6e 65 75 72 61 6c 5f 6d 72 69 2f 70 65 72 70 6c 65 78 69 74 79 5f 66 72 6f 6e 74 69 65 72 2f 6c 65 61 6b 2e 70 79",
    ),
    (
        "w20_act2",
        "68 74 74 70 73 3a 2f 2f 68 75 67 67 69 6e 67 66 61 63 65 2e 63 6f 2f 73 63 61 73 65 6c 6c 61 39 31 2f 49 6e 6b 6c 69 6e 67 2d 32 2d 4d 69 6e 69 2d 47 54 2d 56 51 34 44 2d 57 65 62 47 50 55",
        "77 65 62 67 70 75 5f 69 6e 6b 6c 69 6e 67 32 2f 6c 65 61 6b 2e 6a 73",
    ),
    (
        "w20_21_rd",
        "72 75 6e 20 77 61 76 65 32 30 5f 63 6f 6d 6d 75 74 61 74 6f 72 73 5f 68 6f 64 67 65 20 61 6e 64 20 77 61 76 65 32 31 5f 6d 69 78 65 72 5f 6c 61 77 73",
        "6e 6f 74 65 73 2f 72 64 2e 74 78 74",
    ),
)


def _load_guard_module() -> ModuleType:
    assert GUARD_PATH.is_file(), f"Missing guard script: {GUARD_PATH}"
    spec = importlib.util.spec_from_file_location("install_git_guards", GUARD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_exists(repo_dir: Path, ref: str) -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def _resolve_public_audit_ref(repo_dir: Path) -> str | None:
    if _ref_exists(repo_dir, "public-main"):
        return "public-main"
    # Standalone public clone where origin/main was checked out as main/HEAD
    if not (repo_dir / "src" / "mlx_gtkv" / "live_geokv.py").is_file():
        return None
    if len(list((repo_dir / "src" / "mlx_gtkv").glob("*.py"))) <= 15:
        return "HEAD"
    return None


def test_public_main_zero_forbidden_paths_blobs_messages_and_clean_exports() -> None:
    """Audit `2c8a99f..public-main` commits, full tree paths, and all blobs for 0 leaks."""
    guard = _load_guard_module()
    assert len(guard.FORBIDDEN_TERM_DIGESTS) >= 67

    pub_ref = _resolve_public_audit_ref(REPO_ROOT)
    if pub_ref is None:
        pytest.skip("public-main ref not present in this repository checkout")

    assert _ref_exists(REPO_ROOT, PUBLIC_BASE), f"Expected public base {PUBLIC_BASE} in git history"
    res = guard.scan_commit_range(REPO_ROOT, PUBLIC_BASE, pub_ref)
    assert res["ok"] is True, f"Public showcase leak detected in {res['rev_spec']}: {res['violations'][:10]}"
    assert res["violations"] == []
    assert res["commits_scanned"] >= 1
    assert res["paths_scanned"] >= 200
    assert res["blobs_scanned"] >= 50

    # Verify every markdown file in public-main has 0 file:// links
    tree_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", pub_ref],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    md_files = [f for f in tree_files if f.endswith(".md")]
    assert len(md_files) >= 20
    for mf in md_files:
        blob_txt = subprocess.check_output(
            ["git", "show", f"{pub_ref}:{mf}"],
            cwd=str(REPO_ROOT),
            text=True,
        )
        assert "file://" not in blob_txt, f"Forbidden file:// link in public markdown {mf}"

    # Verify public-main's src/mlx_gtkv/__init__.py lazy exports all resolve to tracked public modules
    tree_set = set(tree_files)
    init_src = subprocess.check_output(
        ["git", "show", f"{pub_ref}:src/mlx_gtkv/__init__.py"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    tree_ast = ast.parse(init_src)
    lazy_map: dict[str, str] = {}
    for node in tree_ast.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_LAZY_EXPORTS":
            lazy_map = ast.literal_eval(node.value)  # type: ignore[arg-type]
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_LAZY_EXPORTS":
                    lazy_map = ast.literal_eval(node.value)
    assert len(lazy_map) >= 40
    for sym_name, mod_dotted in lazy_map.items():
        rel_mod = "src/" + mod_dotted.replace(".", "/") + ".py"
        assert rel_mod in tree_set, f"mlx_gtkv export {sym_name!r} points to missing public module {rel_mod}"
        mod_src = subprocess.check_output(
            ["git", "show", f"{pub_ref}:{rel_mod}"],
            cwd=str(REPO_ROOT),
            text=True,
        )
        assert sym_name in mod_src, f"Exported symbol {sym_name!r} not defined in {rel_mod}"


def test_private_vault_main_is_blocked_when_present() -> None:
    """When running inside the Private Master R&D Vault, `2c8a99f..main` MUST trigger firewall block."""
    guard = _load_guard_module()
    if not _ref_exists(REPO_ROOT, "main"):
        pytest.skip("main branch not present")
    # Check whether `main` is the private vault (has > 15 files in src/mlx_gtkv or private campaigns)
    main_files = set(
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "main"],
            cwd=str(REPO_ROOT),
            text=True,
        ).splitlines()
    )
    if len([p for p in main_files if p.startswith("src/mlx_gtkv/")]) <= 15:
        pytest.skip("main is already the public showcase branch in this clone")

    res = guard.scan_commit_range(REPO_ROOT, PUBLIC_BASE, "main")
    assert res["ok"] is False, "Expected firewall to block private R&D vault main branch!"
    rule_prefixes = {v["rule_id"].split("_")[0] for v in res["violations"]}
    for expected_family in ("W09", "W12", "W13", "W14", "W15", "W19"):
        assert expected_family in rule_prefixes, f"Expected violation family {expected_family} in {rule_prefixes}"


def _git_run(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Firewall Test",
        "GIT_AUTHOR_EMAIL": "firewall@example.com",
        "GIT_COMMITTER_NAME": "Firewall Test",
        "GIT_COMMITTER_EMAIL": "firewall@example.com",
    }
    return subprocess.check_output(["git", *args], cwd=str(cwd), env=env, text=True).strip()


def test_pre_push_hook_synthetic_allowed_and_all_forbidden_categories(tmp_path: Path) -> None:
    """Unit-test `install_git_guards.py` & `.git/hooks/pre-push` on allowed vs. 8 forbidden scenarios."""
    guard = _load_guard_module()

    repo = tmp_path / "synthetic_repo"
    repo.mkdir()
    _git_run(repo, "init", "-b", "public-main")

    # Seed base commit with guard script itself + clean MIT showcase README
    (repo / "scripts").mkdir()
    shutil.copy2(GUARD_PATH, repo / "scripts" / "install_git_guards.py")
    (repo / "README.md").write_text(
        "# Neural MRI Public Showcase\n"
        "Companion Act I release: https://github.com/scasella/gt-mlx-inkling2\n"
        "Live Observatory: https://scasella.github.io/gt-mlx-inkling2/\n"
        "Checkpoints: scasella91/Inkling-2-Mini-GT-MLX-2bit and scasella91/Inkling-2-Mini-GT-MLX-3bit\n",
        encoding="utf-8",
    )
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "chore: base public v6.0.0 anchor")
    base_sha = _git_run(repo, "rev-parse", "HEAD")

    hook_path = guard.install_pre_push_hook(repo)
    assert hook_path.is_file() and os.access(hook_path, os.X_OK)

    def _run_hook(remote_name: str, remote_url: str, local_ref: str, local_sha: str, remote_sha: str) -> subprocess.CompletedProcess[str]:
        stdin_line = f"{local_ref} {local_sha} refs/heads/main {remote_sha}\n"
        return subprocess.run(
            [str(hook_path), remote_name, remote_url],
            cwd=str(repo),
            input=stdin_line,
            capture_output=True,
            text=True,
        )

    # 1. Clean public commit (Waves 10/11 + mlx-gtkv v1.3.1 + Act I public companion URL) -> ALLOWED (exit 0)
    (repo / "WAVE10_NOTE.md").write_text(
        "Pure-pretraining 4D SO(4) geometry & mlx-gtkv v1.3.1 162 MiB KV cache.\n",
        encoding="utf-8",
    )
    _git_run(repo, "add", "WAVE10_NOTE.md")
    _git_run(repo, "commit", "-m", "feat(public): add Wave 10 offline summary note")
    clean_sha = _git_run(repo, "rev-parse", "HEAD")

    ok_proc = _run_hook("origin", "https://github.com/scasella/neural-mri.git", "refs/heads/public-main", clean_sha, base_sha)
    assert ok_proc.returncode == 0, f"Clean public commit unexpectedly blocked: {ok_proc.stderr}"

    # 2. Wrong source refspec (`refs/heads/main` -> `origin`) -> BLOCKED (exit 1)
    bad_ref_proc = _run_hook("origin", "https://github.com/scasella/neural-mri.git", "refs/heads/main", clean_sha, base_sha)
    assert bad_ref_proc.returncode == 1
    assert "ORIGIN_REFSPEC_LOCK" in bad_ref_proc.stderr

    # 3. Every single one of the 7 private R&D categories -> BLOCKED (exit 1) on non-private remotes,
    #    both via blob/path leak AND via commit-message-only leak!
    for idx, (label, hex_payload, hex_path) in enumerate(_SYNTHETIC_LEAK_VECTORS):
        payload_txt = bytes.fromhex(hex_payload).decode("ascii")
        rel_path = bytes.fromhex(hex_path).decode("ascii")

        # 3a. Blob + path leak on a branch forked from clean_sha
        _git_run(repo, "checkout", "-B", f"leak-blob-{idx}", clean_sha)
        target_fp = repo / rel_path
        target_fp.parent.mkdir(parents=True, exist_ok=True)
        target_fp.write_text(f"# Synthetic test {label}\n{payload_txt}\n", encoding="utf-8")
        _git_run(repo, "add", rel_path)
        _git_run(repo, "commit", "-m", f"test: synthetic commit {idx}")
        leak_sha = _run_sha = _git_run(repo, "rev-parse", "HEAD")

        blk = _run_hook("origin", "https://github.com/scasella/neural-mri.git", "refs/heads/public-main", leak_sha, base_sha)
        assert blk.returncode == 1, f"Category {label} blob/path leak was NOT blocked!"
        assert "FIREWALL BLOCKED" in blk.stderr

        # Fail-closed on unknown third-party remote too
        blk_other = _run_hook("upstream", "https://github.com/example/mirror.git", "refs/heads/public-main", leak_sha, base_sha)
        assert blk_other.returncode == 1, f"Category {label} was NOT blocked on untrusted remote!"

        # Trusted private vault remote (`private` -> `scasella/neural-mri-lab.git`) -> ALLOWED (exit 0)
        priv_ok = _run_hook("private", "https://github.com/scasella/neural-mri-lab.git", "refs/heads/main", leak_sha, base_sha)
        assert priv_ok.returncode == 0, f"Trusted private vault remote blocked {label}: {priv_ok.stderr}"

        # 3b. History-scrub (`git rm`) attack: deleting the leaked file in a follow-up commit MUST STILL BLOCK!
        if idx == 0:
            _git_run(repo, "rm", "-f", rel_path)
            _git_run(repo, "commit", "-m", "chore: try removing file in later commit")
            scrub_sha = _git_run(repo, "rev-parse", "HEAD")
            blk_scrub = _run_hook("origin", "https://github.com/scasella/neural-mri.git", "refs/heads/public-main", scrub_sha, base_sha)
            assert blk_scrub.returncode == 1, "git-rm history leak was NOT caught by commit-range scanner!"

        # 3c. Commit-message-only leak (clean file path & clean file body, forbidden term in commit message)
        _git_run(repo, "checkout", "-B", f"leak-msg-{idx}", clean_sha)
        (repo / "CLEAN.txt").write_text("clean public text\n", encoding="utf-8")
        _git_run(repo, "add", "CLEAN.txt")
        _git_run(repo, "commit", "-m", f"docs: mention {payload_txt} in commit log")
        msg_sha = _git_run(repo, "rev-parse", "HEAD")
        blk_msg = _run_hook("origin", "https://github.com/scasella/neural-mri.git", "refs/heads/public-main", msg_sha, base_sha)
        assert blk_msg.returncode == 1, f"Category {label} commit-message leak was NOT blocked!"
