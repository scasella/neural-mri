#!/usr/bin/env python3
"""Git Pre-Push & Public-Release Cryptographic Firewall (`scripts/install_git_guards.py`).

Enforces strict isolation between the Private Master R&D Vault (`private` -> `scasella/neural-mri-lab`)
and the Curated Public MIT Showcase (`origin` -> `scasella/neural-mri`, `public-main:main`):

1. Fail-closed remote verification: ANY push to a non-private remote (specifically `origin` /
   `scasella/neural-mri` or any unverified URL) scans all outgoing commits (`<remote_oid>..<local_oid>`),
   all commit messages, all touched paths (including paths added and deleted in history), the full
   destination tree (`git ls-tree -r <local_oid>`), and every introduced blob (`git cat-file --batch`).
2. Zero-leak rule storage: Forbidden identifiers and paths are stored strictly as domain-separated
   salted SHA-256 digests over `[a-z0-9_./-]` spans so this script itself never leaks confidential
   project codenames or unlaunched staging URLs when shipped on `public-main`.
3. Immediate abort (`exit 1`) on any match or on any attempt to push a branch other than
   `refs/heads/public-main -> refs/heads/main` to `origin`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

PUBLIC_BASE_COMMIT_SHORT = "2c8a99f"
ZERO_OID = "0" * 40
FIREWALL_SALT = b"neural-mri-public-firewall-v1:"
MAX_SCAN_BLOB_BYTES = 32 * 1024 * 1024  # 32 MiB cap for text/JSON/HTML/SVG/code blobs

# Salted SHA-256 digests of all 74 lowercased forbidden terms & paths (67 spec terms + 7 defense-in-depth guards).
FORBIDDEN_TERM_DIGESTS: dict[str, str] = {
    # Wave 12..12.3 / Cyber & Executive Observatory (13 rules)
    "e1689ecb01b65d3f477114ce82cd6fcd00f6747656c812c388bc407633a5d7c3": "W12_01",
    "7cef2bad58283c42a045ee19467da89f61c2e7e8aa3e459107326b7f5eab58d8": "W12_02",
    "5ec3c6b3f5658430d47d0584f511b18c8d8d9d6c4a61e94b808c0f2a692705ef": "W12_03",
    "d982020324ecbef68c0dd0670c64938be2ca91917dede2d73ffc2e03908c0e95": "W12_04",
    "c0f708aa73be5b4c8faa7918f651d6206ee3becd433a9a0a1553912d593d62c3": "W12_05",
    "70d961ee7469cda2c048b77a94ab3d0b4806789ab0b7c7f60791530679729db2": "W12_06",
    "2819f99599852b220ed3a7de917c96019276982928206ef02c185ad47009cbaf": "W12_07",
    "76b2d0485c12a8d77fc08595ef025a0990c4cacff9ee7b36f06793ef1c756347": "W12_08",
    "b00ba764a128367878c042e8d8a66abdf8a5782f240be8896e2ccf436b730344": "W12_09",
    "e55a65db9d4b07b952b55745271745ccff41321fa2dade4f8aaa0860dc3bd994": "W12_10",
    "20b5f8a0cda5a4008656e62136bd49533dbc4c23c07e4501b10587fe6736c73b": "W12_11",
    "3f8103d2e9a13427353f68c9de1600af125192d7e056c8c11bab20b32aec1ad3": "W12_12",
    "51fbc63e504a95b81207b7d4aa90558828c863c1edfbe0244f69ce0e56f7aadd": "W12_13",
    # Wave 9 / 9.1 & Dense Compiler (11 rules)
    "9409cd38c686f7d3ff25f94cb1aed64b9cabeff33bcfd22568eb5849f4315c75": "W09_14",
    "bfb3662458db49a91ed4526fb0261dfde55efab6b399e70d6ed7ca19f8cd70a6": "W09_15",
    "9e2833ece6a044d7d6227328476b11613307190c79c27c377e13912ed42aa3c7": "W09_16",
    "b1bf06767ded9a6008bca91db7ad5f79e4158a86e7af3330a78cde3229a091cd": "W09_17",
    "d9cd743a20378bb86a421a035e134f69f7d7be042345e37c9ab09b4a14779efa": "W09_18",
    "e9df44873554aa1b4296cd17e42403a65f308747ab4a2f6e76582b3433ddf072": "W09_19",
    "f0da233afdd62dc2c90572c9ae571d15f0e1daf8e547f65b34758c43c1df6cec": "W09_20",
    "c93281e2528a8ccd1214216917755ed29403b823df7cd462068c4d23f8146338": "W09_21",
    "c6642e6eeacafd07c56ed5619214e366d62112817751939a37e0529a58fe01f7": "W09_22",
    "f04e68832332cb11c471d3b6b1c1d4d9dda5b81d38adb085b3ae45030fc86113": "W09_23",
    "a6fa4d14e701e89b0dedc17652e2c3cd2a65d7e2d71ab758bcfcb1bf30be9b23": "W09_24",
    # Wave 13 & Wave 16 Continuum Sensors / Rollout Governors (8 rules)
    "08cc5fea90b2165b11671981b82a6a38a07ad9f7b224bc786411644c35a1ce34": "W13_16_25",
    "7f7fa5b219ab17757635eca1e847fa832c2639615359b18dfac377a585249074": "W13_16_26",
    "1482f2528f2db713b752ea0116c270b101af40dc68a3b311c033fee2ebe45b30": "W13_16_27",
    "0bd603979911db407d28fc1773ddeffde22a5d43b40f0b655b32816022de3cfe": "W13_16_28",
    "9b077b010eb486fa6ed48788e51e2afa1318d67f88e50d902299ae37eef865bf": "W13_16_29",
    "2efb4d1ab33478c82503570edae47760f5c9054cad5efb42328b9fad09c006f0": "W13_16_30",
    "06c085dc290ea7c1ff433e9b0a3cf21118dbd93460fa4ab010cf340565d597ad": "W13_16_31",
    "43031da9227b0752cb1a77aac5f31cdf7c606cdbfcac6349d0ee5f1ba9a94ff1": "W13_16_32",
    # Wave 14 & Wave 14.1 Volatility / Structure Strategies (11 rules)
    "76f8bba6d76f52696fc41e012ef5b2f3f4e9dcc9ecbf2b18060c52b2e491d2dd": "W14_33",
    "e24b4815059a4a9d419c772eb879d5d0bf8c2204cfea5d47518a14a02a99b769": "W14_34",
    "6269aa8c7b474fe3f240034eb59893779498d9e325f8f9ff341ff207d3890491": "W14_35",
    "8d518aeed019af4720a1f0c9ebf457a9ea7601ad3d5f76de755b1860ece04c67": "W14_36",
    "effb835fc029a327e2a06c07f985fc577f3600b085b2ac007ed311f31f84257d": "W14_37",
    "a3b7783e148945e8496a23c5cadcfc5a52c12e538b5b0f3d7392237acc83a33a": "W14_38",
    "e9fb2cee9384fa25cba243ffad38eb4b646aa836a0b2e9849d95f639d269a93a": "W14_39",
    "1ce43736219f147254de9e0f12f9b194312a697b591373db21f35be60aeafce1": "W14_40",
    "4be311d47b156664a2acccad06e92e7ab14dbfd40b76c39224a5e6384bb02bf0": "W14_41",
    "77b5e7f6e099f54110359662d9efa4bc2d26d65829312ced3235ed2a32928742": "W14_42",
    "b0b2a63a4e884ec4cb6e6bdff20b669fc1dae7d1b370819f7e815981e9d6b06c": "W14_43",
    # Internal Monorepo Waves 15 / 17 / 18 / 20-Act-II & Staged Private Targets (20 rules)
    "fc9060f00312591d7c668ed32189d784b6fddd63f844dd2c8ba0cc6e299dc9ae": "W15_20_ACT2_44",
    "b0e571d630439dd1e65741dec6724689056b24386e0b4fcd2dcf709a8db92c2e": "W15_20_ACT2_45",
    "71a434f377c4501ae3f09dcd308db625f25e5484ec8b48244e8ce80262018e0f": "W15_20_ACT2_46",
    "88c3d062810dc70c95e8a74919340bde8180b827c1251a6a13ff0ecdcef38d43": "W15_20_ACT2_47",
    "9c3467cc42d0b538cc40541d8417664399c07c76e0e4f892ea4ecf8092b71fee": "W15_20_ACT2_48",
    "9affad496f1640601e41746d95d45f710215cc2dc0d5ab9340f870fe946181da": "W15_20_ACT2_49",
    "c17bb95a3b535469623cc003bdb214d2722cd6062fb0cf7796a5c84751ea45d0": "W15_20_ACT2_50",
    "78866b7a6c3de57a2e1ddfb50379765236504d4fe6fe1bab86236360fc48fae9": "W15_20_ACT2_51",
    "1b6d2bdd40ed3cc090becfeff6b859ec367af16c05041c5a7d6b59b7f35d5160": "W15_20_ACT2_52",
    "db5136a26779b25525b1f6ab782c732cf67315fcc5e83be494428de9f82dffd1": "W15_20_ACT2_53",
    "0b430ece315d659e4fd05841b1bb204732928ad046f48c737223c5a32a7def30": "W15_20_ACT2_54",
    "e7f93b68c22edb91a1d0ad88ca2a37f30a5cd0f6576f3b628c2e05d6d55eea13": "W15_20_ACT2_55",
    "4c2cb816155c20dd79b11bb6f50c2589f20f16d4b7b04aa87928712b0716cc01": "W15_20_ACT2_56",
    "68a303afc7d700d0dae3cbfa366177f250ba20e72bc8a9745c7658b9bfe29c3d": "W15_20_ACT2_57",
    "16afb6726ddfdf3709096b8d408eb9f05c9022f61a099191c993ddbb72b7cf50": "W15_20_ACT2_58",
    "7c1eae66d1087c04a8da4bd1e183b4c0369838714599187e4b74702f60a58c3e": "W15_20_ACT2_59",
    "7f1ee4101a02821599046ee00e2431e78f71c40862aa50a0bacc6b241a8df3d1": "W15_20_ACT2_60",
    "bd795e90e0aab6ee9ccec91623c64c4fa23bc06060949954069faf1434c8e953": "W15_20_ACT2_61",
    "8f4a742ac02099ee390dd5b234904f6ed5bed93aa54f1cff154fd236223be3e3": "W15_20_ACT2_62",
    "455df5949e236711345ae49ad92232c5015ae9b1a4638f2c65ab47edef0b2173": "W15_20_ACT2_63",
    # Waves 19, 20, 21, Stage A Drivers & Vault Notice (11 rules)
    "25c465f0ac034ffd8d2a8b10a00d5024618acd3f3f53f45b9e066858f14321d6": "W19_21_STAGEA_64",
    "db11ec44dff9d0deffaf8e8fcf3e39d635a24f51d41713a6934a83ded4a9011e": "W19_21_STAGEA_65",
    "29cf1e68e4f06d1292d6c600839293725773b32c35a85528d1d9f202fb3938ae": "W19_21_STAGEA_66",
    "20472dcf803b9eadbea4ec35956a7f6fc72a27576ad8bba6c0e24ee8f2fbf041": "W19_21_STAGEA_67",
    "767e9fb3e49544cbe6c6cdd27086598186db8a2a587d22244ace955fdb4c12a0": "W19_21_STAGEA_68",
    "00dca89937446c13e629c385cfebe5d7c47aaa0bfd3c35ca274b2e791ea047d0": "W19_21_STAGEA_69",
    "775ba78827928f92f3062c84e9e8862c2678a472193c9c0e32db570989b3dea6": "W19_21_STAGEA_70",
    "e535172c96d8f571ec9d61ba7f2ec91bda7ddc5f9d6d4442a4ec0c8aa5011541": "W19_21_STAGEA_71",
    "59fc64206bb70fbda3291151cd3bdde7e8baf989649affc83b62461fcd3ff931": "W19_21_STAGEA_72",
    "177db88f108a8927d692bfb13164a4620c9229278dddb70cdca8e88039a04f8b": "W19_21_STAGEA_73",
    "c1a148ea399c3430abf11e86fd50f7c56ee0fd550effe062aba2fa59220bd277": "VAULT_META_74",
}

FORBIDDEN_LENGTHS: tuple[int, ...] = (
    7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 33
)
_SPAN_RE = re.compile(r"[a-z0-9_./-]{7,}")


def digest_term(term: str) -> str:
    """Compute the canonical salted SHA-256 digest for a case-insensitive term."""
    return hashlib.sha256(FIREWALL_SALT + term.lower().encode("utf-8")).hexdigest()


def is_trusted_private_remote(remote_name: str, remote_url: str) -> bool:
    """Fail-closed check: only `private` pointing to `neural-mri-lab` bypasses public firewall."""
    rn = (remote_name or "").strip()
    ru = (remote_url or "").strip().lower()
    if rn != "private":
        return False
    if "neural-mri-lab" not in ru:
        return False
    if ru.endswith("neural-mri") or ru.endswith("neural-mri.git"):
        return False
    return True


def is_public_origin_remote(remote_name: str, remote_url: str) -> bool:
    rn = (remote_name or "").strip()
    ru = (remote_url or "").strip().lower()
    if rn == "origin":
        return True
    if "scasella/neural-mri" in ru and "neural-mri-lab" not in ru:
        return True
    return False


def _scan_single_token(tok: str) -> tuple[tuple[str, str], ...]:
    n = len(tok)
    raw = tok.encode("ascii")
    matches: list[tuple[str, str]] = []
    seen_rules: set[str] = set()
    for length in FORBIDDEN_LENGTHS:
        if length > n:
            break
        limit = n - length + 1
        for i in range(limit):
            sub = raw[i : i + length]
            h = hashlib.sha256(FIREWALL_SALT + sub).hexdigest()
            rule_id = FORBIDDEN_TERM_DIGESTS.get(h)
            if rule_id is not None and rule_id not in seen_rules:
                seen_rules.add(rule_id)
                matches.append((rule_id, sub.decode("ascii")))
    return tuple(matches)


def scan_text_for_forbidden_terms(
    text: str,
    *,
    token_cache: dict[str, tuple[tuple[str, str], ...]] | None = None,
) -> list[dict[str, str]]:
    """Scan arbitrary text case-insensitively for any of the 74 forbidden terms/paths."""
    cache = token_cache if token_cache is not None else {}
    found: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for tok in set(_SPAN_RE.findall(text.lower())):
        res = cache.get(tok)
        if res is None:
            res = _scan_single_token(tok)
            cache[tok] = res
        for rule_id, matched in res:
            pair = (rule_id, matched)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                found.append({"rule_id": rule_id, "matched": matched})
    found.sort(key=lambda d: (d["rule_id"], d["matched"]))
    return found


def _git_out(repo_dir: Path, args: list[str]) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=str(repo_dir),
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _commit_exists(repo_dir: Path, rev: str) -> str | None:
    if not rev or rev == ZERO_OID:
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return proc.stdout.strip()
    return None


def _is_ancestor(repo_dir: Path, anc: str, desc: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", anc, desc],
        cwd=str(repo_dir),
        capture_output=True,
    )
    return proc.returncode == 0


def _scan_blobs_batch(
    repo_dir: Path,
    blob_to_path: dict[str, str],
    token_cache: dict[str, tuple[tuple[str, str], ...]],
) -> tuple[int, list[dict[str, str]]]:
    """Stream all candidate object OIDs through `git cat-file --batch-check` and `--batch`."""
    if not blob_to_path:
        return 0, []

    oids = sorted(blob_to_path.keys())
    chk = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
        cwd=str(repo_dir),
        input="\n".join(oids) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    valid_blobs: list[str] = []
    for ln in chk.stdout.splitlines():
        parts = ln.strip().split()
        if len(parts) == 3 and parts[1] == "blob":
            size_b = int(parts[2])
            if size_b <= MAX_SCAN_BLOB_BYTES:
                valid_blobs.append(parts[0])

    if not valid_blobs:
        return 0, []

    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=str(repo_dir),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    req_bytes = ("\n".join(valid_blobs) + "\n").encode("ascii")
    # Write all blob requests then parse framed responses `<oid> blob <size>\n<bytes>\n`
    proc.stdin.write(req_bytes)
    proc.stdin.close()

    violations: list[dict[str, str]] = []
    scanned = 0
    out_stream = proc.stdout
    while True:
        header = out_stream.readline()
        if not header:
            break
        hdr_parts = header.decode("ascii", errors="replace").strip().split()
        if len(hdr_parts) < 3 or hdr_parts[1] != "blob":
            continue
        b_oid = hdr_parts[0]
        b_size = int(hdr_parts[2])
        payload = out_stream.read(b_size)
        _ = out_stream.read(1)  # trailing LF
        scanned += 1
        text = payload.decode("latin1")
        hits = scan_text_for_forbidden_terms(text, token_cache=token_cache)
        if hits:
            rel_hint = blob_to_path.get(b_oid, "<blob>")
            for h in hits:
                violations.append(
                    {
                        "kind": "blob_content",
                        "location": f"{rel_hint} ({b_oid[:12]})",
                        "rule_id": h["rule_id"],
                        "matched": h["matched"],
                    }
                )
    proc.wait()
    return scanned, violations


def scan_commit_range(
    repo_dir: Path,
    base_oid: str | None,
    target_oid: str,
) -> dict[str, Any]:
    """Forensically scan commit messages, touched history paths, full tree paths, and all introduced blobs."""
    repo_dir = Path(repo_dir).resolve()
    target_full = _commit_exists(repo_dir, target_oid)
    if target_full is None:
        raise ValueError(f"Target commit {target_oid!r} does not exist in {repo_dir}")

    base_full = _commit_exists(repo_dir, base_oid or "")
    if base_full is None:
        pub_anchor = _commit_exists(repo_dir, PUBLIC_BASE_COMMIT_SHORT)
        if pub_anchor is not None and _is_ancestor(repo_dir, pub_anchor, target_full):
            base_full = pub_anchor

    rev_spec = f"{base_full}..{target_full}" if base_full is not None else target_full
    token_cache: dict[str, tuple[tuple[str, str], ...]] = {}
    violations: list[dict[str, str]] = []

    # 1. Full tree paths at target_oid
    tree_paths = [
        ln.strip()
        for ln in _git_out(repo_dir, ["ls-tree", "-r", "--name-only", target_full]).splitlines()
        if ln.strip()
    ]
    for p in tree_paths:
        for h in scan_text_for_forbidden_terms(p, token_cache=token_cache):
            violations.append(
                {
                    "kind": "tree_path",
                    "location": p,
                    "rule_id": h["rule_id"],
                    "matched": h["matched"],
                }
            )

    # 2. Outgoing commits: commit messages + all historical touched paths (catches git-rm history leaks!)
    commits = [
        ln.strip()
        for ln in _git_out(repo_dir, ["rev-list", rev_spec]).splitlines()
        if ln.strip()
    ]
    for c_oid in commits:
        msg = _git_out(repo_dir, ["log", "-n", "1", "--format=%B", c_oid])
        for h in scan_text_for_forbidden_terms(msg, token_cache=token_cache):
            violations.append(
                {
                    "kind": "commit_message",
                    "location": c_oid[:12],
                    "rule_id": h["rule_id"],
                    "matched": h["matched"],
                }
            )
        touched = [
            ln.strip()
            for ln in _git_out(
                repo_dir, ["diff-tree", "--no-commit-id", "--name-only", "-r", "--root", c_oid]
            ).splitlines()
            if ln.strip()
        ]
        for tp in touched:
            for h in scan_text_for_forbidden_terms(tp, token_cache=token_cache):
                violations.append(
                    {
                        "kind": "history_path",
                        "location": f"{tp} (commit {c_oid[:12]})",
                        "rule_id": h["rule_id"],
                        "matched": h["matched"],
                    }
                )

    # 3. Every object/blob introduced across rev_spec (even if deleted in a subsequent commit!)
    blob_to_path: dict[str, str] = {}
    if commits:
        obj_lines = _git_out(repo_dir, ["rev-list", "--objects", rev_spec]).splitlines()
        for ln in obj_lines:
            ln_s = ln.strip()
            if not ln_s:
                continue
            parts = ln_s.split(" ", 1)
            oid = parts[0]
            hint = parts[1].strip() if len(parts) > 1 else ""
            if hint or oid not in blob_to_path:
                blob_to_path[oid] = hint or "<object>"

    blobs_scanned, blob_violations = _scan_blobs_batch(repo_dir, blob_to_path, token_cache)
    violations.extend(blob_violations)

    return {
        "ok": len(violations) == 0,
        "base_oid": base_full,
        "target_oid": target_full,
        "rev_spec": rev_spec,
        "commits_scanned": len(commits),
        "paths_scanned": len(tree_paths),
        "blobs_scanned": blobs_scanned,
        "violations": violations,
    }


def evaluate_pre_push(
    repo_dir: Path,
    remote_name: str,
    remote_url: str,
    stdin_lines: list[str],
    *,
    enforce_origin_refspec: bool = True,
) -> tuple[int, str]:
    """Evaluate a `git push` operation and return `(exit_code, diagnostic_message)`."""
    repo_dir = Path(repo_dir).resolve()
    if is_trusted_private_remote(remote_name, remote_url):
        return 0, f"[git-guard] Verified private R&D vault remote '{remote_name}' ({remote_url}); push allowed."

    all_violations: list[dict[str, str]] = []
    summaries: list[str] = []
    check_refspec = enforce_origin_refspec and is_public_origin_remote(remote_name, remote_url)

    for raw in stdin_lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 4:
            continue
        local_ref, local_oid, remote_ref, remote_oid = parts
        if local_oid == ZERO_OID:
            # Remote ref deletion
            continue

        if check_refspec and (local_ref != "refs/heads/public-main" or remote_ref != "refs/heads/main"):
            all_violations.append(
                {
                    "kind": "forbidden_refspec",
                    "location": f"{local_ref} -> {remote_ref}",
                    "rule_id": "ORIGIN_REFSPEC_LOCK",
                    "matched": f"only refs/heads/public-main -> refs/heads/main may push to {remote_name}",
                }
            )

        res = scan_commit_range(repo_dir, remote_oid, local_oid)
        summaries.append(
            f"{res['rev_spec']} ({res['commits_scanned']} commits, {res['paths_scanned']} paths, {res['blobs_scanned']} blobs)"
        )
        all_violations.extend(res["violations"])

    if all_violations:
        lines = [
            "========================================================================",
            f"[FIREWALL BLOCKED] Push to non-private remote '{remote_name}' ({remote_url}) ABORTED!",
            f"Detected {len(all_violations)} private/proprietary violation(s):",
        ]
        for v in all_violations[:25]:
            lines.append(
                f"  - [{v['rule_id']}] ({v['kind']}) {v['location']}: matched '{v['matched']}'"
            )
        if len(all_violations) > 25:
            lines.append(f"  ... and {len(all_violations) - 25} additional violation(s).")
        lines.append("========================================================================")
        return 1, "\n".join(lines)

    joined = "; ".join(summaries) if summaries else "no outgoing commits"
    return 0, f"[git-guard] Public release firewall PASS for '{remote_name}': {joined} (0 violations)."


HOOK_SCRIPT_CONTENT = """#!/bin/sh
# Auto-installed by scripts/install_git_guards.py — DO NOT REMOVE
set -eu

REMOTE_NAME="${1:-}"
REMOTE_URL="${2:-}"

TOPLEVEL="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
COMMON_DIR="$(git rev-parse --git-common-dir 2>/dev/null || echo .git)"
case "$COMMON_DIR" in
  /*) COMMON_ROOT="$(dirname "$COMMON_DIR")" ;;
  *)  COMMON_ROOT="$(cd "$TOPLEVEL/$COMMON_DIR/.." 2>/dev/null && pwd || echo "$TOPLEVEL")" ;;
esac

if [ -f "$TOPLEVEL/scripts/install_git_guards.py" ]; then
  GUARD_SCRIPT="$TOPLEVEL/scripts/install_git_guards.py"
elif [ -f "$COMMON_ROOT/scripts/install_git_guards.py" ]; then
  GUARD_SCRIPT="$COMMON_ROOT/scripts/install_git_guards.py"
else
  echo "[FIREWALL BLOCKED] Cannot locate scripts/install_git_guards.py; failing closed." >&2
  exit 1
fi

exec python3 "$GUARD_SCRIPT" --pre-push "$REMOTE_NAME" "$REMOTE_URL"
"""


def install_pre_push_hook(repo_dir: Path) -> Path:
    """Install `.git/hooks/pre-push` in the repository's common git directory."""
    repo_dir = Path(repo_dir).resolve()
    common_raw = _git_out(repo_dir, ["rev-parse", "--git-common-dir"]).strip()
    common_dir = Path(common_raw)
    if not common_dir.is_absolute():
        common_dir = (repo_dir / common_dir).resolve()
    hooks_dir = common_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-push"
    hook_path.write_text(HOOK_SCRIPT_CONTENT, encoding="utf-8")
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return hook_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install or run the Neural MRI git pre-push firewall.")
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Git repository directory (defaults to repo root).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install .git/hooks/pre-push into the repository's common git hooks directory.",
    )
    parser.add_argument(
        "--pre-push",
        nargs=2,
        metavar=("REMOTE_NAME", "REMOTE_URL"),
        help="Run as git pre-push hook reading ref updates from stdin.",
    )
    parser.add_argument(
        "--audit-range",
        nargs=2,
        metavar=("BASE_OID", "TARGET_OID"),
        help="Audit an explicit commit range <BASE_OID>..<TARGET_OID>.",
    )
    args = parser.parse_args(argv)

    repo_dir = args.repo_dir.resolve()
    if args.pre_push is not None:
        r_name, r_url = args.pre_push
        stdin_lines = sys.stdin.read().splitlines()
        code, msg = evaluate_pre_push(repo_dir, r_name, r_url, stdin_lines)
        stream = sys.stderr if code != 0 else sys.stdout
        print(msg, file=stream)
        return code

    if args.audit_range is not None:
        base_oid, target_oid = args.audit_range
        res = scan_commit_range(repo_dir, base_oid, target_oid)
        if not res["ok"]:
            print(
                f"[FIREWALL AUDIT FAILED] {res['rev_spec']}: {len(res['violations'])} violation(s)",
                file=sys.stderr,
            )
            for v in res["violations"][:25]:
                print(
                    f"  - [{v['rule_id']}] ({v['kind']}) {v['location']}: matched '{v['matched']}'",
                    file=sys.stderr,
                )
            return 1
        print(
            f"[FIREWALL AUDIT PASS] {res['rev_spec']}: "
            f"{res['commits_scanned']} commits, {res['paths_scanned']} paths, {res['blobs_scanned']} blobs, 0 violations."
        )
        return 0

    # Default action (or --install): install .git/hooks/pre-push
    hook_path = install_pre_push_hook(repo_dir)
    print(f"[git-guard] Installed pre-push firewall hook at {hook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
