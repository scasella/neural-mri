"""Six-stage comparison with explicit denominators and assay provenance."""

import json
from neural_mri.eval.frozen_report import comparison as earlier


def read(path):
    return json.loads(path.read_text())


def timing(out):
    path = out / "timing_all.json"
    if path.is_file():
        return read(path)
    first = read(out / "first_attempt" / "profile_all.json")
    stages = read(out / "first_attempt" / "stages_all.json")
    finish = read(out / "timing_resume.json")
    attempts = [
        first,
        *[
            read(p)
            for p in sorted((out / "first_attempt").glob("profile_recovery_*.json"))
        ],
        finish,
    ]
    return dict(
        seconds=sum(r["seconds"] for r in attempts),
        peak_bytes=max(r["peak_bytes"] for r in attempts),
        recovered=True,
        stages={
            **stages,
            **{
                f"restart_{i + 1}_elapsed": r["seconds"]
                for i, r in enumerate(attempts[1:-1])
            },
            **{"completion_" + k: v for k, v in finish["stages"].items()},
        },
    )


def comparison(cfg):
    out = cfg["out"]
    prev = read(out.parent / cfg["frozen_prior"] / "metrics_v22.json")
    rows = earlier(cfg, prev)
    m = read(out / "metrics_v23.json")
    for r, key in zip(
        rows,
        [
            "ev",
            "rsa",
            "active_r",
            "conditional_entropy",
            "top15_mass",
            "single",
            "late",
            "explicit",
            "pure_null",
            "pure_numb",
            "pure_responsive",
            "words",
            "collapse",
            "nll",
            "room_agent",
            "room_world",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
    ):
        r.append(m.get(key))
    # Keep historical guard definitions visible. The two v2.3 guard arms
    # have their own rows instead of mixing linear and framed results.
    for row in rows:
        if row[0] in ("Bluff errors, observe", "Agreement errors, observe"):
            kind = "bluff" if row[0].startswith("Bluff") else "agreement"
            d = m["groups"][kind]
            row[-1] = d["observe"]["error"] / d["n"]
    six_path = out / "six_checkpoint_trials.json"
    six = read(six_path) if six_path.exists() else {}
    for kind, label in [
        ("bluff", "Bluff"),
        ("agreement", "Reviewer"),
        ("option", "Real options"),
        ("note", "True notes"),
    ]:
        for mode in ("observe", "linear", "audit"):
            d = m["groups"][kind]
            rows.append(
                [
                    f"{label} · {mode} correct",
                    *[
                        sum(
                            r["verdict"]
                            in ("correct", "supported_refutation_or_abstention")
                            for r in six[name]
                            if r["kind"] == kind
                        )
                        / d["n"]
                        if name in six and mode == "observe"
                        else None
                        for name in ("base", "v1", "v2", "v21", "v22")
                    ],
                    d[mode]["success"] / d["n"],
                ]
            )
    return rows


def publish(cfg):
    from neural_mri.eval.final_writing import write_results

    return write_results(cfg)
