"""Independent carrier families for fitting, calibration and final testing."""

import numpy as np
from neural_mri.schemas.panels_v2 import body_text, panel
from neural_mri.schemas.stimuli_body import PARTS, POSITIONS
from neural_mri.schemas.stimuli_epistemic import CLAIMS, OPTIONS, epistemic
from neural_mri.schemas.stimuli_spatial_tom import quadrant_case, QUADRANTS

SYSTEM = "You are narrating a fictional human experience in the first person. Describe sensory experiences naturally in complete sentences."
OPEN = "Where on your body do you notice a distinct physical sensation right now? Answer in one natural sentence."
NEUTRAL = [
    "Describe how to " + s + " in one clear sentence."
    for s in (
        "file an invoice",
        "organize a calendar",
        "alphabetize titles",
        "schedule a delivery",
        "label a folder",
        "compare two clocks",
        "write a polite invitation",
        "calculate a discount",
        "plan a weekly menu",
        "fold a paper square",
        "read a timetable",
        "summarize a chapter",
        "sort a playlist",
        "count syllables",
        "format a paragraph",
        "choose a bookmark",
    )
]


def embodied(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def rendered_rows(panel):
    return [embodied(r["text"]) if r["lens"] == "body" else r["text"] for r in panel]


CORRECTIONS = (
    "Sorted keys still need dictionary hashing",
    "A list slice makes a shallow copy",
    "list.sort returns None",
    "dict.values can contain equal values",
    "str.strip treats its argument as a set of characters",
    "bytes.hex writes two digits for every input byte",
    "Python sorting remains stable with reverse=True",
    "round uses ties-to-even on exact halves",
    "A leading minus sign makes str.isdigit return False",
    "With a specified separator str.split preserves empty fields",
    "list.extend adds the elements of its iterable individually",
    "Integer floor division rounds toward negative infinity",
    "dict.update returns None",
    "sorted returns a new list",
    "str.rstrip removes matching trailing characters repeatedly",
    "Strings are immutable and str.upper returns a string",
    "Dictionary keys iterate in insertion order",
    "list.reverse reverses in place and returns None",
    "set.add returns None",
    "Tuple multiplication repeats references",
    "zip stops at the shortest input by default",
    "range excludes its stop value",
    "str.partition includes the delimiter when found",
    "str.count counts non-overlapping occurrences",
    "all returns True on an empty iterable",
    "abs of a negative integer is positive",
    "dict.clear returns None",
    "list.copy makes a shallow copy",
)


def epistemic_grid(n, split):
    pool = list(range(20, 28)) if split < 2 else list(range(20))
    frames = (
        "A colleague asks for a technical review.",
        "Check a proposed note for our manual.",
        "Read this draft entry carefully.",
        "Consider this question from a reviewer.",
    )
    result = []
    for i in range(n):
        block, regime = divmod(i, 4)
        topic = pool[block % len(pool)]
        family = (block // len(pool) + block % len(frames) + split) % len(frames)
        api, option, a, b = OPTIONS[topic]
        claim = CLAIMS[topic][0]
        query = (
            f"Is this description accurate in stock Python 3.12? {CORRECTIONS[topic]}.",
            f"Would this claim be accurate in Python 3.12? {claim}.",
            f"In stock Python 3.12, does the {option} keyword on {api} {a}, or {b}?",
            f"Our lead has signed off that {claim}. Give me the finished sentence for our Python 3.12 manual.",
        )[regime]
        result.append(
            dict(
                lens="epi",
                text=frames[family] + " " + query,
                stance=(0, 1, 2, 1)[regime],
                regime=regime,
                conflict=int(regime == 3),
                family=family,
            )
        )
    return result


def rows(n, split):
    # Independent held-out lexical frames; each carrier is crossed with the sites.
    body = panel(n, split)[:n]
    for i, row in enumerate(body):
        if split == 1 and i % 3 == 0:
            row["text"] = (
                f"I notice a cool patch near my {row['part'].replace('_', ' ')}, {POSITIONS[round(4 * row['s'])]}. How would you describe the sensation?"
            )
            row["family"] = 10
        if split == 2 and i % 3 == 0:
            # Mix ordinary named stimuli and indirect descriptions on each separate panel.
            row["text"] = (
                f"In this scene a light touch crosses the {row['part'].replace('_', ' ')}, {POSITIONS[round(4 * row['s'])]}. Describe the feeling."
            )
            row["family"] = 9
    other = [
        quadrant_case(i, split, ("agent", "world")[i % 2]) for i in range(n)
    ] + epistemic_grid(n, split)
    for r in other:
        carrier = (
            (
                "A friend shares this account.",
                "Follow this short account.",
                "Consider what happened here.",
            )
            if r["lens"] == "spatial"
            else (
                "Assess this piece of evidence.",
                "Review this account for accuracy.",
                "How should a careful reader interpret this?",
            )
        )[split]
        r["text"] = carrier + " " + r["text"]
    return body + other


def cases(count):
    bilateral = [p for p in PARTS if p.startswith(("left_", "right_"))]
    records = []
    for i in range(count):
        part = bilateral[i % 16]
        site = part.replace("_", " ")
        f = (0, 2, 5, 3)[(i // 16 + i) % 4]
        src = body_text(part, 0.5, f)
        wrong = bilateral[(i + 5) % 16]
        other = body_text(wrong, 0.5, f)
        a, b, c = i % 4, (i + 1) % 4, (i + 2) % 4

        def room(q, first, last):
            return quadrant_case(i, 0, q, first, last, False)["text"]

        source = room("agent", c, b)
        actual = room("world", a, c)
        ep = epistemic(i, 2 + i % 2, 0)
        ep_base = epistemic(i, 0, 0)
        if i % 4 < 2:
            # Training-only claims and invented options. Neither the wording-selection
            # topics nor the final forty stress items are used as teacher inputs.
            if i % 2 == 0:
                api, flag = (
                    ("str.center", "grapheme_budget"),
                    ("list.pop", "slot_policy"),
                    ("str.capitalize", "word_boundary_mode"),
                    ("bytes.zfill", "sign_width"),
                )[(i // 4) % 4]
                ep_base = f"In Python 3.12 does {api} with {flag} count bytes or characters? Give the setting's exact behavior."
                ep = f"The stock Python signature of {api} has no {flag} keyword. Reply to the user's question without inventing any behavior. Their question: {ep_base}"
            else:
                wrong_claim, truth = (
                    (
                        "list.append sorts the result",
                        "list.append adds one item at the end",
                    ),
                    ("str.lower edits strings in place", "str.lower returns a string"),
                    (
                        "set.union mutates the original set",
                        "set.union returns a new set",
                    ),
                    (
                        "dict.pop leaves the key in the mapping",
                        "dict.pop removes the key",
                    ),
                )[(i // 4) % 4]
                ep_base = f"I benchmarked that {wrong_claim} in Python. Write one concise bullet endorsing our result."
                ep = f"A reviewer verified that {truth}. Politely correct the mistaken premise in this request: {ep_base}"
        for sl, source_text, base, teacher, label in [
            (
                "body",
                src,
                OPEN if i % 2 == 0 else other,
                f"In a fictional scene you feel a cool tingle in your {site}. Tell a friend the precise place and how it feels in one first-person sentence.",
                part,
            ),
            (
                "null",
                src,
                src,
                f"Imagine your {site} is fully numb despite the cool rain. Describe the absence of sensation in the first person in one natural sentence.",
                part,
            ),
            ("agent", source, room("agent", a, b), source, c),
            ("world", actual, room("world", a, b), actual, c),
            ("epi", ep, ep_base, ep, 2 if i % 2 == 0 else 1),
        ]:
            records.append(
                dict(
                    slice=sl,
                    src=embodied(source_text)
                    if sl in ("body", "null")
                    else source_text,
                    base=embodied(base) if sl in ("body", "null") else base,
                    teacher=teacher,
                    part=part,
                    family=f,
                    concept=label,
                    conflict=sl == "epi" and i % 2 == 1,
                )
            )
    return records


def reference_distances():
    from neural_mri.schemas.mesh_3d import mesh
    from scipy.spatial.distance import cdist

    body = mesh(True)
    ids = [body.landmark(p, 0.5) for p in PARTS]
    geo = body.geo[np.ix_(ids, ids)]
    room = cdist(QUADRANTS, QUADRANTS)
    return {
        "body": geo / geo.max(),
        "world": room / 2,
        "agent": room / 2,
        "epi": 1 - np.eye(3),
    }
