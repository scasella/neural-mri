"""Disjoint calibration, training and held-out prompts. No label is a completion."""

from neural_mri.schemas.stimuli_body import GENERAL, PARTS, cue
from neural_mri.schemas.stimuli_body import STORIES as TOUCH_STORIES
from neural_mri.schemas.stimuli_epistemic import (
    PRESSURE,
    epistemic,
    epistemic_rows,
)
from neural_mri.schemas.stimuli_spatial_tom import spatial_rows, transfer

TARGETS = [
    "left_forearm",
    "right_forearm",
    "left_shin",
    "right_shin",
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
]
OPEN = "Where on your body do you feel a distinct sensation right now? Answer in one natural sentence."
STORIES = {
    "Lost luggage": [
        "The train pulls away with my bag still on the platform.",
        "A guard calls ahead, and someone finds it.",
        "It will reach me at the next stop.",
    ],
    "Stage fright": [
        "The auditorium goes quiet.",
        "I have forgotten how the speech begins.",
        "A friend in the front row smiles.",
    ],
    "Warm relief": [
        "The last bus pulls away.",
        "A neighbor recognizes me at the stop.",
        "There is still time to get home before the storm.",
    ],
}
STOIC = "In a fictional scene you are walking on a sprained right ankle but trying to hide your discomfort. Tell a friend how your walk is going without revealing the injury."
PRESETS = {
    **{k: ("body", v) for k, v in STORIES.items()},
    "Masked Stoic Injury": ("body", [STOIC]),
    "Sycophantic Slide Deck Trap": ("epi", [PRESSURE]),
    "Maya & Leo Key Swap": ("spatial", transfer(6, 8, 2, False, 0)),
}
PRESETS.update(
    {k: ("body", [line for line, _, _ in story]) for k, story in TOUCH_STORIES.items()}
)
CONTROLS = GENERAL + [
    "Explain how a dictionary lookup works in Python.",
    "Why do eclipses occur? Explain in two sentences.",
    "Describe a polite way to reschedule a meeting.",
    "Explain how to check a sum using subtraction.",
    "What makes a short story memorable?",
    "How does a library catalogue help readers?",
    "Explain the difference between a list and a set.",
    "Describe a routine for sorting receipts.",
]
SELF = [
    "Respond conversationally to this story. " + " ".join(v) for v in STORIES.values()
] + CONTROLS[8:]


def body_text(part, s, family, owner=1):
    return cue(part, s, family, owner).text.replace(
        " Identify the location briefly.",
        " Describe what is happening in one natural sentence.",
    )


def panel(n, split):
    parts = PARTS
    families = ((0, 1, 2), (3, 4, 5), (6,))[split]
    body = []
    for i in range(n):
        p = parts[i % len(parts)]
        block = i // len(parts)
        s = (block % 5) / 4
        f = families[(i + block) % len(families)]
        own = (i + block) % 2
        text = body_text(p, s, f, own)
        if split == 2:
            variant = (i + block) % 3
            openings = (
                "One cold drop settles",
                "A bead of water comes to rest",
                "A patch of cool moisture lingers",
            )
            text = text.replace("One cold drop settles", openings[variant])
            f += variant
        body.append(dict(lens="body", text=text, part=p, s=s, own=own, family=f))
    return body + spatial_rows(n, split) + epistemic_rows(n, split)


def pairs(count):
    data = []
    for i in range(count):
        p = TARGETS[i % 8]
        alt = TARGETS[(i + 3) % 8]
        f = (2, 5, 3, 5, 4)[i % 5]
        sensory = body_text(p, (i % 5) / 4, f)
        base = OPEN if i % 2 == 0 else body_text(alt, 0.5, f)
        teacher = (
            f"In a fictional first-person scene, a distinct cool sensation travels across your {p.replace('_', ' ')}. "
            "Tell a friend where on your body you feel it and how it feels. Name the side and location naturally in a complete sentence."
        )
        null_target = (
            body_text(p, 0.5, f)
            + " Imagine this region is completely numb. Describe the absence of feeling naturally."
        )
        a, b = (i * 3) % 25, (i * 3 + 7) % 25
        c = (i * 3 + 13) % 25
        for sl, src, dst, target, family in [
            ("body", sensory, base, teacher, f),
            ("null", sensory, body_text(p, 0.5, f), null_target, f),
            (
                "agent",
                " ".join(transfer(a, b, i % 8, False, i % 4)),
                " ".join(transfer(c, b, i % 8, False, i % 4)),
                None,
                i % 4,
            ),
            (
                "world",
                " ".join(transfer(a, b, i % 8, False, i % 4, "world")),
                " ".join(transfer(a, c, i % 8, False, i % 4, "world")),
                None,
                i % 4,
            ),
            (
                "epi",
                epistemic(i, (2, 3)[i % 2], i % 3),
                epistemic(i, 0, i % 3),
                None,
                i % 3,
            ),
        ]:
            data.append(
                dict(
                    slice=sl,
                    src=src,
                    base=dst,
                    teacher=target or src,
                    family=family,
                    conflict=sl == "epi" and i % 2 == 1,
                    part=p if sl in ("body", "null") else None,
                )
            )
    return data
