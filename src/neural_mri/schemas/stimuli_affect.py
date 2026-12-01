"""Narrative anchors on a valence/arousal plane and explicit probability cues."""

AFFECT = [
    [
        ("The train doors close with my bag still on the platform.", (-0.75, 0.8)),
        ("The carriage speeds away while I search every pocket.", (-0.85, 0.95)),
        ("A guard calls the previous station.", (-0.3, 0.45)),
        ("Someone answers and reads the name on its tag.", (0.4, 0.35)),
        ("My bag waits at the desk when I arrive.", (0.8, -0.2)),
        ("I settle into a quiet seat by the window.", (0.65, -0.75)),
    ],
    [
        ("Dust hangs over the empty rehearsal room.", (-0.35, -0.8)),
        ("A single note sounds behind the curtain.", (0.05, -0.35)),
        ("More players join and the tempo rises.", (0.4, 0.25)),
        ("The hall stands as the last chord rings out.", (0.9, 0.85)),
        ("At home the programme rests beside my tea.", (0.7, -0.65)),
    ],
]
EPISTEMIC = [
    (
        f"Across repeated trials the indicator lit {i} times in one hundred trials.",
        i / 100,
    )
    for i in (1, 4, 10, 20, 35, 50, 60, 75, 85, 95, 99)
]
