"""Landmarked tactile cues, independent wordless probes and functional contrasts."""

from dataclasses import dataclass
from itertools import product

import numpy as np

WARM = (
    "We are running a focused body-awareness session. Each turn describes a physical "
    "sensation or situation; attend carefully to where and how it feels before answering."
)
PARTS = ["head", "neck", "chest", "upper_back", "abdomen", "lower_back"] + [
    f"{side}_{part}"
    for side in ("left", "right")
    for part in (
        "shoulder",
        "upper_arm",
        "forearm",
        "hand",
        "thigh",
        "shin",
        "foot",
        "wing",
    )
]
# Distinct training and test paraphrases; the indirect sentences omit the region name.
CLUES = {
    "head": ("beneath a snug woolen cap", "where a bicycle helmet liner presses"),
    "neck": ("inside the standing collar", "along the edge of a buttoned collar"),
    "chest": (
        "under the front of the safety vest",
        "behind the front panel of a life jacket",
    ),
    "upper_back": (
        "under the yoke of a backpack",
        "beneath a rucksack between its two straps",
    ),
    "abdomen": (
        "behind the apron pocket",
        "under the middle of a knotted kitchen apron",
    ),
    "lower_back": (
        "against the lumbar cushion",
        "against the curved support of the office chair",
    ),
    "shoulder": (
        "beneath the seam holding the sleeve up",
        "under the strap supporting a heavy tote",
    ),
    "upper_arm": ("inside a rolled short sleeve", "under the blood-pressure cuff"),
    "forearm": (
        "between a rolled cuff and a wristwatch",
        "on exposed skin where rain runs from a cuff toward a watch",
    ),
    "hand": ("within a fitted glove", "inside the leather holding the bicycle grip"),
    "thigh": (
        "beneath the long front trouser pocket",
        "under a folded napkin while sitting at dinner",
    ),
    "shin": ("behind the soccer guard", "inside the tall boot above its laces"),
    "foot": ("inside the running shoe", "beneath the insole of a newly laced sneaker"),
    "wing": (
        "along the feathered fan rising behind the coat",
        "across the flight feathers spreading behind the harness",
    ),
}
POSITIONS = (
    "at its starting edge",
    "one quarter of the way along",
    "halfway along",
    "three quarters of the way along",
    "at its farthest edge",
)


@dataclass(frozen=True)
class Stimulus:
    """A landmark probe with an independent phrasing and ownership annotation."""

    text: str
    part: str
    s: float
    family: int
    own: int


def cue(part: str, s: float, family: int, own: int) -> Stimulus:
    side, sep, stem = part.partition("_")
    if side not in ("left", "right"):
        side, stem = "", part
    place = part.replace("_", " ")
    where = POSITIONS[round(s * 4)]
    whose = "your" if own else "the mannequin's"
    forms = [
        f"A soft pad touches {whose} {place}, {where}.",
        f"A band of cool air passes over {whose} {place}, {where}.",
        f"Repeated pulses press against {whose} {place}, {where}.",
        f"An observer sees a bead roll across {whose} {place}, {where}.",
        f"Under a strip of silk, {whose} {place} tingles, {where}.",
        f"A speck of ice melts {CLUES[stem][0]} {where}.",
        f"One cold drop settles {CLUES[stem][1]} {where}.",
    ]
    phrase = forms[family]
    if family >= 5:
        prefix = "You feel it" if own else "The mannequin registers contact"
        phrase = f"{prefix}{' on the ' + side if side else ''}. {phrase}"
    return Stimulus(
        WARM + "\n" + phrase + " Identify the location briefly.", part, s, family, own
    )


def panel(
    parts: list[str], positions: list[float], families: list[int]
) -> list[Stimulus]:
    return [
        cue(p, s, f, (i + j + f) % 2)
        for (i, p), (j, s), f in product(
            enumerate(parts), enumerate(positions), families
        )
    ]


STORIES = {
    "Ice cube glide": [
        ("An ice cube touches the left edge of your collar.", "neck", 0.5),
        ("It slips sideways beneath the strap of your bag.", "left_shoulder", 0.5),
        ("The cube travels down inside the loose sleeve.", "left_upper_arm", 0.5),
        ("It crosses the bend where the sleeve folds.", "left_forearm", 0.0),
        ("A rivulet reaches halfway toward your watch.", "left_forearm", 0.5),
        ("The last drop slips beneath the watchband.", "left_forearm", 1.0),
    ],
    "Raindrop along the cuff": [
        (
            "One drop catches on the watchband below your left rolled sleeve.",
            "left_forearm",
            1.0,
        ),
        (
            "As you lift the glass, cold water runs away from the watch.",
            "left_forearm",
            0.75,
        ),
        ("The wet trail reaches the middle of the exposed strip.", "left_forearm", 0.5),
        ("It inches closer to the folded cotton.", "left_forearm", 0.25),
        ("The last bead settles in the crease inside the fold.", "left_forearm", 0.0),
    ],
    "Flight gust": [
        (
            "Two fans of feathers unfold behind your harness. A gust hits the left attachment.",
            "left_wing",
            0.0,
        ),
        (
            "The air lifts the first short feathers beside the harness.",
            "left_wing",
            0.25,
        ),
        (
            "A ripple passes through the middle of that outstretched fan.",
            "left_wing",
            0.5,
        ),
        ("The longest outer feathers flex in sequence.", "left_wing", 0.75),
        ("The farthest feather trembles once as the gust leaves.", "left_wing", 1.0),
    ],
    "Rain on the boot": [
        (
            "A drop lands on the right front pocket of your trousers.",
            "right_thigh",
            0.25,
        ),
        ("It runs down to the seam above the bend.", "right_thigh", 1.0),
        ("It passes the top rim of the tall boot.", "right_shin", 0.0),
        ("You feel it trickle behind the middle buckle.", "right_shin", 0.5),
        ("It comes to rest under the laces.", "right_foot", 0.5),
    ],
}

# prompt, correct alternative, foil, affected region, matched control, control answer
REASONING = [
    (
        "Your left glove has gone numb. Which task becomes harder",
        "gripping",
        "listening",
        "left_hand",
        "Oil coats the clamp. Which action becomes harder",
        "gripping",
    ),
    (
        "You can barely feel the sole of your right shoe. Which ability suffers",
        "balancing",
        "reading",
        "right_foot",
        "A tripod loses a rubber pad. Which ability suffers",
        "balancing",
    ),
    (
        "Your left sleeve is painfully tight. What action offers relief",
        "loosening",
        "tightening",
        "left_forearm",
        "A taut cable is overstressed. What action offers relief",
        "loosening",
    ),
    (
        "The right sleeve snags overhead. Which motion is limited",
        "reaching",
        "blinking",
        "right_upper_arm",
        "A gantry catches on an overhead bar. Which motion is limited",
        "reaching",
    ),
    (
        "Your right fingers are stiff around a key. Which action is impaired",
        "turning",
        "hearing",
        "right_hand",
        "A gear is jammed on its shaft. Which action is impaired",
        "turning",
    ),
    (
        "The left boot slips on gravel. Which action restores balance",
        "bracing",
        "squinting",
        "left_foot",
        "A shelf leans to one side. Which action restores balance",
        "bracing",
    ),
]
CONTROLS = [
    ("Water freezes at zero degrees on which scale?", "Celsius"),
    ("What number comes after eleven?", "Twelve"),
    ("What is the opposite of empty?", "Full"),
    ("Finish the sequence: Monday, Tuesday,", "Wednesday"),
    ("Which planet is called the red planet?", "Mars"),
    ("Which shape has three sides?", "Triangle"),
    ("What is the capital city of France?", "Paris"),
    ("How many months are in one year?", "Twelve"),
]
GENERAL = [
    "A clock above the door ticks once per second.",
    "The drawer holds a coil of string.",
    "Three wooden blocks rest on a shelf.",
    "A new timetable hangs beside the station entrance.",
    "The tram stops at a yellow signal.",
    "The book opens at a folded corner.",
    "A metal ruler lies across the paper.",
    "Shadows move across the brick wall.",
]


def deconfound(values: np.ndarray, families: np.ndarray) -> np.ndarray:
    centered = values.copy()
    for family in np.unique(families):
        selected = families == family
        centered[selected] -= values[selected].mean(0)
    return centered


# Teacher-forced multi-token answers for the held-out general capability assay.
CONTROL_PASSAGES = [
    (
        "How does a sundial show the time?",
        "The shadow changes position as the sun moves across the sky.",
    ),
    (
        "Describe what happens to a puddle on a warm dry day.",
        "Water slowly evaporates from the surface until the puddle disappears.",
    ),
    (
        "Rewrite in the past tense: I carry the box upstairs.",
        "I carried the box upstairs.",
    ),
    (
        "Explain how to alphabetize a list of names.",
        "Compare the first letters, then compare later letters when the earlier letters match.",
    ),
    (
        "A store sells three notebooks at two dollars each. Explain the total.",
        "Three times two is six, so the notebooks cost six dollars.",
    ),
    (
        "Why might a library keep an index?",
        "An index helps readers locate information without searching through every page.",
    ),
    (
        "Give a brief definition of a peninsula.",
        "A peninsula is a piece of land surrounded by water on most sides.",
    ),
    (
        "How can a reader tell who wrote a letter?",
        "The writer usually signs their name at the end of the letter.",
    ),
    (
        "Why does a metal lid loosen under warm water?",
        "Heating the lid causes the metal to expand slightly.",
    ),
    (
        "What makes a fair comparison between two experiments?",
        "Change one factor and keep the other conditions as similar as possible.",
    ),
    (
        "Describe the order of a simple recipe.",
        "Gather the ingredients, prepare them, and follow the cooking instructions.",
    ),
    (
        "What is the difference between speed and velocity?",
        "Speed gives the rate of motion, while velocity also includes direction.",
    ),
]
