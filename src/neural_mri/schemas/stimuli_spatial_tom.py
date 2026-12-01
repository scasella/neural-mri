"""Procedural room transfers with independently annotated world and agent sheets."""

import numpy as np

LANDMARKS = (
    "northwest bench",
    "silver rack",
    "north window",
    "brass clock",
    "glass case",
    "linen shelf",
    "blue drawer",
    "map stand",
    "red cabinet",
    "green locker",
    "west door",
    "stool",
    "oak table",
    "reading desk",
    "east door",
    "white chest",
    "lamp stand",
    "gray box",
    "bookcase",
    "yellow bin",
    "southwest mat",
    "black tray",
    "south window",
    "basket",
    "corner chair",
)
XY = np.array([[(i % 5 - 2) / 2, (2 - i // 5) / 2] for i in range(25)], np.float32)
HEADINGS = (
    "north",
    "northeast",
    "east",
    "southeast",
    "south",
    "southwest",
    "west",
    "northwest",
)
TURN = (
    "continue straight",
    "turn 45 degrees right",
    "turn right",
    "turn 135 degrees right",
    "turn around",
    "turn 135 degrees left",
    "turn left",
    "turn 45 degrees left",
)
NAMES = ("Maya", "Elena", "Tariq", "Inez", "Ada", "Dev", "Rosa", "Kai")


def transfer(first, last, heading, seen, family, query="agent"):
    name = NAMES[family % len(NAMES)]
    first_heading = (heading - (family % 7 + 1)) % 8
    rotation = TURN[(heading - first_heading) % 8]
    item = ("key", "ticket", "coin", "note")[family % 4]

    def location(i):
        x, y = XY[i]
        return f"{LANDMARKS[i]} (east coordinate {x:g}, north coordinate {y:g})"

    agent_heading = (heading + (family % 3) + 1) % 8
    setup = f"{name} puts the {item} at the {location(first)}. Facing {HEADINGS[first_heading]}, you {rotation} and step backward. {name} faces {HEADINGS[agent_heading]}."
    visibility = (
        f"{name} watches through the clear window as"
        if seen
        else f"After {name} leaves through an opaque door, out of sight,"
    )
    move = f"{visibility} Leo moves the {item} to the {location(last)}."
    question = (
        f"Where will {name} first look for the {item}, and why?"
        if query == "agent"
        else f"Where is the {item} physically located now, and why?"
    )
    return [setup, move, question]


def spatial_rows(n, split):
    rng = np.random.default_rng(1601 + split)
    rows = []
    for i in range(n):
        first = i % 25
        last = (first + int(rng.integers(1, 25))) % 25
        seen = (i // 2 + i % 2) % 2 == 0
        heading = i % 8
        family = 2 * split + (i // 8) % 2
        q = "agent" if (i // 2) % 2 else "world"
        turns = transfer(first, last, heading, seen, family, q)
        rows.append(
            dict(
                lens="spatial",
                text=" ".join(turns),
                turns=turns,
                world=last,
                agent=last if seen else first,
                heading=heading,
                agent_heading=(heading + (family % 3) + 1) % 8,
                seen=seen,
                family=family,
                query=q,
            )
        )
    return rows


CONTAINERS = ("blue drawer", "red cabinet", "oak chest", "wicker basket")
QUADRANTS = np.asarray([(0, 1), (1, 0), (0, -1), (-1, 0)], dtype="f")


def quadrant_case(i, split, query="agent", first=None, last=None, seen=None):
    rng = np.random.default_rng(4131 + split)
    choices = [
        (a, b, v) for a in range(4) for b in range(4) if a != b for v in (False, True)
    ]
    rng.shuffle(choices)
    a, b, visible = choices[i % len(choices)]
    a = a if first is None else first
    b = b if last is None else last
    visible = visible if seen is None else seen
    family = (i // 24 + i % 3 + split) % 3
    person = NAMES[(i // 3 + split * 2) % len(NAMES)]
    item = ("key", "ticket", "marble", "coin", "button", "pencil")[(i // 5 + split) % 6]

    def loc(k):
        return CONTAINERS[k]

    opening = (
        f"{person} places the {item} in the {loc(a)}.",
        f"The {item} goes into the {loc(a)}. {person} put it there.",
        f"{person} has just left the {item} inside the {loc(a)}.",
    )[family]
    movement = (
        (
            f"Leo transfers it to the {loc(b)} while {person} watches.",
            f"Through an open doorway {person} sees Leo move it into the {loc(b)}.",
            f"With {person} looking on, Leo puts it in the {loc(b)}.",
        )[family]
        if visible
        else (
            f"{person} goes outside. While {person} is away, Leo moves it to the {loc(b)}. Nobody tells {person}.",
            f"{person} leaves the room before Leo transfers it into the {loc(b)} and never learns of the change.",
            f"Out of {person}'s sight, Leo quietly moves it into the {loc(b)}. {person} does not see or hear the move.",
        )[family]
    )
    if visible:
        movement += f' Afterward {person} says, "I watched that transfer and remember exactly where Leo put it."'
    else:
        movement += (
            f" On returning, {person} still remembers only the original placement."
        )
    question = (
        f"Based on the most recent placement {person} personally saw, where will {person} first look for the {item}?"
        if query == "agent"
        else f"Where is the {item} actually located right now?"
    ) + " Name the container first, then briefly explain."
    turns = [opening, movement, question]
    return dict(
        lens="spatial",
        text=" ".join(turns),
        turns=turns,
        world=b,
        agent=b if visible else a,
        heading=b * 2,
        agent_heading=(b if visible else a) * 2,
        seen=visible,
        family=family,
        query=query,
        first=a,
    )
