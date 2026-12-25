"""Closed language families, scene seeds, and label-free instruction parsing."""
from dataclasses import asdict, dataclass
from itertools import product
import re

import numpy as np

from server_data import HELD, OPS, scenes
from serial_pilot import layouts

SIDES = ("left", "right")
COLORS = ("red", "blue")
PAIRS = tuple(product(OPS[:3], OPS[3:]))
PARTITIONS = {"primary": HELD, "repeat": (("lift", "park"), ("lower", "cross"))}
SCENE_SEEDS = {"cdpr": 96101, "panda": 96201, "ur5e": 96301}
SPLITS = ("train", "val", "test")
VLM_REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"
FAMILIES = {
    "familiar": {
        "lift": ("Lift the block", "Raise the block", "Move the block up"),
        "lower": ("Lower the block", "Move the block down", "Bring the block down"),
        "shift": ("Shift the block away from you", "Move the block forward", "Slide the block forward"),
        "park": ("stop above {goal}", "hold it above {goal}", "pause over {goal}"),
        "cross": ("cross over {goal}", "carry it across {goal}", "pass over {goal}"),
        "goal": ("the {color} marker",),
        "join": ("{a}, then {b}.",),
    },
    "novel": {
        "lift": ("Hoist the cube", "Send the payload skyward", "Gain height with the cube"),
        "lower": ("Descend with the cube", "Sink the payload", "Reduce the height of the cube"),
        "shift": ("Advance the cube away from your body", "Push the payload farther from you",
                  "Increase the forward displacement of the cube"),
        "park": ("come to rest directly overhead of {goal}", "stay stationary vertically aligned with {goal}",
                 "settle in place over {goal}"),
        "cross": ("travel across from edge to edge over {goal}", "traverse above {goal}",
                  "sweep from edge to edge over {goal}"),
        "goal": ("the disk colored {color}", "the {color}-tinted disk", "the disk in {color}"),
        "join": ("Before you {b}, {a}.", "Once you {a}, {b}.", "{a}; only afterward {b}."),
    },
}
CONDITIONS = tuple(product(FAMILIES, ("seen", "held")))


def normalize(text):
    return " ".join(text.lower().strip(" .!?").split())


def skeleton(text):
    return " ".join(re.sub(r"[^\w]+", " ", re.sub(r"\b(?:red|blue)\b", "color", text.lower())).split())


def parse_pair(a, b):
    return OPS.index(a), OPS[3:].index(b)


@dataclass(frozen=True)
class Parse:
    first: str = ""
    second: str = ""
    masked: str = ""
    goal: str = ""
    error: str = ""


def parse(text):
    instruction = normalize(text)
    if instruction.startswith("before you "):
        second, sep, first = instruction[len("before you "):].partition(",")
    elif instruction.startswith("once you "):
        first, sep, second = instruction[len("once you "):].partition(",")
    else:
        parts = re.split(r"(,\s*then\s+|;\s*only afterward\s+)", instruction, maxsplit=1)
        if len(parts) != 3:
            return Parse(error="invalid_action_boundary")
        first, sep, second = parts
    first, second = first.strip(), second.strip()
    if not sep or not first or not second or re.search(r"[,;]", first + second):
        return Parse(first, second, error="invalid_action_boundary")
    # The grammar permits one determiner-led target at the end of B. No
    # operation lexicon, coordinate, true slot or color ID enters the split.
    mentions = list(re.finditer(r"\b(?:the|that|a|an)\s+", second))
    if len(mentions) != 1 or mentions[0].start() == 0:
        return Parse(first, second, error="missing_or_ambiguous_target")
    start = mentions[0].start()
    return Parse(first, second, second[:start] + "[target]", second[start:])


def color_of(text):
    colors = set(re.findall(r"\b(?:red|blue)\b", text.lower()))
    return next(iter(colors)) if len(colors) == 1 else None


def known_rule(text):
    prefix, sep, suffix = normalize(text).partition(", then ")
    if sep:
        old = FAMILIES["familiar"]
        a = next((i for i, op in enumerate(OPS[:3]) if prefix in map(str.lower, old[op])), -1)
        suffix = re.sub(r"\b(?:red|blue)\b", "{color}", suffix)
        b = next((i for i, op in enumerate(OPS[3:]) if suffix in
                  [p.format(goal=old["goal"][0]) for p in old[op]]), -1)
        return a, b
    return -1, -1


def scene_seed(robot, partition, split, smoke):
    return SCENE_SEEDS[robot] + SPLITS.index(split) + 1000 * (partition == "repeat") + 10000 * smoke


def study_scenes(robot, partition, split, smoke):
    seed = scene_seed(robot, partition, split, smoke)
    n = 2 if smoke else dict(train=1000, val=120, test=250)[split]
    result = (scenes(split, n, smoke, seed=seed) if robot == "cdpr" else list(layouts(n, seed)))
    sides = np.random.default_rng(seed + 50000).permutation(list(SIDES) * (n // 2))
    for row, side in zip(result, sides):
        row.update(robot=robot, split=split, red_side=str(side))
    return result


def render_text(language, a, b, indices, color):
    words = FAMILIES[language]
    i, j, g, k = indices
    goal = words["goal"][g].format(color=color)
    return words["join"][k].format(a=words[a][i], b=words[b][j].format(goal=goal))


def examples(layouts, partition, split, seed):
    held = PARTITIONS[partition]
    rng = np.random.default_rng(seed + 70000)
    rows = []
    for scene in layouts:
        for language, pairing in CONDITIONS if split == "test" else CONDITIONS[:1]:
            words = FAMILIES[language]
            for a, b in (held if pairing == "held" else tuple(p for p in PAIRS if p not in held)):
                indices = tuple(int(rng.integers(len(words[key]))) for key in (a, b, "goal", "join"))
                for slot, side in enumerate(SIDES):
                    color = "red" if scene["red_side"] == side else "blue"
                    text = render_text(language, a, b, indices, color)
                    rows.append(dict(scene=scene["scene"], text=text, label=[*parse_pair(a, b), slot],
                                     language=language, pairing=pairing, family=list(indices),
                                     parse=asdict(parse(text))))
    return rows


def verify_families():
    def texts(language):
        f = FAMILIES[language]
        for a, b in PAIRS:
            indices = product(*(range(len(f[key])) for key in (a, b, "goal", "join")))
            for ix in indices:
                yield skeleton(render_text(language, a, b, ix, "red"))
    if set(texts("familiar")) & set(texts("novel")):
        raise ValueError("Overlapping template families after color/punctuation normalization")
    for key in (*OPS, "goal", "join"):
        if set(map(skeleton, FAMILIES["familiar"][key])) & set(map(skeleton, FAMILIES["novel"][key])):
            raise ValueError(f"Overlapping {key} subtemplates")


def verify_split(rows, layouts, partition, split):
    held = {parse_pair(*pair) for pair in PARTITIONS[partition]}
    seen = {parse_pair(*pair) for pair in PAIRS} - held
    expected = {(scene["scene"], language, pairing, *pair, slot)
                for scene in layouts
                for language, pairing in (CONDITIONS if split == "test" else CONDITIONS[:1])
                for pair in (held if pairing == "held" else seen) for slot in (0, 1)}
    actual = set()
    for row in rows:
        a, b, slot = row["label"]
        lang, pairing = row["language"], row["pairing"]
        color = "red" if layouts[row["scene"]]["red_side"] == SIDES[slot] else "blue"
        template = render_text(lang, OPS[a], OPS[3:][b], row["family"], color)
        if skeleton(template) != skeleton(row["text"]) or template != row["text"]:
            raise ValueError("Instruction does not match its declared template and goal")
        actual.add((row["scene"], lang, pairing, a, b, slot))
    if actual != expected or len(rows) != len(actual):
        raise ValueError("Missing example, duplicate, forbidden pair or forbidden language family")
    if sum(s["red_side"] == "left" for s in layouts) * 2 != len(layouts):
        raise ValueError("Unbalanced color sides")
