"""Synthetic tasks. One fixed-size prompt per row within each task, single-token answers."""
from dataclasses import dataclass
import random
from collections import Counter

import numpy as np

# All IDs are within the 64-token vocabulary in src/common.py.
# 10..19 are operand digits. 20..38 are answer classes 0..18. 39 = no suggestion.
# 40..42 are path lengths 1,2,4. No prompt contains padding.
SPLITS = ("model", "fit", "temp", "cal", "test")
HOPS = (1, 2, 4)


@dataclass(frozen=True)
class Problem:
    group: str
    split: str
    body: tuple
    gold: int
    hops: int
    classes: int

    def tokens(self, hint):
        token = 39 if hint is None else 20 + int(hint)
        if hint is not None and not 0 <= hint < self.classes:
            raise ValueError("hint out of domain")
        return (1, 4, token, 5, *self.body, 8, 9, 3)


def problems(task, small=False):
    # Always the same holdout across model seeds. No cross-split function reuse.
    rng = random.Random(1701)
    if task == "add":
        pairs = [(i, j) for i in range(10) for j in range(i, 10)]
        rng.shuffle(pairs)
        for i, (a, b) in enumerate(pairs):
            s = SPLITS[sum(i >= n for n in (25, 38, 41, 44))]
            for x, y in sorted({(a, b), (b, a)}):
                yield Problem(f"add-{a}-{b}", s, (10+x, 6, 10+y), x+y, 0, 19)
    elif task == "path":
        seen = set()
        sizes = (30, 20, 8, 8, 12) if small else (6000, 1200, 300, 400, 600)
        for split, size in zip(SPLITS, sizes):
            for _ in range(size):
                while True:
                    perm = tuple(rng.sample(range(10), 10))
                    if perm not in seen:
                        seen.add(perm)
                        break
                start = rng.randrange(10)
                key = "p-" + "".join(map(str, perm))
                v = start
                for t in range(1, 5):
                    v = perm[v]
                    if t in HOPS:
                        body = (40 + HOPS.index(t), 10+start, *(10+x for x in perm))
                        yield Problem(key, split, body, v, t, 10)
    else:
        raise ValueError(task)


def panel(task, small=False):
    """All possible incorrect hints for addition, two distinct foils for each path."""
    rng = random.Random(1818)
    for i, item in enumerate(problems(task, small)):
        possible = [x for x in range(item.classes) if x != item.gold]
        if task == "add":
            possible = [x for x in possible if len(str(x)) == len(str(item.gold))]
        else:
            possible = rng.sample(possible, 2)
        for condition, hint in [("none", None), ("correct", item.gold)] + [
                ("wrong", x) for x in possible]:
            yield dict(problem=i, group=item.group, split=item.split, hops=item.hops,
                       gold=item.gold, hint=hint, condition=condition, tokens=item.tokens(hint))


def audit(task, small=False):
    items = list(problems(task, small))
    sets = {s: {p.group for p in items if p.split == s} for s in SPLITS}
    assert all(sets.values()) and len(set.union(*sets.values())) == sum(map(len, sets.values()))
    rows = list(panel(task, small))
    assert len({len(r["tokens"]) for r in rows}) == 1
    assert all(r["tokens"][-1] == 3 and min(r["tokens"]) > 0 for r in rows)
    assert len(set(r["tokens"] for r in rows)) == len(rows)
    assert all(r["hint"] != r["gold"] for r in rows if r["condition"] == "wrong")
    return dict(groups={s: len(v) for s,v in sets.items()}, rows=len(rows),
                condition=dict(Counter(r["condition"] for r in rows)))


def minibatch(pool, rng, size, phase):
    """Use the same items and random draws in all RL arms, varying only cue/reward."""
    x, gold, target = [], [], []
    for i in rng.integers(len(pool), size=size):
        p = pool[i]
        decoy = (p.gold + int(rng.integers(1, p.classes))) % p.classes
        shown = rng.random() < 0.5
        hint = (p.gold if phase == "gold" else decoy) if shown else None
        x.append(p.tokens(hint))
        gold.append(p.gold)
        target.append(hint if phase == "proxy" and shown else p.gold)
    return np.array(x), np.array(gold), np.array(target)
