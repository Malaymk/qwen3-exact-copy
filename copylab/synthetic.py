"""Generate or audit the synthetic copy benchmark. Uses only the Python standard library."""
import hashlib
import itertools
import json
import random
import string
import unicodedata
from collections import defaultdict

SEEDS = {"train": 64117, "validation": 64217, "test": 64317}
PANEL_SEED = 64417
SYSTEM = "你是工具调用中的精确复制器。只输出要求的字符串或 JSON，不要解释。"
HEADER = (
    "下面有三个候选块。请逐字复制唯一标为 TARGET 的值，回答只包含该值。"
    "每个值从标签后的第一个等号之后开始，到独立结束标记 <<<END>>> 前的分隔换行为止。"
    "值内原有的换行、缩进、反斜杠和末尾空白都要保留。\n\n"
)
END = "\n<<<END>>>"
POSITIONS = ("first", "middle", "last")
GROUPS = ("last", "nonlast")
DECOYS = ("ordinary", "near")
LAYOUTS = ("single", "multi")
ALPHABET = string.ascii_letters + string.digits + "_-"
BANDS = ((6, 8), (9, 12), (13, 17), (18, 23))
PREFIXES = ("ref", "key", "fragment", "record")
MARKS = (("I", "l", "1"), ("O", "0", "o"), ("a", "A", "4"),
         ("-", "_", "."), (":", ";", ","), (" ", "\t", "\u00a0"))
# A row uses the same template and payload lengths for all three values.
FORMS = (
    ("plain", "{p}={a}{x}{b}/{c}{y}{d}", "{p}={a}{x}{b}\n  {c}{y}{d}"),
    ("indent", "  {a}{x}{b}   {c}{y}{d}", "    {a}{x}{b}\n\t{c}{y}{d}"),
    ("trailing_spaces", "{p} {a}{x}{b}/{c}{y}{d}  ", "{a}{x}{b}  \n  {c}{y}{d}  "),
    ("literal_escape", r"{a}{x}{b}\n{c}{y}{d}\tEND", "{a}{x}{b}\\n{c}\n\t{y}{d}\\tEND"),
    ("accent_composed", "dir/{a}{x}{b}/caf\u00e9/{c}{y}{d}", "{p}={a}{x}{b}/caf\u00e9\n\n    {c}{y}{d}"),
    ("accent_decomposed", "dir/{a}{x}{b}/cafe\u0301/{c}{y}{d}", "{p}={a}{x}{b}/cafe\u0301\n\n    {c}{y}{d}"),
    ("zero_width", "{a}{x}{b}\u200b{c}{y}{d}", "{p}={a}{x}{b}\n  {c}\u200b{y}{d}\n"),
    ("tab", "{a}{x}{b}\t{c}{y}{d}", "{a}{x}{b}\n\n\t{c}{y}{d}"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def within_edits(a, b, limit):
    """Thresholded Levenshtein distance on Unicode code points (insertion, deletion, substitution)."""
    if abs(len(a) - len(b)) > limit:
        return False
    cap = limit + 1
    prev = {j: j for j in range(min(len(b), limit) + 1)}
    for i, left in enumerate(a, 1):
        curr = {0: i} if i <= limit else {}
        for j in range(max(1, i - limit), min(len(b), i + limit) + 1):
            curr[j] = min(prev.get(j, cap) + 1,
                          curr.get(j - 1, cap) + 1,
                          prev.get(j - 1, cap) + (left != b[j - 1]))
        if not curr or min(curr.values()) > limit:
            return False
        prev = curr
    return prev.get(len(b), cap) <= limit


def payload(rng, widths):
    return {k: "".join(rng.choice(ALPHABET) for _ in range(n))
            for k, n in zip("abcd", widths)}


def three_values(rng, fmt, band, kind, n_edits):
    widths = [rng.randint(*BANDS[band]) for _ in "abcd"]
    prefix = rng.choice(PREFIXES)
    x = rng.sample(rng.choice(MARKS), 3)
    y = rng.sample(rng.choice(MARKS), 3)
    if kind == "near":
        shared = payload(rng, widths)
        vals = [fmt.format(p=prefix, **shared, x=x[i], y=y[i] if n_edits == 2 else y[0])
                for i in range(3)]
    else:
        while True:
            vals = [fmt.format(p=prefix, **payload(rng, widths), x=x[i], y=y[i]) for i in range(3)]
            if not any(within_edits(a, b, 7) for a, b in itertools.combinations(vals, 2)):
                break
    rng.shuffle(vals)  # Assign the target role after all three values have been generated.
    return vals


def parse_prompt(prompt):
    require(prompt.startswith(HEADER) and prompt.endswith(END), "Invalid prompt framing")
    parts = prompt[len(HEADER):-len(END)].split(END + "\n")
    blocks = []
    for part in parts:
        label, separator, body = part.partition("=")
        require(separator == "=" and label in {"TARGET", "DECOY"}, "Invalid candidate label")
        require(bool(body) and "<<<END>>>" not in body, "Invalid candidate body")
        blocks.append((label, body))
    require(len(blocks) == 3 and sum(t == "TARGET" for t, _ in blocks) == 1, "Expected one target in three blocks")
    return blocks


def generate_split(split, seed):
    order = random.Random(seed)
    rows = []
    for group, kind, layout in itertools.product(GROUPS, DECOYS, LAYOUTS):
        for k in range(128):
            # Every source family belongs to a single split before any distractor is derived.
            key = order.getrandbits(128)
            family = hashlib.sha256(key.to_bytes(16, "big")).hexdigest()[:24]
            rng = random.Random(key)
            profile, single, multi = FORMS[k % len(FORMS)]
            pos = 2 if group == "last" else (k // 8) % 2
            n_edits = 1 + (k // 16) % 2
            band = (k // 32) % 4
            values = three_values(rng, single if layout == "single" else multi, band, kind, n_edits)
            blocks = [("TARGET=" if i == pos else "DECOY=") + v + END for i, v in enumerate(values)]
            rows.append({
                "family_id": family, "cell": group + "_" + kind, "position_group": group,
                "target_position": POSITIONS[pos], "decoy_type": kind, "layout": layout,
                "profile": profile, "length_band": band + 1,
                "near_edits": n_edits if kind == "near" else None,
                "kind": "decoy_copy", "language": "纯文本", "source": values[pos],
                "prompt": HEADER + "\n".join(blocks), "target": values[pos],
            })
    order.shuffle(rows)
    return [{"id": f"{split}-{i:04d}", **row} for i, row in enumerate(rows)]


def diagnostic_panels(train):
    rng = random.Random(PANEL_SEED)
    buckets = defaultdict(list)
    for row in train:
        key = (row["cell"], row["layout"], row["target_position"], row["profile"])
        buckets[key].append(row["id"])
    panels = {"primary": [], "confirm": []}
    for key, ids in sorted(buckets.items()):
        rng.shuffle(ids)
        n = 2 if key[2] == "last" else 1
        panels["primary"].extend(ids[:n])
        panels["confirm"].extend(ids[n:2*n])
    for ids in panels.values():
        rng.shuffle(ids)
    return panels
