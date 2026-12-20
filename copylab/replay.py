"""Score the published outputs without importing a model or ML framework."""
import argparse
from .data import ROOT, read, split
from .synthetic import diagnostic_panels

ROUTES = {"A": "base", "B": "SFT", "C": "legacy SFT", "D": "GRPO",
          "F": "legacy SFT + GRPO", "G": "legacy SFT + SFT"}


def exact(a, b):
    return a.encode("utf-8") == b.encode("utf-8")


def align(tasks, outputs):
    by_id = {row["id"]: row for row in outputs}
    ids = {r["id"] for r in tasks}
    if len(tasks) != len(ids) or len(outputs) != len(by_id) or ids != set(by_id):
        raise ValueError("duplicate, missing or unexpected IDs")
    return [(r, by_id[r["id"]]) for r in tasks]


def panel(name):
    return align(split(name), read(ROOT / "evidence" / (name + ".jsonl")))


def hits(rows, k):
    return {r["id"] for r, p in rows if exact(r["target"], p[k])}


def probe_counts():
    train = split("train")
    gold = {r["id"]: r["target"] for r in train}
    total = mixed = correct = 0
    for name, ids in diagnostic_panels(train).items():
        rows = read(ROOT / "evidence" / (name + ".jsonl"))
        if sorted(r["id"] for r in rows) != sorted(ids):
            raise ValueError(name + " probe ID mismatch")
        for r in rows:
            rewards = [int(exact(x, gold[r["id"]])) for x in r["outputs"]]
            if len(rewards) != 4 or rewards != r["rewards"]:
                raise ValueError(r["id"])
            total += 1
            correct += sum(rewards)
            mixed += int(len(set(rewards)) > 1)
    return total, mixed, correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="inspect one example, e.g. blind-0000")
    parser.add_argument("--errors", choices=ROUTES, help="list missed blind IDs")
    args = parser.parse_args()
    new, old = panel("blind"), panel("legacy_test")
    if args.case:
        for r, p in new + old:
            if args.case == r["id"]:
                print(r["prompt"])
                for k, v in [("gold", r["target"])] + [(k,p[k]) for k in ROUTES]:
                    print(f"{k:>4}", "OK" if exact(v, r["target"]) else "XX", ascii(v))
                return
        parser.error("unknown ID")
    if args.errors:
        print(*sorted({r["id"] for r,_ in new} - hits(new, args.errors)), sep="\n")
        return
    trailing = [(r,p) for r,p in new if r["profile"] == "trailing_spaces"]
    print("Run                     blind      EM     trailing    legacy")
    scores = {}
    for k, name in ROUTES.items():
        scores[k] = hits(new,k)
        n = len(scores[k])
        print(f"{k} {name:19} {n:4}/1024  {n/len(new):7.2%}   "
              f"{len(hits(trailing,k)):3}/128    {len(hits(old,k)):3}/256")
    for a,b in ["AB","AD","DB","BG"]:
        x,y = scores[a],scores[b]
        print(f"{a} -> {b}: {len(y-x)} fixed, {len(x-y)} regressed, "
              f"{100*(len(y)-len(x))/len(new):+.2f} pp")
    total,mixed,correct = probe_counts()
    print(f"SFT probes: {correct}/{4*total} correct, {mixed}/{total} mixed groups")


if __name__ == "__main__":
    main()
