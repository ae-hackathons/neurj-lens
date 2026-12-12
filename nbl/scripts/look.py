"""Read a first look's readouts (README step 3): per arm and family, how concentrated the top lines are (decision 4:
turn centring on if the same few labels top every cell), then a few cells side by side with the item's hidden
concept from the bank.

    python scripts/look.py --root out/bench/look7 --bank $WSB/adapted/qwen3-8b
"""
import argparse
import json
from collections import Counter
from pathlib import Path

CONCEPT_KEYS = ("intermediates", "bridge", "bridges", "target", "gold", "hop1")


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def terms(bank: Path, fam: str) -> dict[str, list[str]]:
    """Each item's hidden-concept strings (intermediates, bridge(s) answers, target, gold, hop1), lowercased."""
    d = json.loads((bank / f"{fam}.json").read_text())
    items = d["items"] if isinstance(d, dict) else d
    items = items.values() if isinstance(items, dict) else items
    out = {}
    for it in items:
        got = []
        for k in CONCEPT_KEYS:
            v = it.get(k)
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, dict):
                    got += [str(y) for y in x.get("answers", [])]
                elif x:
                    got.append(str(x))
        out[it.get("id") or it.get("name")] = sorted({g.lower().strip() for g in got if len(g.strip()) >= 3})
    return out


def hit(line: str, ts: list[str]) -> bool:
    """A crude string match, not the judge: a concept string inside the line, or a token line (>= 4 chars) that
    starts a concept string ("prag" for "pragmatism")."""
    l = line.lower().replace("ġ", " ").strip()
    return any(t in l or (len(l) >= 4 and t.startswith(l)) for t in ts)


def concepts(bank: Path, fam: str) -> dict[str, str]:
    d = json.loads((bank / f"{fam}.json").read_text())
    items = d["items"] if isinstance(d, dict) else d
    items = items.values() if isinstance(items, dict) else items
    out = {}
    for it in items:
        bits = [f"{k}={it[k]}" for k in CONCEPT_KEYS if it.get(k)]
        out[it.get("id") or it.get("name")] = "; ".join(bits)[:160]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--arms", default="SameFitTokens,NeuronsFit")
    ap.add_argument("--examples", type=int, default=1)
    ap.add_argument("--width", type=int, default=100)
    a = ap.parse_args()
    arms = a.arms.split(",")
    root = Path(a.root) / "readouts"
    fams = sorted(p.stem for p in (root / arms[0]).glob("*.jsonl"))
    data = {(arm, f): rows(root / arm / f"{f}.jsonl") for arm in arms for f in fams if (root / arm / f"{f}.jsonl").exists()}

    print("== concentration: cells, distinct top-1 lines, share of cells whose top-1 is one of the 5 commonest top-1s")
    for f in fams:
        for arm in arms:
            r = data.get((arm, f), [])
            if not r:
                continue
            top1 = Counter(x["tokens"][0] for x in r)
            in10 = Counter(t for x in r for t in set(x["tokens"]))
            share5 = sum(c for _, c in top1.most_common(5)) / len(r)
            print(f"{f:20s} {arm:14s} cells {len(r):5d}  distinct top-1 {len(top1):5d} ({len(top1) / len(r):.0%})  "
                  f"top-5 share {share5:.0%}")
            for t, c in in10.most_common(3):
                print(f"{'':36s}in {c / len(r):4.0%} of top-10s: {t[:a.width]}")

    print("\n== crude concept hits (string match of the bank's hidden concept in a top-10, NOT the judge):"
          " items with a hit in any cell / cells with a hit")
    for f in fams:
        ts = terms(Path(a.bank), f)
        for arm in arms:
            r = data.get((arm, f), [])
            if not r:
                continue
            cells = [any(hit(t, ts.get(x["id"], [])) for t in x["tokens"]) for x in r]
            items = {x["id"] for x, c in zip(r, cells) if c}
            n_items = len({x["id"] for x in r})
            by_layer = {}
            for x, c in zip(r, cells):
                by_layer.setdefault(x["layer"], []).append(c)
            lay = " ".join(f"L{L}:{100 * sum(v) / len(v):.0f}" for L, v in sorted(by_layer.items()))
            print(f"{f:20s} {arm:14s} items {len(items):2d}/{n_items}  cells {100 * sum(cells) / len(cells):4.1f}%  by layer % {lay}")

    print("\n== examples: last read position of the first item(s), lowest and highest read layer")
    for f in fams:
        con = concepts(Path(a.bank), f)
        base = data.get((arms[0], f), [])
        ids = list(dict.fromkeys(x["id"] for x in base))[: a.examples]
        for iid in ids:
            print(f"\n-- {f} {iid}: {con.get(iid, '?')}")
            mine = [x for x in base if x["id"] == iid]
            last = max(x["pos"] for x in mine) if all(x["pos"] >= 0 for x in mine) else min(x["pos"] for x in mine)
            layers = sorted({x["layer"] for x in mine})
            for L in (layers[0], layers[-1]):
                for arm in arms:
                    cell = next((x for x in data[(arm, f)] if x["id"] == iid and x["layer"] == L and x["pos"] == last), None)
                    if cell is None:
                        continue
                    print(f"   L{L} pos {last} {cell['token']!r} {arm}:")
                    for t, s in list(zip(cell["tokens"], cell["scores"]))[:5]:
                        print(f"      {s:9.2f}  {t[:a.width]}")


if __name__ == "__main__":
    main()
