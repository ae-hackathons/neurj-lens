"""One arm's WorkspaceBench readouts over several families, with one model load and one atom build.

`wsbench produce` takes one family per call, so the 30 calls of the full bench would load Qwen3-8B and rebuild the
arm's atoms (11 fits, ~28 GB) 30 times. This makes the same calls `wsbench produce family=F method=nbl.wsb:ARM
dataset=none store=STORE` makes (Producer.load, then run_family), once per family on one loaded Producer. It also
points NBL_DUMP at <out>/dump/<arm>/<family> for each family (and <arm>/arm.atoms.pt for the atom key).

    python scripts/produce_arm.py --arm NeuronsFit --out out/bench/full --store out/store --limit 10 \
        --families model_multihop,multihop
"""
import argparse
import os
import time
from pathlib import Path

REVISION = "b968826d9c46dd6066d109eabc6255188de91218"  # Qwen/Qwen3-8B, the revision the bench pins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--families", required=True, help="comma list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--resume", action="store_true", help="keep existing readouts (produce skips their items)")
    ap.add_argument("--layers", default="", help="read only these plan layers (comma list): a partial look while fits "
                                                 "are missing; use its own store, the store keys items by their layers")
    a = ap.parse_args()

    from wsbench import readplan
    from wsbench.cli import _raise_fd_limit
    from wsbench.produce import Producer
    from wsbench.produce import store as st
    from wsbench.readouts import sidecar_path

    fams = [f for f in a.families.split(",") if f]
    bad = [f for f in fams if f not in readplan.families()]
    if bad:
        raise SystemExit(f"unknown families {bad}")
    # the adapted Qwen3-8B set reads layers snapped to its read_band (12 14 16 18 20 22 26 28 30 32 34), which a
    # remap of the 27B grid by depth alone (11 ... 25 27 29 ...) misses: fail here, not mid-family on a KeyError
    need = sorted({x for f in fams for s in readplan.plan(f) for x in s.layers})
    only = sorted(int(x) for x in a.layers.split(",") if x)
    if only:
        if not set(only) <= set(need):
            raise SystemExit(f"--layers {only} not all in the plan's layers {need}")
        need = only
    from nbl import wsb
    have = getattr(wsb, a.arm)(model_id=a.model).layers
    if not set(need) <= set(have):
        raise SystemExit(f"{a.arm} reads layers {have}, the plan wants {need}: missing {sorted(set(need) - set(have))}")
    print(f"{a.arm}: plan layers {need}", flush=True)
    _raise_fd_limit()
    out, dump = Path(a.out), Path(a.out) / "dump" / a.arm
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["NBL_DUMP"] = str(dump / "arm")
    t0 = time.time()
    p = Producer.load(a.model, f"nbl.wsb:{a.arm}", device="cuda", dtype="float32", revision=a.revision,
                      store=st.Store(Path(a.store), a.revision, "fp32"), pull=None)
    print(f"{a.arm}: model loaded and atoms built in {time.time() - t0:.0f}s", flush=True)
    m = p.method
    for fam in fams:
        t = time.time()
        path = out / "readouts" / a.arm / f"{fam}.jsonl"
        if not a.resume:
            path.unlink(missing_ok=True)
            sidecar_path(path).unlink(missing_ok=True)
        os.environ["NBL_DUMP"] = str(dump / fam)
        m._dump.clear()
        p.run_family(fam, path, limit=a.limit, layers=only or None)
        m._flush()
        rows = sum(1 for line in path.read_text().splitlines() if line.strip())
        print(f"{a.arm} {fam}: {rows} rows in {time.time() - t:.0f}s; {p.counts.line(fam) if p.counts else ''}",
              flush=True)
        m._dump.clear()


if __name__ == "__main__":
    main()
