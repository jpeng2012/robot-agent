#!/usr/bin/env python3
"""SCALE001-M3-P1: instruction manifest from the log of scale001_m1a_instructions.py.

  python3 scale001_p1_manifest.py <generator.log> <out.json>

The generator could not write its JSON (the container user has no write permission on out/p1); it prints, per pair,
'<task> <seed> <expert class> | <instruction>' with the complete instruction, which is the only field the server reads
(scale001_serve_m3.py: MANIFEST[...]["instruction"]). Pairs without an instruction ('| None') are left out, as the
generator does. Episode parameters and candidate counts are not reconstructed."""
import json
import re
import sys

LINE = re.compile(r"^(\w+) (\d+) (eligible|rejected: [^|]+?) \| (.*)$")


def main(log, out):
    pairs = {}
    for l in open(log):
        m = LINE.match(l.rstrip("\n"))
        if m and m.group(4) != "None":
            pairs[f"{m.group(1)}|{m.group(2)}"] = {"task": m.group(1), "seed": int(m.group(2)), "expert_class": m.group(3), "instruction": m.group(4)}
    json.dump({"generator": "description/utils/generate_episode_instructions.generate_episode_descriptions, 'seen'", "rng": "random.seed('scale001|<task>|<seed>'); first description",
               "source": f"reconstructed from the generator log ({log.rsplit('/', 1)[-1]}); instruction field only", "pairs": pairs}, open(out, "w"), indent=1)
    print(len(pairs), sorted(pairs))


if __name__ == "__main__":
    main(*sys.argv[1:3])
