#!/usr/bin/env python3
"""AG010: the multi-family skill server of AG006 with candidate NEW families (ag010_envs.GenericSkillEnv). One server
process serves ONE role's seed ranges (development, selection or reserve); it refuses every other seed. Isolated
interpreter only; ag006_server.py is imported and left as it was.

  <isolated python> ag010_server.py serve <log.jsonl> <lo-hi>[,<lo-hi>...]"""
import sys

import ag006_server as S
import ag010_envs as E


class Env(E.GenericSkillEnv):
    def observe(self):
        o = super().observe()
        o["objects"]["target_block"]["on_goal"] = bool(self.done)          # the environment's own success predicate, as a per-item flag
        return o


for _fam in ("retrieval", "dynobstruction", "obstruction"):
    S.FAMILIES[_fam] = {"sizes": E.FAMILIES[_fam]["sizes"], "make": (lambda n, f=_fam: Env(f, n)), "models": E.FAMILIES[_fam]["models"]}

if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        S.serve(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
