#!/usr/bin/env python3
"""AG008: the multi-family skill server of AG006 with a third family, `hook` (DynPushPullHook2D with 0, 1 or 5
obstructions; ag008_envs.HookSkillEnv). ag006_server.py is imported and left as it was. Isolated interpreter only.

  <isolated python> ag008_server.py serve <log.jsonl> <lo-hi>[,<lo-hi>...]
  <isolated python> ag008_server.py planner hook <size> <lo> <hi> <out.json>"""
import sys

import ag006_server as S
import ag008_envs as H

S.FAMILIES["hook"] = {"sizes": (0, 1, 5), "make": lambda n: H.HookSkillEnv(n), "models": ("dynpushpullhook2d", "num_obstructions")}
_generic, HOOK_PLANNER = S.run_planner, {**S.PLANNER, "samples_per_step": 20, "max_abstract_plans": 5}        # the baseline's own settings for this environment


def run_planner(cur, family, size, seed):
    if family != "hook":
        return _generic(cur, family, size, seed)
    keep = dict(S.PLANNER)
    S.PLANNER.update(HOOK_PLANNER)
    try:
        return _generic(cur, family, size, seed)
    finally:
        S.PLANNER.clear()
        S.PLANNER.update(keep)


S.run_planner = run_planner

if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        S.serve(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 6 and sys.argv[1] == "planner":
        S.planner_batch(*sys.argv[2:7], **dict(x.split("=", 1) for x in sys.argv[7:] if "=" in x))
        if sys.argv[2] == "hook":                                                                             # the batch records the generic settings; write the ones that ran
            import json
            rec = json.load(open(sys.argv[6]))
            rec["planner"] = HOOK_PLANNER
            open(sys.argv[6], "w").write(json.dumps(rec, indent=1) + "\n")
    else:
        sys.exit(__doc__)
