# AG001 arm B: a HAND-WRITTEN planning helper (not generated). Breadth-first search over whole-cube moves for the
# contract of robot_agent.helper_validation.CONTRACT, written in the same restricted Python a generated helper must use,
# so that it runs through the same sandbox and the same validation. Also used as the stand-in "generated" source in
# tests that mock the coding agent. A cube is moved to its goal region when that is free, or to a free staging point;
# a cube inside a closed container needs the container opened first.


def _key(loc, opened):
    return (tuple(sorted(loc.items())), tuple(sorted(opened)))


def _free_point(loc, pts, half):
    for p in pts:
        ok = True
        for c in loc:
            l = loc[c]
            if l[0] == "p" and abs(l[1] - p[0]) < 2 * half and abs(l[2] - p[1]) < 2 * half:
                ok = False
                break
        if ok:
            return p
    return None


def plan(problem):
    cubes, regions, containers = problem["cubes"], problem["regions"], problem["containers"]
    goals, cons = problem["goals"], problem["constraints"]
    half, rh, limit = cons["cube_half"], cons["region_half"], cons["max_operations"]
    goal = {}
    for g in goals:
        o, r = g.get("object_id"), g.get("region")
        if o not in cubes:
            return {"status": "invalid_input", "reason": "unknown cube " + str(o)}
        if r not in regions:
            return {"status": "invalid_input", "reason": "unknown region " + str(r)}
        if o in goal and goal[o] != r:
            return {"status": "infeasible", "reason": "two goals for " + o}
        goal[o] = r
    wanted = {}
    for o in goal:
        if goal[o] in wanted:
            return {"status": "infeasible", "reason": "region " + goal[o] + " is the goal of two cubes"}
        wanted[goal[o]] = o

    # where every cube is: ("r", region) | ("p", x, y) | ("c", container) | ("h",)
    loc = {}
    for c in cubes:
        q = cubes[c]
        if problem["holding"] == c:
            loc[c] = ("h",)
        elif q["inside"] is not None:
            loc[c] = ("c", q["inside"])
        else:
            where = ("p", q["x"], q["y"])
            for r in regions:
                if abs(q["x"] - regions[r]["x"]) < rh and abs(q["y"] - regions[r]["y"]) < rh:
                    where = ("r", r)
            loc[c] = where
    opened = [k for k in containers if containers[k]["open"]]

    def satisfied(lc):
        for o in goal:
            if lc[o] != ("r", goal[o]):
                return False
        return True

    for o in goal:
        if loc[o] != ("r", goal[o]) and not cubes[o]["visible"]:
            return {"status": "needs_observation", "reason": o + " is not visible"}

    start = (loc, opened, [])
    queue, seen = [start], {_key(loc, opened): True}
    while queue:
        lc, op_, ops = queue.pop(0)
        if satisfied(lc):
            return {"status": "ok", "plan": ops + [{"op": "finish"}]}
        occupied = {}
        for c in lc:
            if lc[c][0] == "r":
                occupied[lc[c][1]] = c
        held = [c for c in lc if lc[c][0] == "h"]
        movers = held if held else [c for c in sorted(lc) if (c in goal and lc[c] != ("r", goal[c])) or (lc[c][0] == "r" and lc[c][1] in wanted and wanted[lc[c][1]] != c)]
        for c in movers:
            if not cubes[c]["visible"]:
                continue
            pre = []
            op2 = op_
            if lc[c][0] == "c" and lc[c][1] not in op_:
                pre = [{"op": "open", "container_id": lc[c][1]}]
                op2 = op_ + [lc[c][1]]
            if lc[c][0] != "h":
                pre = pre + [{"op": "pick", "object_id": c}]
            targets = []
            if c in goal and goal[c] not in occupied:
                targets.append((("r", goal[c]), {"region": goal[c]}))
            rest = {k: lc[k] for k in lc if k != c}
            p = _free_point(rest, cons["staging_candidates"], half)
            if p is not None:
                targets.append((("p", p[0], p[1]), {"x": p[0], "y": p[1]}))
            for where, dest in targets:
                nops = ops + pre + [{"op": "place", "object_id": c, "destination": dest}]
                if len(nops) > limit:
                    continue
                nl = dict(rest)
                nl[c] = where
                k = _key(nl, op2)
                if k in seen:
                    continue
                seen[k] = True
                queue.append((nl, op2, nops))
    return {"status": "infeasible", "reason": "no sequence within max_operations"}
