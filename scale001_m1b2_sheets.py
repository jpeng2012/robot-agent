#!/usr/bin/env python3
"""SCALE001-M1-B2a annotation material from CATEGORY A frames only (evaluation-only; policy-venv python for PIL).

  <python> scale001_m1b2_sheets.py sheets <out_dir> <task_seed,...>
      per episode: <task>_<seed>_head.jpg   head camera at every prediction boundary plus the last frame (step in tile)
                   <task>_<seed>_wrists.jpg left | right wrist cameras at the same steps
  <python> scale001_m1b2_sheets.py repeat <packet_dir> <key_out.json>
      frozen repeat subset (annotation_procedure.json): seeds 3111, 3113, 3116, 3118 per task; windows (k, k+1) of
      consecutive prediction boundaries, k drawn by random.Random('scale001-m1b2a-repeat|<task>|<seed>').sample over the
      available boundary pairs (two windows, or one when only one pair exists). Each window is one image: row 1 = boundary
      k, row 2 = boundary k+1, columns head | left | right. Files are named by an opaque id, windows are shuffled across
      episodes, and no step, length, outcome or label is shown. The key (id -> task, seed, steps) is written separately."""
import glob
import json
import os
import random
import sys

from PIL import Image, ImageDraw

B2 = "/home/user/workspace/robot_policy/external/scale001/out/m1b2"
R = os.path.dirname(os.path.abspath(__file__))
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")


def ep_dir(task, seed):
    return glob.glob(f"{B2}/b2_{task}_*/record/ep*_seed{seed}")[0]


def boundaries(d):
    fs = sorted(glob.glob(f"{d}/frames_native/s*_pred_head_camera.jpg"))
    return [int(os.path.basename(f)[1:5]) for f in fs]


def frame(d, step, kind, cam):
    return Image.open(f"{d}/frames_native/s{step:04d}_{kind}_{cam}_camera.jpg").convert("RGB")


def sheets(out, pairs):
    os.makedirs(out, exist_ok=True)
    for p in pairs:
        task, seed = p.rsplit("_", 1)
        d = ep_dir(task, int(seed))
        items = [(s, "pred") for s in boundaries(d)]
        last = glob.glob(f"{d}/frames_native/s*_last_head_camera.jpg")
        if last:
            items.append((int(os.path.basename(last[0])[1:5]), "last"))
        cols = 5
        rows = (len(items) + cols - 1) // cols
        H = Image.new("RGB", (cols * 320, rows * 240), "white")
        W = Image.new("RGB", (cols * 320, rows * 120), "white")
        for i, (s, k) in enumerate(items):
            x, y = (i % cols) * 320, (i // cols)
            H.paste(frame(d, s, k, "head"), (x, y * 240))
            W.paste(frame(d, s, k, "left").resize((160, 120)), (x, y * 120))
            W.paste(frame(d, s, k, "right").resize((160, 120)), (x + 160, y * 120))
            for im, yy in ((H, y * 240), (W, y * 120)):
                dr = ImageDraw.Draw(im)
                dr.rectangle([x, yy, x + 70, yy + 14], fill="black")
                dr.text((x + 3, yy + 2), f"{'last ' if k == 'last' else 't='}{s}", fill="yellow")
        H.save(f"{out}/{task}_{seed}_head.jpg", quality=85)
        W.save(f"{out}/{task}_{seed}_wrists.jpg", quality=85)
    print("sheets", len(pairs))


def repeat(packet, key_out):
    os.makedirs(packet, exist_ok=True)
    instr = json.load(open(f"{R}/docs/scale001/m1b2a/instructions_b2.json"))["pairs"]
    wins = []
    for task in TASKS:
        for seed in (3111, 3113, 3116, 3118):
            d = ep_dir(task, seed)
            b = boundaries(d)
            ks = random.Random(f"scale001-m1b2a-repeat|{task}|{seed}").sample(range(len(b) - 1), min(2, len(b) - 1))
            for k in ks:
                wins.append({"task": task, "seed": seed, "steps": [b[k], b[k + 1]], "instruction": instr[f"{task}|{seed}"]["instruction"], "dir": d})
    order = random.Random("scale001-m1b2a-repeat|shuffle").sample(range(len(wins)), len(wins))
    key, prompts = {}, {}
    for n, i in enumerate(order):
        w = wins[i]
        wid = f"w{n:02d}"
        im = Image.new("RGB", (960, 480), "white")
        for r, s in enumerate(w["steps"]):
            for c, cam in enumerate(("head", "left", "right")):
                im.paste(frame(w["dir"], s, "pred", cam), (c * 320, r * 240))
        im.save(f"{packet}/{wid}.jpg", quality=90)
        key[wid] = {k: v for k, v in w.items() if k != "dir"}
        prompts[wid] = w["instruction"]
    json.dump(prompts, open(f"{packet}/instructions.json", "w"), indent=1)
    json.dump({"note": "repeat-pass key; never shown to the repeat annotator", "windows": key}, open(key_out, "w"), indent=1)
    print("windows", len(wins))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "sheets" and len(a) == 3:
        sheets(a[1], a[2].split(","))
    elif a and a[0] == "repeat" and len(a) == 3:
        repeat(a[1], a[2])
    else:
        sys.exit(__doc__)
