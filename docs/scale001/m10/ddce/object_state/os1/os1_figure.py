# After the evaluation run: overlay figure of selected evaluation end frames (illustration only).
import sys; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
EST.load_params(S + "/params.json")
want = [(15017, "v2", None), (15001, "v3", None), (15019, "v1", None), (15015, "v1", None), (15014, "v1", None), (15019, "v1", 981), (15017, "v2", 400), (15011, "v1", 746)]
tiles = []
for seed, run, stp in want:
    R, ep, _ = [e for e in episodes([seed]) if e[0].endswith(run)][0]
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2])
    step, tag, p = [f for f in fr if (f[1] == "last" if stp is None else f[0] == stp)][0]
    door, succ = reference(R, seed); s = min(step, max(inp["state"]))
    r = EST.estimate(img0, cv2.imread(p), inp["K"], inp["E"], kin, inp["state"][0], inp["state"][s], debug=True)
    im = cv2.imread(p); rb = r["debug"]["rob"]; im[rb] = (0.6 * im[rb] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    x, y, w, h = r["evidence"]["oven_box"]; cv2.rectangle(im, (x, y), (x + w, y + h), (0, 200, 0), 1)
    a = door[min(max(step, 1), max(door))]; ans = (r["value"] or {}).get("quantity") or r["reason"]
    cv2.putText(im, f"{seed} {run} s{step} true {a:.2f}", (3, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
    cv2.putText(im, f"{ans} vis {r['evidence']['visible_share']} dark {r['evidence']['dark']}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
    tiles.append(im)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]), [cv2.IMWRITE_JPEG_QUALITY, 80])
