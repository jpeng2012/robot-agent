import sys; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
cases = [(15001, "v3"), (15011, "v1"), (15011, "v2"), (15017, "v1"), (15017, "v2"), (15017, "v3"), (15019, "v1"), (15019, "v2")]
rows = []
for seed, run in cases:
    R, ep, _ = [e for e in episodes([seed]) if e[0].endswith(run)][0]
    inp = inputs(ep); door, succ = reference(R, seed); p = glob.glob(f"{ep}/frames_native/s*_last_head_camera.jpg")[0]
    ims = [cv2.imread(p.replace("head_camera", c)) for c in ("head_camera", "left_camera", "right_camera")]
    arm = "L" if "left arm" in inp["instruction"] else "R"
    cv2.putText(ims[0], f"{seed} {run} end {door[max(door)]:.2f} rad acting {arm}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 220), 1)
    cv2.putText(ims[1], "left wrist", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 220), 1); cv2.putText(ims[2], "right wrist", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 220), 1)
    rows.append(np.hstack(ims))
h = len(rows) // 2
cv2.imwrite(sys.argv[2], np.hstack([np.vstack(rows[:h]), np.vstack(rows[h:])]), [cv2.IMWRITE_JPEG_QUALITY, 80])
