"""OS1 door-state estimator (trusted side, offline). Classical OpenCV only; no learned model.
Inputs: initial and query frame of the fixed head camera, its K and E, robot model, base pose, robot state at
step 0 and at the query step. Output: the compose-style result (value, reliability, evidence, reason)."""
import json, numpy as np, cv2

def arm_points(kin, side, q6):
    """World positions of the joint origins of one arm, the end link and the tool point (existing kinematics data)."""
    q = dict(zip(kin.arm[side], np.asarray(q6, float))); T = kin.base.copy(); pts = [T[:3, 3].copy()]
    for jn in kin.chain[side]:
        j = kin.joints[jn]; T = T @ j["T"]
        if j["type"] in ("revolute", "continuous") and jn in q:
            ax = np.asarray(j["axis"], float); a = q[jn]; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            M = np.eye(4); M[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K; T = T @ M
        pts.append(T[:3, 3].copy())
    tcp = kin.fk(side, q6)["tcp"]; pts.append(tcp[:3, 3] + tcp[:3, :3] @ np.array([P["finger_m"], 0, 0]))
    return pts

def robot_mask(kin, K, E, state, shape):
    """Projected capsules around both arms."""
    m = np.zeros(shape, np.uint8)
    for side, o in (("left", 0), ("right", 7)):
        pts = arm_points(kin, side, state[o:o + 6])
        cam = [(E[:, :3] @ p + E[:, 3]) for p in pts]
        for a, b in zip(cam[:-1], cam[1:]):
            for t in np.linspace(0, 1, 12):
                c = a + t * (b - a)
                if c[2] < 0.05: continue
                u = K @ c; r = int(round(K[0, 0] * P["radius_m"] / c[2]))
                cv2.circle(m, (int(round(u[0] / u[2])), int(round(u[1] / u[2]))), max(r, 2), 255, -1)
    return m > 0

def oven_region(img0, rob0):
    """The oven in the initial frame: the largest region darker than the table in the upper part, robot excluded."""
    g = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    m = ((g < P["oven_grey_max"]) & ~rob0).astype(np.uint8); m[int(P["oven_rows_max"] * g.shape[0]):] = 0
    m[m.mean(1) > P["band_fill_max"]] = 0                                      # a band across the whole image (the wall strip) is not the oven
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < P["oven_area_min"]: return None
    x, y, w, h = st[i, :4]
    return dict(mask=lab == i, box=(int(x), int(y), int(w), int(h)))

def edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

def estimate(img0, img, K, E, kin, state0, state, debug=False):
    shape = img.shape[:2]
    rob0 = robot_mask(kin, K, E, state0, shape); rob = robot_mask(kin, K, E, state, shape)
    ov = oven_region(img0, rob0)
    if ov is None:
        return dict(value=None, reliability="no_answer", reason="not_found", evidence={})
    x, y, w, h = ov["box"]
    visible = float((ov["mask"] & ~rob).sum() / max(1, ov["mask"].sum()))
    # zone in front of the oven (below it in the image), where an opened door appears
    zone = np.zeros(shape, bool); y0 = y + h; y1 = min(shape[0], int(y0 + P["zone_depth"] * h)); x0 = max(0, int(x - P["zone_side"] * w)); x1 = min(shape[1], int(x + w + P["zone_side"] * w))
    zone[y0:y1, x0:x1] = True
    free = zone & ~rob & ~cv2.dilate(rob0.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    e0 = cv2.dilate(edges(img0), np.ones((5, 5), np.uint8)); e1 = edges(img)
    new = (e1 > P["edge_min"]) & (e0 < P["edge_min"]) & free
    n, lab, st, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8), 8)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= P["blob_min"]]); new = new & keep
    rows = np.where(new.sum(1) >= P["row_pixels_min"])[0]
    reach = float((rows.max() - y0 + 1) / h) if len(rows) else 0.0             # how far new structure reaches in front of the oven, in oven heights
    zone_visible = float(free.sum() / max(1, zone.sum()))
    g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY).astype(np.int16); g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    vis = ov["mask"] & ~rob
    dark = float(((g0 - g1 > P["dark_drop"]) & vis).sum() / max(1, vis.sum()))   # share of the visible oven that became much darker (the cavity)
    ev = dict(visible_share=round(visible, 3), zone_visible_share=round(zone_visible, 3), reach=round(reach, 3), dark=round(dark, 3), new_edge_pixels=int(new.sum()), oven_box=[x, y, w, h])
    out = dict(evidence=ev)
    if debug: out["debug"] = dict(rob=rob, new=new, zone=zone)
    if visible < P["visible_min"]:
        return dict(out, value=None, reliability="no_answer", reason="occluded")
    for b in (P["dark_closed_max"], P["dark_open_min"]):
        if abs(dark - b) < P["margin"]:
            return dict(out, value=None, reliability="no_answer", reason="uncertain")
    q = "closed" if dark < P["dark_closed_max"] else ("partially_open" if dark < P["dark_open_min"] else "open_enough")
    return dict(out, value={"state": "microwave_door", "quantity": q, "relative_to": "episode start"}, reliability="use" if visible >= P["doubt_below"] else "doubtful", reason="")

P = {}
def load_params(path):
    P.clear(); P.update(json.load(open(path)))
