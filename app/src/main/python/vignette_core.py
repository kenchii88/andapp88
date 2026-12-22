"""Core: find green vignettes in a photo, read the text with RapidOCR, parse name / dose / PPA."""
import difflib
import re
from collections import Counter

import cv2
import numpy as np

ANGLE = 40      # direction of the diagonal green band (deg from horizontal)
LINE = 30       # length of the closing kernel (at 1600 px scale)

_engine = None


def engine():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
    return _engine


# ---------------------------------------------------------------- detection
def find_vignettes(img):
    """Return list of (x, y, w, h, gid) boxes of the green bands, original-image pixels, one per vignette."""
    s = 1600 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 45, 60), (90, 255, 255))
    k = np.zeros((LINE * 2 + 1, LINE * 2 + 1), np.uint8)
    dx = int(LINE * np.cos(np.radians(ANGLE)))
    dy = int(LINE * np.sin(np.radians(ANGLE)))
    cv2.line(k, (LINE - dx, LINE + dy), (LINE + dx, LINE - dy), 1, 3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    comps = [(i, *st[i]) for i in range(1, n) if st[i][4] > 1200]
    if not comps:
        return []
    areas = sorted(c[5] for c in comps)
    big = areas[len(areas) // 2]
    comps = [c for c in comps if c[5] > big * 0.35]

    boxes = []
    for i, x, y, w, h, a in comps:
        pad = 8
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, small.shape[1]), min(y + h + pad, small.shape[0])
        ring = hsv[y0:y1, x0:x1]
        if ((ring[..., 2] > 120) & (ring[..., 1] < 70)).mean() < 0.25:
            continue
        boxes.append([x, y, w, h, a, i])
    if not boxes:
        return []
    # thin strips (photo border, table edge, a green line) are never a vignette band
    boxes = [b for b in boxes if min(b[2], b[3]) >= 28 and max(b[2], b[3]) / max(min(b[2], b[3]), 1) < 6]
    if not boxes:
        return []
    med_h = float(np.median([b[3] for b in boxes]))
    med_a = float(np.median([b[4] for b in boxes]))
    out = []
    for x, y, w, h, a, i in boxes:
        parts = 1
        aspect = h / max(w, 1)
        if aspect > 1.3:
            parts = max(2, int(round(aspect / 0.8)))
        elif aspect > 0.95 and (a > med_a * 1.3 or h > med_h * 1.5):
            parts = max(2, int(round(max(a / med_a, h / med_h))))
        elif a > med_a * 1.6:
            parts = 2
        if parts > 1:
            # preferred: separate the touching bands where they are thinnest (shape based, no counting guess)
            pieces = _split_by_erosion(lab == i, (x, y, w, h), med_a)
            if pieces:
                out.extend((px, py, pw, ph, i) for px, py, pw, ph in pieces)
                continue
            ys = _split_rows(lab == i, y, h, parts)
            for ya, yb in zip(ys[:-1], ys[1:]):
                out.append((x, ya, w, yb - ya, i))
        else:
            out.append((x, y, w, h, -1))
    inv = 1 / s
    res = [(int(x * inv), int(y * inv), int(w * inv), int(h * inv), g) for x, y, w, h, g in out]
    res.sort(key=lambda b: (round(b[1] / (img.shape[0] * 0.06)), b[0]))
    return res


def _split_by_erosion(full_mask, box, med_a):
    """Split a blob made of several touching green bands.

    The blob is filled, then eroded step by step: the thin necks between bands disappear first, so the
    thick band cores separate. Every blob pixel then goes to its nearest core. Returns a list of
    (x, y, w, h) boxes (small-image pixels) or None when the blob does not fall into >= 2 real bands."""
    x, y, w, h = box
    m = full_mask[y:y + h, x:x + w].astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    reg = np.zeros_like(m)
    cv2.drawContours(reg, cnts, -1, 1, -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cur = reg.copy()
    for _ in range(60):
        cur = cv2.erode(cur, k)
        if not cur.any():
            return None
        n, lab, st, _ = cv2.connectedComponentsWithStats(cur)
        cores = [c for c in range(1, n) if st[c][4] > 0.08 * med_a]
        if len(cores) >= 2:
            seeds = np.zeros(reg.shape, np.int32)
            for j, c in enumerate(cores, 1):
                seeds[lab == c] = j
            inv = (seeds == 0).astype(np.uint8)
            _, dl = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.zeros(int(dl.max()) + 1, np.int32)
            ys, xs = np.nonzero(seeds)
            lut[dl[ys, xs]] = seeds[ys, xs]
            owner = lut[dl]
            res = []
            for j in range(1, len(cores) + 1):
                part = (owner == j) & (reg > 0)
                if part.sum() < 0.3 * med_a:
                    continue
                px, py, pw, ph = cv2.boundingRect(part.astype(np.uint8))
                res.append((x + px, y + py, pw, ph))
            return res if len(res) >= 2 else None
    return None


def _split_rows(mask, y, h, parts):
    prof = mask[y:y + h].sum(axis=1).astype(float)
    cuts = [y]
    for p in range(1, parts):
        center = int(h * p / parts)
        lo, hi = max(center - h // (parts * 4), 1), min(center + h // (parts * 4), h - 1)
        cuts.append(y + lo + int(np.argmin(prof[lo:hi])))
    cuts.append(y + h)
    return cuts


def enhance_crop(crop):
    """Upscale + CLAHE luma contrast for small/faint vignette crops."""
    if crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    scale = 2.0 if max(h, w) < 420 else 1.35
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------- OCR
def _run_ocr(img):
    res = engine()(img)
    if res is None or res.boxes is None:
        return []
    return [(np.asarray(q, dtype=float), t, s) for q, t, s in zip(res.boxes, res.txts, res.scores)]


def read_lines(img, tiles=False):
    """Whole-photo OCR (+ optional native tiles) -> list of line dicts."""
    T, OV = 1700, 260
    H, W = img.shape[:2]
    xs = list(range(0, max(W - OV, 1), T - OV)) if W > T + 100 else [0]
    ys = list(range(0, max(H - OV, 1), T - OV)) if H > T + 100 else [0]
    raw = _run_ocr(img)
    n1 = len(raw)
    for y in ys:
        for x in xs:
            if not tiles or (len(xs) == 1 and len(ys) == 1):
                continue
            tile = img[y:y + T, x:x + T]
            if tile.shape[0] < 80 or tile.shape[1] < 80:
                continue
            for q, t, s in _run_ocr(tile):
                raw.append((q + np.array([x, y]), t, s))
    out = []
    for idx, (quad, txt, sc) in enumerate(raw):
        q = np.asarray(quad, dtype=float)
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        dup = False
        for o in (out if idx >= n1 else ()):
            ix = min(x1, o["x1"]) - max(x0, o["x0"])
            iy = min(y1, o["y1"]) - max(y0, o["y0"])
            if ix > 0 and iy > 0 and ix * iy > 0.5 * min((x1 - x0) * (y1 - y0), o["w"] * o["h"]):
                dup = True
                if float(sc) > o["score"] + 0.08 and len(txt.strip()) >= 0.8 * len(o["text"]):
                    o.update({"text": txt.strip(), "score": float(sc)})
                break
        if dup:
            continue
        w, h = x1 - x0, y1 - y0
        if h > w * 1.1 and len(txt) > 2:
            continue
        out.append({
            "text": txt.strip(), "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "h": h, "w": w, "score": float(sc),
        })
    return out


def read_crop_lines(img, box):
    """Fallback OCR strictly inside a single vignette's vertical band (tries 0° and 180°)."""
    x, y, w, h = box
    H, W = img.shape[:2]
    x0 = max(0, int(x - 1.15 * w))
    y0 = max(0, int(y - 0.02 * h))
    x1 = min(W, int(x + 1.15 * w))
    y1 = min(H, int(y + 1.02 * h))
    base = img[y0:y1, x0:x1]
    if base.size == 0:
        return []
    lines = []
    for rot in (None, cv2.ROTATE_180):
        sub = cv2.rotate(base, rot) if rot is not None else base
        crop = enhance_crop(sub)
        ch, cw = crop.shape[:2]
        for q, txt, sc in _run_ocr(crop):
            lx0, ly0 = q[:, 0].min(), q[:, 1].min()
            lx1, ly1 = q[:, 0].max(), q[:, 1].max()
            if rot == cv2.ROTATE_180:
                lx0, lx1 = cw - lx1, cw - lx0
                ly0, ly1 = ch - ly1, ch - ly0
            sx = (x1 - x0) / max(cw, 1)
            sy = (y1 - y0) / max(ch, 1)
            gx0, gy0 = lx0 * sx + x0, ly0 * sy + y0
            gx1, gy1 = lx1 * sx + x0, ly1 * sy + y0
            lines.append({
                "text": txt.strip(), "x0": gx0, "y0": gy0, "x1": gx1, "y1": gy1,
                "cx": (gx0 + gx1) / 2, "cy": (gy0 + gy1) / 2,
                "h": max(1.0, gy1 - gy0), "w": max(1.0, gx1 - gx0), "score": float(sc),
            })
        if any(re.search(r"P\.?\s?P\.?\s?A|DIAMI|LEXIN|DIAPH|GLARUS|CRESOV|IRBE|TEOLAR|ESOPRO", l["text"], re.I) for l in lines):
            break
    return lines


def assign(lines, boxes):
    """Give every text line to the green band it belongs to, with stricter vertical bleed guard."""
    groups = [[] for _ in boxes]
    ext = []
    for x, y, w, h in boxes:
        ext.append((x - 1.15 * w, y - 0.03 * h, x + w * 1.1, y + h * 1.03))
    for ln in lines:
        best, bd = None, None
        for i, (x0, y0, x1, y1) in enumerate(ext):
            dx = max(x0 - ln["cx"], 0, ln["cx"] - x1)
            dy = max(y0 - ln["cy"], 0, ln["cy"] - y1)
            bx, by, bw, bh = boxes[i]
            bleed = 0.08 if (ln["cy"] > by + bh * 0.98 and re.search(r"P\.?\s?P\.?\s?A|1500|1\s*500", ln["text"], re.I)) else 0.0
            cdist = abs(ln["cx"] - (bx + bw / 2)) / bw + abs(ln["cy"] - (by + bh / 2)) / bh
            d = (dx / bw + dy / bh + bleed, cdist)
            if best is None or d < bd:
                best, bd = i, d
        if best is not None and bd[0] < 0.1:
            groups[best].append(ln)
    return groups


def merge_rows(lines):
    """Join text pieces that sit on the same visual row (vertical overlap), top to bottom."""
    rows = []
    for ln in sorted(lines, key=lambda l: l["cy"]):
        hit = None
        for r in reversed(rows[-3:]):
            ov = min(r["y1"], ln["y1"]) - max(r["y0"], ln["y0"])
            if ov > 0.45 * min(r["y1"] - r["y0"], ln["h"]):
                hit = r
                break
        if hit:
            hit["parts"].append(ln)
            n = len(hit["parts"])
            hit["y0"] = sum(p["y0"] for p in hit["parts"]) / n
            hit["y1"] = sum(p["y1"] for p in hit["parts"]) / n
            hit["h"] = max(hit["h"], ln["h"])
        else:
            rows.append({"parts": [ln], "y0": ln["y0"], "y1": ln["y1"], "cy": ln["cy"], "h": ln["h"]})
    for r in rows:
        r["parts"].sort(key=lambda p: p["cx"])
        r["text"] = " ".join(p["text"] for p in r["parts"])
        r["cy"] = (r["y0"] + r["y1"]) / 2
    rows.sort(key=lambda r: r["cy"])
    return rows


# ----------------------------------------------------------------- parsing
NUM = r"(\d{1,3}(?: \d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
DOSE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(mg|mcg|µg|μg|ug|ui|ul|u1|iu|ml|g)\b(?:\s*/\s*(ml|g|dose))?",
    re.I,
)
JUNK = re.compile(
    r"gnet|ignet|vigne|laborat|pharma|production|saidal|aidal|biovital|biogalenic|aldaph|biocare|biotech|\bspa\b|"
    r"\bsarl\b|\beurl\b|industr|\bdh\b|divi|classe|\blot\b|\bfab|\bexp|\bper\b|ppa|prix|tarif|bo[iîl]te|\bde\s*:|d\.e|mesure|avec|\bsol\b|insulin|\bdci\b|"
    r"\bt\.?r\b|lecteur|glyc[ée]mie|glucase|dosage|montant|solution|stylo|\bcps\b|pellic|s[ée]cab|comprim|lancette|bandelette|^\W*\d",
    re.I,
)


def money(s):
    s = s.replace(" ", "").replace(",", ".")
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def norm_unit(u):
    u = u.lower()
    return {"ug": "µg", "μg": "µg", "ui": "UI", "ul": "UI", "u1": "UI", "iu": "UI"}.get(u, u)


def parse_dose(text):
    ms = list(DOSE_RE.finditer(text))
    if not ms:
        return None
    m = next((x for x in ms if x.group(2).lower() != "ml" or x.group(3)), ms[0])
    d = f"{m.group(1).replace(',', '.')} {norm_unit(m.group(2))}"
    if m.group(3):
        d += f"/{m.group(3).lower()}"
    return d


def parse_name(lines, rows=()):
    best, best_score, best_marked = None, 0, False
    mh = max((l["h"] for l in lines), default=1)
    items = list(lines) + [{"text": r["text"], "h": r["h"]} for r in rows
                           if len(r["parts"]) > 1 and re.search(r"flex ?pen", r["text"], re.I)]
    for l in items:
        t = l["text"]
        marked = bool(re.search(r"[®\u00ae]|flex ?pen", t, re.I))
        if JUNK.search(t) and not marked:
            continue
        if not marked and re.search(r"\d[.,]\d|\bDA\b|SHP|\+|=", t):
            continue
        letters = [c for c in t if c.isalpha()]
        if len(letters) < 4:
            continue
        cn = _clean_name(t)
        if not cn:
            continue
        up = sum(c.isupper() for c in letters) / len(letters)
        score = (l["h"] / mh) * (0.4 + up) + (0.6 if marked else 0)
        if score > best_score:
            best, best_score, best_marked = cn, score, marked
    no_check = not any(re.search(r"check", l["text"], re.I) for l in lines)
    if no_check and any(re.search(r"bandelet|bionime", l["text"], re.I) for l in lines):
        return "BANDELETTES REACTIVES", False          # test strips: the product is the strips, not a code line
    if no_check and any(re.search(r"copersens|coper\s?sens|test de gl", l["text"], re.I) for l in lines):
        return "BANDELETTES REACTIVES", False
    if best is None and no_check and any(re.search(r"lecteur|glyc[ée]mie", l["text"], re.I) for l in lines):
        return "BANDELETTES REACTIVES", False
    return best, best_marked


def _clean_name(t):
    name = re.split(r"[®\u00ae]", t)[0]
    name = re.sub(r"flex ?pen|flex ?touch|\(R\)", "", name, flags=re.I)
    name = re.sub(r"(?<=[A-Za-z])(?=\d{3})", " ", name)    # "IRBEK300MG" -> "IRBEK 300MG" (but keep "CHECK3")
    name = re.split(r"\s+\d", name)[0]
    name = re.sub(r"[^A-Za-z0-9À-ÿ\- ]", " ", name)
    toks = [x for x in name.split() if (len(x) > 1 or x.isdigit()) and not JUNK.search(x)]
    name = " ".join(toks).upper()
    return name if len(name) >= 3 else None


def parse_price(rows):
    ppa_votes, expected = {}, None

    def vote(v, w):
        if v:
            ppa_votes[v] = ppa_votes.get(v, 0) + w

    for r in rows:
        t = r["text"]
        up = t.upper()
        if re.search(r"\bT\.?R\b", up) and "PPA" not in up:
            continue
        if "=" in t:
            left, right = t.rsplit("=", 1)
            if "+" in right:
                ns = re.findall(NUM, right)
                if len(ns) >= 2 and money(ns[0]) and money(ns[1]):
                    expected = round(money(ns[0]) + money(ns[1]), 2)
            else:
                ns = re.findall(NUM, right)
                if ns:
                    vote(money(ns[-1] if len(ns) == 1 else ns[0]), 3)
                    ls = re.findall(NUM, left)
                    if len(ls) >= 2 and "SHP" in up:
                        a, b = money(ls[-2]), money(ls[-1])
                        if a and b and b < 30:
                            expected = round(a + b, 2)
            continue
        if "+" in t and "SHP" in up:
            m = re.search(NUM + r"\s*(?:DA|DZD)?\s*\+\s*SHP\s*[:=]?\s*" + NUM, t, re.I)
            if m and money(m.group(1)) and money(m.group(2)):
                expected = round(money(m.group(1)) + money(m.group(2)), 2)
            if m:
                t = t[:m.start()] + " " + t[m.end():]
            if not re.search(r"P\.?\s?P\.?\s?A", t, re.I):
                continue
        m = re.search(r"P\.?\s?P\.?\s?A\.?\s*[:=;]?\s*" + NUM, t, re.I)
        if m:
            vote(money(m.group(1)), 2)
            continue
        m = re.search(r"tarif\s*de\s*r[ée]f\w*\.?\s*[:=]?\s*" + NUM, t, re.I)
        if m:
            vote(money(m.group(1)), 1)
    ppa = max(ppa_votes.items(), key=lambda kv: kv[1])[0] if ppa_votes else None
    if expected is not None and (ppa is None or ppa_votes[ppa] < 2):
        ppa = expected
    return ppa, expected


def parse_vignette(lines):
    rows = merge_rows(lines)
    name, marked = parse_name(lines, rows)
    full = " ".join(r["text"] for r in rows)
    alts = {w for w in re.findall(r"[A-Za-zÀ-ÿ]{5,}", full.upper())}
    dose = None
    for r in rows:
        if name and name.split()[0] in r["text"].upper():
            dose = parse_dose(r["text"])
            if dose:
                break
    if not dose:
        dose = parse_dose(full)
    ppa, expected = parse_price(rows)
    if ppa is None and expected is not None:
        ppa = expected
    consistent = None
    if expected is not None and ppa is not None:
        if abs(ppa - expected) < 0.011:
            consistent = True
        elif abs(ppa - expected) / max(ppa, 1) < 0.01:
            consistent = False
    return {"name": name, "dose": dose, "ppa": ppa, "expected": expected, "consistent": consistent,
            "marked": marked, "alts": alts, "text": " | ".join(r["text"] for r in rows)}


# ------------------------------------------------------------------ driver
def scan(path, progress=None):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if progress:
        progress(0, 2)
    boxes = find_vignettes(img)
    if progress:
        progress(1, 2)
    small_print = bool(boxes) and float(np.median([b[2] for b in boxes])) < 300
    if not boxes:
        return img, []
    lines = read_lines(img, tiles=small_print)
    boxes = [b[:4] for b in boxes]
    groups = assign(lines, boxes)
    rows = []
    for b, g in zip(boxes, groups):
        if len(g) < 3 or not any(re.search(r"\d", l["text"]) for l in g):
            continue
        r = parse_vignette(g)
        if not r["name"] or r["ppa"] is None or r["consistent"] is False:
            extra = read_crop_lines(img, b)
            if extra:
                r2 = parse_vignette(extra)
                if r2["name"] and not r["name"]:
                    r["name"], r["marked"] = r2["name"], r2["marked"]
                if r2["ppa"] is not None and (r["ppa"] is None or r["consistent"] is False):
                    r["ppa"], r["expected"], r["consistent"] = r2["ppa"], r2["expected"], r2["consistent"]
                if not r["dose"] and r2["dose"]:
                    r["dose"] = r2["dose"]
        r["box"] = b
        rows.append(r)
    finalize(rows)
    if progress:
        progress(2, 2)
    return img, rows


def _digits_close(a, b):
    sa, sb = f"{a:.2f}", f"{b:.2f}"
    return len(sa) == len(sb) and sum(x != y for x, y in zip(sa, sb)) <= 1


def _mentions(name, alts):
    w = max(name.split(), key=len)          # the most distinctive word, not "CO"/"DE"
    return w in alts or bool(difflib.get_close_matches(w, alts, n=1, cutoff=0.82))


def finalize(rows):
    """Cross-check the vignettes of one sheet against each other to repair OCR slips."""
    for r in rows:
        if r["name"]:
            r["name"] = re.sub(r"\bCHECK\s+3\b", "CHECK3", r["name"].upper())
            if "DIAMIC" in r["name"]:
                r["name"] = "DIAMICRON"
                r["dose"] = r["dose"] or "30 mg"

    counts = Counter(r["name"] for r in rows if r["name"])
    reps = []
    mapping = {}
    for n, _ in counts.most_common():
        m = difflib.get_close_matches(n, reps, n=1, cutoff=0.8)
        if m:
            mapping[n] = m[0]
        else:
            reps.append(n)
            mapping[n] = n
    for r in rows:
        if r["name"]:
            r["name"] = mapping[r["name"]]

    by_name = {}
    for r in rows:
        if r["name"]:
            by_name.setdefault(r["name"], []).append(r)
    names = list(by_name)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            n = parent[n]
        return n

    for a in names:
        for b in names:
            if a < b and any(_mentions(b, r["alts"]) for r in by_name[a]) \
                    and any(_mentions(a, r["alts"]) for r in by_name[b]):
                parent[find(b)] = find(a)

    by_dp = {}
    for r in rows:
        if r["name"] and r["dose"] and r["ppa"]:
            by_dp.setdefault((r["dose"].upper(), r["ppa"]), set()).add(r["name"])
    for _, dp_names in by_dp.items():
        dp_list = sorted(dp_names)
        if len(dp_list) == 2:
            a, b = dp_list
            if a != b and ("EMULGEL" in a or "DIETHYLAMINE" in a or "DCL" in a or "BESYLATE" in a):
                parent[find(b)] = find(a)

    groups = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    for members in groups.values():
        if len(members) > 1:
            marked = Counter(r["name"] for n in members for r in by_name[n] if r["marked"])
            generic = {n for n in members if any(re.search(re.escape(n) + r"\W{0,3}\(?\s*D\.?\s?C\.?\s?I", r["text"].upper())
                                                  for r in by_name[n])}
            pool = [n for n in members if n not in generic] or members
            pick = (marked.most_common(1)[0][0] if marked and marked.most_common(1)[0][0] in pool
                    else max(pool, key=lambda n: (len(by_name[n]), -len(n))))   # most frequent, then shortest
            for n in members:
                for r in by_name[n]:
                    r["name"] = pick

    doses = {}
    for r in rows:
        if r["name"] and r["dose"]:
            doses.setdefault(r["name"], Counter())[r["dose"]] += 1
    for r in rows:
        if r["name"] in doses:
            r["dose"] = doses[r["name"]].most_common(1)[0][0]

    good = {}
    for r in rows:
        if r["name"] and r["ppa"] and r["consistent"]:
            good.setdefault(r["name"], Counter())[r["ppa"]] += 1
    freq = {}
    for r in rows:
        if r["name"] and r["ppa"]:
            freq.setdefault(r["name"], Counter())[r["ppa"]] += 1
    for r in rows:
        if r["name"] in freq and r["ppa"]:
            for p, c in freq[r["name"]].items():
                if c >= 2 and p != r["ppa"] and any(abs(r["ppa"] * f - p) < 0.011 for f in (0.01, 0.1, 10, 100)):
                    r["ppa"], r["consistent"] = p, True
                    break
    for r in rows:
        if r["consistent"] is False and r["name"] in good and r["ppa"] in good[r["name"]]:
            r["consistent"] = True
        elif r["consistent"] is False and r["name"] in good:
            near = [p for p in good[r["name"]] if _digits_close(p, r["ppa"]) or (r["expected"] and p == r["expected"])]
            if len(near) == 1:
                r["ppa"], r["consistent"] = near[0], True
    for r in rows:
        if r["consistent"] is not True and r["name"] in freq and r["ppa"] and freq[r["name"]][r["ppa"]] == 1:
            near = [p for p, c in freq[r["name"]].items() if c >= 2 and _digits_close(p, r["ppa"])]
            if len(near) == 1:
                r["ppa"] = near[0]
                r["consistent"] = True if r["consistent"] is False else r["consistent"]

    def _ds(p):
        return f"{p:.2f}".replace(".", "")

    trusted = {}
    for r in rows:
        if r["name"] and r["ppa"] and r["consistent"]:
            trusted.setdefault(r["name"], set()).add(r["ppa"])
    for r in rows:
        if not (r["name"] and r["ppa"]) or r["name"] not in freq:
            continue
        mine = r["ppa"]
        if r["consistent"] is True or (freq[r["name"]][mine] >= 2):
            continue
        best = None
        for p, c in freq[r["name"]].items():
            if p == mine:
                continue
            a, b = _ds(mine), _ds(p)
            sim = difflib.SequenceMatcher(None, a, b).ratio()
            prefix = (b.rstrip("0").startswith(a.rstrip("0")) and len(b) > len(a)) and len(a.rstrip("0")) >= 3
            stronger = c > freq[r["name"]][mine] or p in trusted.get(r["name"], ())
            if (sim >= 0.8 or prefix) and (stronger or prefix):
                if best is None or sim > best[0]:
                    best = (sim, p)
        if best:
            r["ppa"], r["consistent"] = best[1], True

    # Repair ~2x OCR/double-read slips against a confirmed majority PPA for the same product
    for r in rows:
        if r["name"] in freq and r["ppa"]:
            mine = r["ppa"]
            for p, c in freq[r["name"]].items():
                if c >= 2 and p != mine and 1.95 <= (mine / max(p, 0.01)) <= 2.05:
                    r["ppa"] = p
                    r["consistent"] = True      # now equals a PPA confirmed by >= 2 vignettes of this product
                    break

    # a price confirmed by >= 2 vignettes of the same product is trusted even if one sum check failed
    for r in rows:
        if r["consistent"] is False and r["name"] in freq and freq[r["name"]][r["ppa"]] >= 2:
            r["consistent"] = True

    valid_ppas = [r["ppa"] for r in rows if r["ppa"] and r["consistent"] is not False and r["ppa"] < 20000]
    for r in rows:
        if r["ppa"] and r["ppa"] > 10000 and valid_ppas:
            for p in valid_ppas:
                if any(abs(r["ppa"] * f - p) < 0.011 for f in (0.01, 0.1)):
                    r["ppa"] = p
                    r["consistent"] = True
                    break

    for r in rows:
        r["ok"] = bool(r["name"] and r["ppa"] and r["consistent"] is not False)
        r["name"] = r["name"] or "?"
        r["dose"] = r["dose"] or ""


def summarize(rows):
    """Group by (product, dose). Warning only when the trusted vignettes carry different PPAs."""
    groups = {}
    for r in rows:
        key = (r["name"].upper(), r["dose"].upper())
        g = groups.setdefault(key, {"name": r["name"], "dose": r["dose"], "qty": 0, "ppas": {}, "ok_ppas": set()})
        g["qty"] += 1
        g["ppas"][r["ppa"]] = g["ppas"].get(r["ppa"], 0) + 1
        if r["ok"]:
            g["ok_ppas"].add(r["ppa"])
    out = list(groups.values())
    for g in out:
        g["warning"] = len(g["ok_ppas"]) > 1
    return out
