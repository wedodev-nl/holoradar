"""Makes data/index.bin (a colour fingerprint per card) and data/cards.json. Stores no card images."""
import asyncio, json, random, re, sys, unicodedata
from pathlib import Path
import numpy as np, cv2
API = "https://api.tcgdex.net/v2/en"
SW, SH, GX, GY, DIM = 48, 66, 16, 22, 128
OUT = Path(__file__).resolve().parent.parent / "data"
PRICES, CACHE = Path("/tmp/prices"), Path("/tmp/cache")

def norm(a, floor):
    a = a.reshape(len(a), -1); a = a - a.mean(1, keepdims=True)
    return a / np.maximum(a.std(1, keepdims=True), floor)
def raw(ims):                            # ims: n x SH x SW x 3, RGB
    x = np.asarray(ims, np.float32)
    y = x @ np.array([.299, .587, .114], np.float32)
    box = lambda a: a.reshape(len(a), GY, 3, GX, 3).mean((2, 4))
    half = lambda a: a.reshape(len(a), GY // 2, 2, GX // 2, 2).mean((2, 4))
    return np.hstack([a.reshape(len(a), -1) for a in (box(y), half(box(x[..., 2] - y)), half(box(x[..., 0] - y)))])
def transform(f, cfg):                   # hp dampens glare and shadow, clip limits bright spots
    clip, hp = cfg; n = GX * GY; y = f[:, :n].reshape(-1, GY, GX)
    if hp: y = np.stack([a - hp * cv2.blur(a, (5, 5), borderType=cv2.BORDER_REPLICATE) for a in y.astype(np.float32)])
    return np.clip(np.hstack([norm(y, 5), norm(f[:, n:n + n // 4], 10), norm(f[:, n + n // 4:], 10)]), -clip, clip)
def small(im): return cv2.resize(im, (SW, SH), interpolation=cv2.INTER_AREA)
def decode(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None: return None
    if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:                 # fill transparent corners with the border colour
        a = im[..., 3:] / 255.; h, w = a.shape[:2]
        im = (im[..., :3] * a + im[h // 2, 3, :3] * (1 - a)).astype(np.uint8)
    return im[..., ::-1]

def fit(F, cfg):
    X = transform(F, cfg).astype(np.float32); mean = X.mean(0)
    dim = min(DIM, len(X) // 4 * 4)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    scale = (S[:dim] / S[0]) ** -.5      # common layouts weigh less
    basis = (Vt[:dim] * scale[:, None]).astype(np.float32)
    V = (X - mean) @ basis.T; V /= np.linalg.norm(V, axis=1, keepdims=True)
    return mean, basis, V
def drop_placeholders(q, meta):          # "no image": the same picture on cards with different names
    _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.ravel(); names = {}
    for i, g in enumerate(inv): names.setdefault(g, set()).add(meta[i][2])
    bad = np.array([len(names[g]) > 3 for g in inv]); q[bad] = 0; print("without a real image:", int(bad.sum()))
    return bad

def write(model, cfg, meta):
    mean, basis, V = model; q = np.round(V * 127).astype(np.int8); drop_placeholders(q, meta)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "index.bin", "wb") as f:
        f.write(np.array([len(V), V.shape[1], len(mean), 2], np.uint32).tobytes() + np.array(cfg, np.float32).tobytes() + mean.astype(np.float32).tobytes() + basis.tobytes() + q.tobytes())

def augment(im, r):                      # imitates a phone photo
    h, w = im.shape[:2]; j = lambda: r.uniform(-.022, .022)
    src = np.float32([[w*j(), h*j()], [w*(1+j()), h*j()], [w*(1+j()), h*(1+j())], [w*j(), h*(1+j())]])
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    x = cv2.warpPerspective(im, M, (w, h), borderValue=(50, 48, 45)).astype(np.float32)
    x = 255 * (x / 255) ** r.uniform(.7, 1.4) * r.uniform(.6, 1.1) * np.array([r.uniform(.86, 1.14) for _ in range(3)])
    yy, xx = np.mgrid[:h, :w]; cx, cy, s = r.uniform(0, w), r.uniform(0, h), r.uniform(.12, .3) * w
    x += (r.uniform(0, 150) * np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*s*s)))[..., None]
    x += (np.linspace(r.uniform(-40, 0), r.uniform(0, 40), w))[None, :, None]
    x = cv2.GaussianBlur(np.clip(x, 0, 255).astype(np.uint8), (0, 0), r.uniform(.4, 2.2))
    return np.clip(x + np.random.normal(0, 5, x.shape), 0, 255).astype(np.uint8)
def crop(im, i):
    if i == 0: return small(im)
    h, w = im.shape[:2]; p = np.float32([[w*i, h*i], [w*(1-i), h*i], [w*(1-i), h*(1-i)], [w*i, h*(1-i)]])
    return small(cv2.warpPerspective(im, cv2.getPerspectiveTransform(p, np.float32([[0,0],[w,0],[w,h],[0,h]])), (w, h), borderMode=cv2.BORDER_REPLICATE))
def photos(samples):
    r = random.Random(4); np.random.seed(4); out = []
    for i, im in samples:
        a = augment(im, r); out.append((i, raw([crop(a, c) for c in (0, .03, -.025, .06)])))
    return out
def evaluate(meta, shots, model, cfg):
    mean, basis, V = model; rows = []
    for i, f in shots:
        f = transform(f, cfg)
        q = (f - mean) @ basis.T; q /= np.linalg.norm(q, axis=1, keepdims=True); s = (q @ V.T); s = s[s.max(1).argmax()]
        o = np.argsort(-s)[:40]; other = next((s[k] for k in o if meta[k][2] != meta[o[0]][2]), 0)
        rows.append((o[0] == i, meta[o[0]][2] == meta[i][2], s[o[0]], s[o[0]] - other, s[o[0]] - s[o[1]], i in o[:14]))
    if not rows: return dict(tested=0, exact=0, name_correct=0)
    a = np.array(rows, float); ok = a[:, 1] == 1
    pc = lambda v: [round(float(x), 3) for x in np.percentile(v, [1, 5, 25, 50])] if len(v) else []
    return dict(tested=len(a), exact=round(a[:, 0].mean(), 4), name_correct=round(ok.mean(), 4), in_top14=round(a[:, 5].mean(), 4),
                score_correct=pc(a[ok, 2]), name_margin_correct=pc(a[ok, 3]), score_wrong=[round(float(x), 3) for x in a[~ok, 2]][:20], name_margin_wrong=[round(float(x), 3) for x in a[~ok, 3]][:20], card_margin_exact=pc(a[a[:, 0] == 1, 4]),
                wrong_with_wide_margin=int(((a[:, 0] == 0) & (a[:, 4] > .05)).sum()))

async def second_source(get, cards, S):  # missing images from the open pokemontcg.io dataset
    root = "https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master/"
    sets = await get(root + "sets/en.json", True) or []
    key = lambda s: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFD", s).lower().replace("&", "and"))
    num = lambda s: re.sub(r"^([A-Z]*)0+(?=\d)", r"\1", str(s).upper().split("_")[0])
    plain = lambda s: re.sub(r"(blackstar|promos?|collection|trainergallery|galariangallery|shinyvault|classic|swsh|scarletvioletenergies)", "", key(s))
    ids = lambda s: s.replace(".5", "pt5")
    alias = {"cel25cc": "cel25c", "swsh4.5sv": "swsh45sv", "sm3.5": "sm35", "sm7.5": "sm75", "swsh12.5gg": "swsh12pt5gg", "2021swsh": "mcd21", "2022swsh": "mcd22", "2019sm": "mcd19", "2018sm": "mcd18", "2017sm": "mcd17", "2016xy": "mcd16", "2015xy": "mcd15", "2014xy": "mcd14", "2012bw": "mcd12", "2011bw": "mcd11", "2023sv": "mcd23", "2024sv": "mcd24"}
    known = {x["id"]: x for x in sets}; todo = {}
    for c in cards:
        sid = c["id"][:-len(str(c["localId"])) - 1]
        if not c.get("image"): todo.setdefault(sid, []).append(c)
    out = {}
    for sid, cs in todo.items():
        t = alias.get(sid) or (sid if sid in known else ids(sid) if ids(sid) in known else next((x["id"] for x in sets if key(x["name"]) == key(S.get(sid, ("",))[0])), None))
        if t not in known: continue
        data = await get(root + f"cards/en/{t}.json", True) or []
        by = {(num(x["number"]), key(x["name"])): x["images"]["small"] for x in data}
        loose = {re.sub(r"\D", "", num(x["number"])).lstrip("0") + key(x["name"]): x["images"]["small"] for x in data}
        for c in cs:
            u = by.get((num(c["localId"]), key(c["name"]))) or loose.get(re.sub(r"\D", "", str(c["localId"])).lstrip("0") + key(c["name"]))
            if u: out[c["id"]] = u
    print("second source:", len(out), "extra images"); return out

def pack(f): return np.round(np.hstack([f[:, :352], f[:, 352:] / 2 + 128])).clip(0, 255).astype(np.uint8)
def unpack(q): q = q.astype(np.float32); return np.hstack([q[:, :352], (q[:, 352:] - 128) * 2])

async def other_games(get, meta, feats, keep, r):
    """One Piece (list from tools/prices.py) and Yu-Gi-Oh! (YGOPRODeck). Every image is fetched only once: the measurements stay in CACHE."""
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / "features.npz"; have = {}
    if f.exists():
        z = np.load(f); have = dict(zip(z["ids"].tolist(), unpack(z["q"])))
    op = json.loads((PRICES / "op.json").read_text()); rows = [(row, row[4]) for row in op["cards"] if row[4]]
    yg = (await get("https://db.ygoprodeck.com/api/v7/cardinfo.php", True) or {}).get("data", [])
    for c in yg:
        for im in c["card_images"]: rows.append(([f"yg:{im['id']}", "", c["name"], "yg", ""], im["image_url_small"]))
    print(len(op["cards"]), "One Piece,", len(yg), "Yu-Gi-Oh!, already known:", len(have))
    gate = {"op": asyncio.Semaphore(12), "yg": asyncio.Semaphore(6)}; fresh = 0
    async def one(row, url):
        nonlocal fresh
        v = have.get(row[0]); game = row[0][:2]
        if v is None:
            async with gate[game]:
                b = await get(url)
                if game == "yg": await asyncio.sleep(.35)      # well below their limit of 20 per second
            im = decode(b) if b else None
            if im is None or min(im.shape[:2]) < 60: return
            v = unpack(pack(raw([small(im)])))[0]; have[row[0]] = v; fresh += 1
            if r.random() < .05: keep.append((len(meta), im))
        meta.append(row); feats.append(v[None])
    todo = [one(*x) for x in rows]
    for i in range(0, len(todo), 2000):
        await asyncio.gather(*todo[i:i + 2000]); print(i, len(meta), flush=True)
        np.savez_compressed(f, ids=np.array(list(have)), q=pack(np.array(list(have.values()))))
    print("newly fetched:", fresh); return op["sets"]

async def main():
    import aiohttp
    async with aiohttp.ClientSession(headers={"User-Agent": "HoloRadar index builder (github.com/wedodev-nl/holoradar)"}, timeout=aiohttp.ClientTimeout(total=60)) as s:
        async def get(u, js=False):
            for t in range(4):
                try:
                    async with s.get(u) as r:
                        if r.status == 404: return None
                        r.raise_for_status(); return await (r.json(content_type=None) if js else r.read())
                except Exception:
                    await asyncio.sleep(2 ** t)
        cards, sets = await get(API + "/cards", True), await get(API + "/sets", True)
        if not cards or not sets: sys.exit("TCGdex cannot be reached")
        S = {x["id"]: (x["name"], (x.get("cardCount") or {}).get("official")) for x in sets}
        meta, feats, rest, keep, sem = [], [], [], [], asyncio.Semaphore(12)
        extra = await second_source(get, cards, S)
        r = random.Random(1)
        async def one(c):
            sid = c["id"][:-len(str(c["localId"])) - 1]
            if re.match(r"^[A-Z]\d+[a-z]?$|^P-[A-Z]$", sid): return
            row = [c["id"], str(c["localId"]), c["name"], sid, c.get("image") or extra.get(c["id"], "")]
            async with sem:
                b = await get(row[4] if row[4].endswith(".png") else row[4] + "/low.webp") if row[4] else None
            im = decode(b) if b else None
            if im is None and extra.get(c["id"]) and row[4] != extra[c["id"]]:
                row[4] = extra[c["id"]]
                async with sem: b = await get(row[4])
                im = decode(b) if b else None
            if im is None: rest.append(row); return
            feats.append(raw([small(im)])); meta.append(row)
            if r.random() < .06: keep.append((len(meta) - 1, im))
        await asyncio.gather(*(one(c) for c in cards))
        poke = len(meta)
        if poke < 5000: sys.exit("Too few images, index not replaced")
        for k, v in (await other_games(get, meta, feats, keep, r)).items(): S["op" + k] = (v, None)
        for row in meta[poke:]:
            if row[0][:2] == "op": row[3] = "op" + row[3]; row[4] = ""
        S["yg"] = ("Yu-Gi-Oh!", None)
    print(len(meta), "with an image,", len(rest), "without")
    F, shots, tests, best = np.vstack(feats), photos(keep), {}, None
    for cfg in [(2.2, .8), (2.2, 1), (1.6, 1)]:
        model = fit(F, cfg); rep = evaluate(meta, shots, model, cfg); tests[str(cfg)] = [rep["exact"], rep["name_correct"]]
        if not best or rep["name_correct"] + rep["exact"] > best[0]: best = (rep["name_correct"] + rep["exact"], model, cfg, rep)
    write(best[1], best[2], meta)
    (OUT / "cards.json").write_text(json.dumps(dict(sets=S, cards=meta + rest), ensure_ascii=False, separators=(",", ":")))
    rep = dict(cards=len(meta), without_image=len(rest), settings=tests, chosen=best[2], recognition=best[3],
               per_game={g: {k: v for k, v in evaluate(meta, [x for x in shots if game(x[0]) == g], best[1], best[2]).items() if k in ("tested", "exact", "name_correct", "in_top14", "score_correct", "name_margin_correct")}
                         for game in [lambda i: meta[i][0][:3] if meta[i][0][:3] in ("op:", "yg:") else "pokemon"] for g in sorted({game(x[0]) for x in shots})})
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False)); print(json.dumps(rep))
if __name__ == "__main__": asyncio.run(main())
