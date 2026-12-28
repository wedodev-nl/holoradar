"""Daily prices for Yu-Gi-Oh! and One Piece from TCGCSV (a mirror of TCGplayer, thanks to tcgcsv.com).
Follows their rules: at most once a day, a calm pace and a recognisable name. Writes prices.json and op.json."""
import datetime, json, re, sys, time, unicodedata, urllib.request
from pathlib import Path
ROOT = "https://tcgcsv.com/"; UA = {"User-Agent": "HoloRadar/1.0 (github.com/wedodev-nl/holoradar)"}
OUT = Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
def get(u, js=True, tries=4):
    for t in range(tries):
        try:
            time.sleep(.12)
            b = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
            return json.loads(b) if js else b.decode()
        except Exception as e:
            err = e; time.sleep(3 * (t + 1))
    print("failed", u, err); return None
key = lambda s: re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode().lower())
base = lambda s: re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", s).strip()
stamp = get(ROOT + "last-updated.txt", False)
old = OUT / "prices.json"
if stamp and old.exists() and json.loads(old.read_text()).get("source") == stamp.strip(): sys.exit(print("already up to date") or 0)
cats = {c["name"].lower(): c["categoryId"] for c in get(ROOT + "tcgplayer/categories")["results"]}
YG = cats.get("yugioh", 2); OP = next(v for k, v in cats.items() if k.startswith("one piece"))
print("categories", YG, OP)
def walk(cat):
    for g in get(f"{ROOT}tcgplayer/{cat}/groups")["results"]:
        u = f"{ROOT}tcgplayer/{cat}/{g['groupId']}/"; P, R = get(u + "products"), get(u + "prices")
        if not P or not R: continue
        price = {}
        for r in R["results"]:
            m = r.get("marketPrice") or r.get("midPrice") or r.get("lowPrice")
            if m and (r["productId"] not in price or m < price[r["productId"]][0]): price[r["productId"]] = (round(m, 2), round(r.get("lowPrice") or m, 2))
        for p in P["results"]:
            yield g, p, {x["name"]: x["value"] for x in p.get("extendedData", [])}, price.get(p["productId"])
op, rows, groups = {}, [], {}
for g, p, x, m in walk(OP):
    if not x.get("Number"): continue
    var = " ".join(v for v in re.findall(r"\(([^\)]*)\)", p["name"]) if not re.fullmatch(r"\d+", v))
    name = re.sub(r"\s*-\s*[A-Z0-9]+-\d+.*$", "", base(p["name"])); groups[str(g["groupId"])] = g["name"]
    rows.append([f"op:{p['productId']}", x["Number"], name, str(g["groupId"]), p.get("imageUrl", ""), var])
    if m: op[p["productId"]] = m
yg = {}
for g, p, x, m in walk(YG):
    if not m or not x.get("Number"): continue
    yg.setdefault(key(base(p["name"])), []).append([x["Number"], x.get("Rarity", ""), m[0], m[1]])
for v in yg.values(): v.sort(key=lambda r: r[2])
eur = float(re.search(r"currency='USD' rate='([\d.]+)'", get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml", False)).group(1))
print(len(rows), "One Piece cards,", len(op), "with a price;", len(yg), "Yu-Gi-Oh! names,", sum(map(len, yg.values())), "printings; 1 EUR =", eur, "USD")
if len(op) < 2000 or len(yg) < 5000: sys.exit("Too few prices, nothing replaced")
D = lambda f, o: (OUT / f).write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")))
D("prices.json", dict(source=(stamp or "").strip(), date=datetime.date.today().isoformat(), eur=round(1 / eur, 5), op=op, yg=yg))
D("op.json", dict(sets=groups, cards=rows))
