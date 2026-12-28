"""Tests the app in Chromium with a simulated camera, real card images and real prices."""
import json, math, random, subprocess, sys, threading, time, urllib.request, functools, http.server
from pathlib import Path
import cv2, numpy as np
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "data/cards.json").read_text()); C = {c[0]: c for c in D["cards"]}
OPURL = {}
def url(id):
    if id[:3] == "yg:": return f"https://images.ygoprodeck.com/images/cards/{id[3:]}.jpg"
    if id[:3] == "op:":
        if not OPURL: OPURL.update({c[0]: c[4] for c in json.loads(urllib.request.urlopen("https://raw.githubusercontent.com/wedodev-nl/holoradar/prices/op.json").read())["cards"]})
        return OPURL[id].replace("_200w", "_in_1000x1000")
    return C[id][4] if C[id][4].endswith(".png") else C[id][4] + "/high.webp"
def load(id):
    for t in range(3):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url(id), headers={"User-Agent": "HoloRadar test"}), timeout=30).read(); break
        except Exception as e: err = e; time.sleep(2)
    else: raise err
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 3: im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    return cv2.resize(im, (600, 825), interpolation=cv2.INTER_AREA)
def film(cards, path, bg, hand=False, stack=False, box=False):
    W, H = 1080, 1920; r = np.random.RandomState(3); base = np.full((H, W, 3), bg, np.float32) + r.randint(-7, 7, (H, W, 1))
    if hand:                               # busy background and fingers over the edge
        for _ in range(60): cv2.rectangle(base, (int(r.randint(W)), int(r.randint(H))), (int(r.randint(W)), int(r.randint(H))), [int(v) for v in r.randint(40, 220, 3)], int(r.randint(2, 30)))
    if box:
        for _ in range(5000): cv2.circle(base, (int(r.randint(W)), int(r.randint(H))), int(r.randint(1, 3)), [float(r.randint(60, 230))] * 3, -1)
    pos = [(540, 960, 1.16, 2)] if len(cards) == 1 or stack else [(280, 520, .74, -5), (800, 500, .74, 4), (280, 1330, .74, 3), (800, 1340, .74, 176)]
    v = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "15", "-i", "-", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for t in range(32):
        im = base.copy(); p = t / 30 * 2 * math.pi
        for c, (x, y, s, a) in zip([cards[t // 8 % len(cards)]] if stack else cards, pos):
            M = cv2.getRotationMatrix2D((300, 412), a + math.sin(p), s); M[0, 2] += x - 300 + 5 * math.sin(p); M[1, 2] += y - 412 + 4 * math.cos(p)
            w = cv2.warpAffine(c, M, (W, H), flags=cv2.INTER_AREA).astype(np.float32); al = w[..., 3:] / 255
            if box:                             # toploader: larger clear plastic with a light rim on a speckled surface
                cv2.rectangle(im, (int(x - 415), int(y - 590)), (int(x + 415), int(y + 545)), (95, 92, 90), -1); cv2.rectangle(im, (int(x - 415), int(y - 590)), (int(x + 415), int(y + 545)), (170, 165, 165), 6)
            im = im * (1 - al) + w[..., :3] * al
            if hand:
                for fx in (-1, 1): cv2.ellipse(im, (int(x + fx * 320), int(y + 120)), (110, 48), 8 * fx, 0, 360, (120, 150, 205), -1)
        im = im * np.array([.85, .97, 1.05]) * .9
        yy, xx = np.mgrid[:H, :W]; im += 70 * np.exp(-((xx - 700) ** 2 + (yy - 800) ** 2) / (2 * 160 ** 2))[..., None]
        v.stdin.write(cv2.GaussianBlur(np.clip(im, 0, 255).astype(np.uint8), (0, 0), 1.1).tobytes())
    v.stdin.close(); v.wait()
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(s, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8123), functools.partial(Q, directory=ROOT)); threading.Thread(target=srv.serve_forever, daemon=True).start()
JS = """()=>({dim:document.querySelector('video').videoWidth+'x'+document.querySelector('video').videoHeight,st:document.querySelector('#status').textContent,sum:document.querySelector('#sum').textContent,n:holo.stats.n,ms:holo.stats.ms/holo.stats.n,
 t:holo.tracks.map(t=>({id:t.id||null,ms:Math.round(t.found||-1),sure:!!t.sure,voted:!!t.voted,near:(t.near||[]).length,code:t.code,gap:t.cmpGap,best:t.best,guide:!!t.guide,y:t.q[0].y,frames:t.frames}))})"""
r = random.Random(11); pool = [i for i, c in C.items() if c[4] and not c[2].endswith("Energy")]
sets = [["base1-4", "swsh3-136", "base1-58", "sv03.5-006"]] + [r.sample(pool, 4) for _ in range(4)]
scenes = [(s, (52, 48, 45), False) for s in sets[:2]] + [(sets[2], (52, 48, 45), "stack")] + [(sets[1], (205, 210, 215), False)] + [([x], (90, 110, 130), True) for x in ("base1-4", *r.sample(pool, 3))]
scenes += [([x], (60, 60, 70), "box") for x in ("swsh12.5-149", "swsh12.5-131")] + [(["xy5-4", "g1-8", "sv08.5-007", "sv05-014"], (52, 48, 45), False), (["swsh9-027", "swsh12.5-022", "xy1-32", "g1-20"], (52, 48, 45), False)] + [([x], (52, 48, 45), False) for x in ("sv04.5-014", "sv01-040", "me02.5-045", "sv06.5-014", "bw7-131", "bw1-97")]
yg, op = [i for i in C if i[:3] == "yg:"], [i for i in C if i[:3] == "op:"]
mix = [[r.choice(pool), r.choice(yg), r.choice(op), r.choice(yg)] for _ in range(5)]
scenes = [(m, (52, 48, 45), False) for m in [["me02-125", "yg:5405694", "op:587963", "yg:46986414"]] + mix] + [([x], (60, 60, 70), "box") for x in ("yg:5405694", "op:587963")] + scenes[:3] + scenes[4:6] + scenes[8:11]
out = []
with sync_playwright() as p:
    for ids, bg, hand in scenes:
        ids = [i for i in ids if i in C]; res = dict(cards=[f"{i} {C[i][2]}" for i in ids], background="stack, 0.5 s per card" if hand == "stack" else "toploader" if hand == "box" else "busy+hand" if hand else str(bg))
        try:
            film([load(i) for i in ids], "/tmp/cam.y4m", bg, hand is True, hand == "stack", hand == "box")
            b = p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--use-file-for-fake-video-capture=/tmp/cam.y4m"])
            g = b.new_context(viewport=dict(width=390, height=693), permissions=["camera"]).new_page(); log = []
            g.add_init_script("const o=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);navigator.mediaDevices.getUserMedia=()=>o({video:{width:1080,height:1920}})")
            g.on("pageerror", lambda e: log.append("ERR " + str(e)[:200])); g.on("console", lambda m: m.type == "error" and "resolution" not in m.text and log.append(m.text[:200]))
            t0 = time.time(); g.goto("http://localhost:8123/index.html"); g.evaluate("navigator.serviceWorker.ready.then(()=>new Promise(r=>setTimeout(r,2500)))"); g.reload(); res["app"] = g.evaluate("!!navigator.serviceWorker.controller"); t0 = time.time(); g.click("#go")
            g.wait_for_function("window.holo&&holo.stats.n>0", timeout=60000); res["load_s"] = round(time.time() - t0, 1)
            g.wait_for_timeout(1500); a = g.evaluate(JS); g.evaluate("()=>{window.seen=new Set();setInterval(()=>holo.tracks.forEach(t=>t.id&&seen.add(t.id)),30)}"); g.wait_for_timeout(9000); z = g.evaluate(JS)
            got = g.evaluate("[...seen]"); nm = lambda i: C[i][2] if i in C else None
            res.update(video=z["dim"],after_1_5s=[t["id"] for t in a["t"]], after_10s=got, exact=sum(i in got for i in ids), name=sum(nm(i) in [nm(x) for x in got] for i in ids), of=len(ids), tracks=z["t"], price=z["sum"], status=z["st"], frames=z["n"], ms=round(z["ms"]), log=log[:5])
            b.close()
        except Exception as e: res["error"] = str(e)[:400]
        out.append(res)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, ensure_ascii=False))
