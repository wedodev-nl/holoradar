"""Tough benchmark for worker.js: real cards with badly fitting frames, sleeves, glare, blur and poor light."""
import json, random, subprocess, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "data/cards.json").read_text()); N = int(np.fromfile(ROOT / "data/index.bin", np.uint32, 1)[0])
W, H, CW, CH = 560, 760, 380, 530
def get(i):
    u = D["cards"][i][4]
    for _ in range(3):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u if u.endswith(".png") else u + "/high.webp", headers={"User-Agent": "HoloRadar test"}), timeout=30).read()
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
            if im.shape[2] == 3: im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
            return i, cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
        except Exception: pass
    return i, None
r = random.Random(5); np.random.seed(5)
with cf.ThreadPoolExecutor(10) as ex: ims = [x for x in ex.map(get, r.sample(range(N), 130)) if x[1] is not None]
KINDS = {"good frame": (.015, 0), "frame 5% off": (.05, 0), "inner border": (.012, .045), "sleeve": (.012, -.04), "toploader": (.012, -.075), "no card": (0, 0)}
jobs, f = [], open("/tmp/bench.bin", "wb")
for i, im in ims:
    for kind, (j, inset) in KINDS.items():
        x0, y0 = (W - CW) // 2, (H - CH) // 2; bg = np.random.randint(20, 220, 3)
        fr = np.full((H, W, 3), bg, np.float32) + np.random.normal(0, 6, (H, W, 1))
        if inset < 0:
            m = int(-inset * CW); cv2.rectangle(fr, (x0 - m, y0 - m), (x0 + CW + m, y0 + CH + m), [float(v) for v in np.clip(bg * .6 + 90, 0, 255)], -1)
        a = im[..., 3:] / 255.; fr[y0:y0+CH, x0:x0+CW] = fr[y0:y0+CH, x0:x0+CW] * (1 - a) + im[..., :3] * a
        fr = 255 * (np.clip(fr, 0, 255) / 255) ** r.uniform(.6, 1.6) * r.uniform(.45, 1.25) * np.array([r.uniform(.8, 1.2) for _ in range(3)])
        yy, xx = np.mgrid[:H, :W]; cx, cy, s = r.uniform(x0, x0 + CW), r.uniform(y0, y0 + CH), r.uniform(30, 110)
        fr += (r.uniform(0, 230) * np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*s*s)))[..., None]
        if r.random() < .5:                    # strip of glare across the card
            k = r.uniform(-1, 1); d = np.abs(xx * k + yy - (y0 + CH * r.random() + k * W / 2)); fr += (r.uniform(20, 110) * np.exp(-(d / r.uniform(15, 50)) ** 2))[..., None]
        fr = cv2.GaussianBlur(np.clip(fr, 0, 255).astype(np.uint8), (0, 0), r.uniform(.5, 3.2))
        fr = np.clip(fr + np.random.normal(0, 6, fr.shape), 0, 255).astype(np.uint8)
        ix, iy = inset * CW, inset * CW
        q = [[x0+ix, y0+iy], [x0+CW-ix, y0+iy], [x0+CW-ix, y0+CH-iy], [x0+ix, y0+CH-iy]]
        if kind == "no card":               # only the illustration, half a frame or background
            sx, sy, sc = r.uniform(-.1, .5), r.uniform(-.1, .5), r.uniform(.35, .6); q = [[x0+(sx+a*sc)*CW, y0+(sy+b*sc)*CH] for a, b in ((0,0),(1,0),(1,1),(0,1))]
        q = [[x + r.uniform(-j, j) * CW, y + r.uniform(-j, j) * CW] for x, y in q]
        f.write(cv2.cvtColor(fr, cv2.COLOR_BGR2RGBA).tobytes()); jobs.append(dict(i=i, kind=kind, q=[dict(x=x, y=y) for x, y in q]))
f.close(); Path("/tmp/bench.json").write_text(json.dumps(jobs))
JS = r"""
const fs=require('fs'),vm=require('vm'),[,,root]=process.argv;
const ctx=vm.createContext({importScripts(){},cv:{Mat:1},postMessage(){},performance,console,setTimeout,Uint8ClampedArray,Uint8Array,Uint32Array,Int32Array,Int8Array,Float32Array,Math,Promise});ctx.self=ctx;
vm.runInContext(fs.readFileSync(root+'/worker.js','utf8'),ctx);
const b=fs.readFileSync(root+'/data/index.bin'),buf=b.buffer.slice(b.byteOffset,b.byteOffset+b.length),C=JSON.parse(fs.readFileSync(root+'/data/cards.json')).cards;
(async()=>{await ctx.onmessage({data:{type:'index',buffer:buf}});
const jobs=JSON.parse(fs.readFileSync('/tmp/bench.json')),all=fs.readFileSync('/tmp/bench.bin'),S=560*760*4,out={};
const key=s=>s.toLowerCase();
for(const ref of [false,true]){vm.runInContext('REFINE='+ref,ctx);const R={};
 jobs.forEach((j,n)=>{ctx.img={data:new Uint8ClampedArray(all.buffer,all.byteOffset+n*S,S),width:560,height:760};ctx.q=j.q;const t=performance.now(),m=vm.runInContext('recognise(img,q)',ctx),ms=performance.now()-t;
  const o=R[j.kind]??={n:0,exact:0,name:0,direct:0,direct_wrong:0,ms:0,scores:[],gaps:[]},top=C[m.id[0]],k=m.id.findIndex(x=>key(C[x][2])!==key(top[2])),gap=m.sc[0]-(k<0?m.sc[m.sc.length-1]:m.sc[k]),ok=key(top[2])===key(C[j.i][2]);
  o.n++;o.ms+=ms;o.exact+=m.id[0]===j.i;o.name+=ok;const acc=m.sc[0]>.58&&gap>.1||m.sc[0]>.8&&gap>.05;o.direct+=acc&&ok;o.direct_wrong+=acc&&!ok;(ok?o.scores:o.gaps).push([+m.sc[0].toFixed(2),+gap.toFixed(2)])});
 for(const o of Object.values(R)){o.ms=+(o.ms/o.n).toFixed(1);o.lowest_correct=o.scores.sort((a,b)=>a[0]-b[0]).slice(0,12);o.highest_wrong=o.gaps.sort((a,b)=>b[1]-a[1]).slice(0,8);delete o.scores;delete o.gaps}
 out[ref?'refined':'plain']=R}
console.log(JSON.stringify(out))})();
"""
Path("/tmp/bench.js").write_text(JS)
Path(sys.argv[1]).write_text(subprocess.run(["node", "/tmp/bench.js", str(ROOT)], capture_output=True, text=True, check=True).stdout)
