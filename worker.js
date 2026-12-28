'use strict';
/* Runs off the main thread: finds cards in the image and compares them with the index in data/. */
importScripts('https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js');
const GX=16,GY=22;                   // same sizes as tools/build_index.py
let cv,N=0,D=0,F=0,mean,basis,vecs;

const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const area=q=>Math.abs(q.reduce((s,p,i)=>{const n=q[(i+1)%4];return s+p.x*n.y-n.x*p.y},0))/2;
const mid=q=>({x:(q[0].x+q[1].x+q[2].x+q[3].x)/4,y:(q[0].y+q[1].y+q[2].y+q[3].y)/4});
const inside=(p,q)=>{let sg=0;for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],c=(b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);if(c&&sg&&Math.sign(c)!==sg)return false;if(c)sg=Math.sign(c)}return true};
const upright=(a,b)=>{const g=q=>Math.atan2(q[3].y-q[0].y,q[3].x-q[0].x);return Math.abs(Math.sin(g(a)-g(b)))<.35};
function order(q){                               // top left, top right, bottom right, bottom left
  const m=mid(q);
  q=[...q].sort((a,b)=>Math.atan2(a.y-m.y,a.x-m.x)-Math.atan2(b.y-m.y,b.x-m.x));
  const e=i=>dist(q[i],q[(i+1)%4]),s=e(0)+e(2)<e(1)+e(3)?0:1,y=i=>q[i].y+q[(i+1)%4].y;
  const t=y(s)<=y((s+2)%4)?s:(s+2)%4;
  return [0,1,2,3].map(i=>q[(t+i)%4]);
}
function detect(img){
  const full=new cv.Mat(img.height,img.width,cv.CV_8UC4);full.data.set(img.data);
  const k=Math.min(1,512/Math.max(img.width,img.height)),src=new cv.Mat(),raw=new cv.Mat(),gray=new cv.Mat(),med=new cv.Mat(),bin=new cv.Mat(),edge=new cv.Mat(),kernel=cv.Mat.ones(3,3,cv.CV_8U);
  cv.resize(full,src,new cv.Size(Math.round(img.width*k),Math.round(img.height*k)),0,0,cv.INTER_AREA);
  cv.cvtColor(src,raw,cv.COLOR_RGBA2GRAY);cv.GaussianBlur(raw,gray,new cv.Size(5,5),0);
  cv.medianBlur(raw,med,7);cv.GaussianBlur(med,med,new cv.Size(5,5),0);   // removes speckles and texture in the surface
  const frame=src.rows*src.cols,found=[],blocks=[];
  const passes=[[gray,50,0],[gray,50,1],[gray,18,1],[med,18,0],[med,50,0],[med,50,1],[med,80,1],[gray,0,0]];
  for(const [from,low,thick] of passes){
    if(low){cv.Canny(from,edge,low,low*3);if(thick)cv.dilate(edge,bin,kernel);else edge.copyTo(bin)}
    else cv.threshold(from,bin,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU);
    const cs=new cv.MatVector(),hi=new cv.Mat();
    cv.findContours(bin,cs,hi,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE);
    for(let i=0,n=cs.size();i<n;i++){
      const c=cs.get(i),r=cv.boundingRect(c),ra=r.width*r.height;
      if(ra>frame*.015&&ra<frame*.97){
        const hull=new cv.Mat(),ap=new cv.Mat();
        cv.convexHull(c,hull);const ha=cv.contourArea(hull);
        cv.approxPolyDP(hull,ap,.03*cv.arcLength(hull,true),true);
        let q=null;
        if(ap.rows===4){q=[];for(let j=0;j<4;j++)q.push({x:ap.data32S[j*2],y:ap.data32S[j*2+1]})}
        else{const rr=cv.minAreaRect(hull);if(ha/(rr.size.width*rr.size.height)>.9)q=cv.RotatedRect.points(rr).map(p=>({x:p.x,y:p.y}))}
        if(ha>frame*.05){        // several touching cards form one block
          const rr=cv.minAreaRect(hull);
          if(ha/(rr.size.width*rr.size.height)>.72)blocks.push(cv.RotatedRect.points(rr).map(p=>({x:p.x/k,y:p.y/k})));
          if(ap.rows===4){const b=[];for(let j=0;j<4;j++)b.push({x:ap.data32S[j*2]/k,y:ap.data32S[j*2+1]/k});blocks.push(b)}
        }
        if(q&&ha>frame*.012){
          q=order(q);
          const [a,b,c2,d]=[0,1,2,3].map(j=>dist(q[j],q[(j+1)%4])),ratio=(b+d)/(a+c2),skew=Math.max(a/c2,c2/a,b/d,d/b);
          if(ratio>1.15&&ratio<1.75&&skew<1.4)found.push(q.map(p=>({x:(p.x+.5)/k,y:(p.y+.5)/k})));
        }
        hull.delete();ap.delete();
      }
      c.delete();
    }
    cs.delete();hi.delete();
  }
  for(const m of [full,src,raw,gray,med,bin,edge,kernel])m.delete();
  found.sort((a,b)=>area(b)-area(a));
  const uniq=[];
  for(const q of found)if(!uniq.some(u=>Math.max(...q.map((p,i)=>dist(p,u[i])))<dist(q[0],q[1])*.05))uniq.push(q);
  const group=q=>{const kids=uniq.filter(o=>area(o)<area(q)*.6&&area(o)>area(q)*.08&&inside(mid(o),q)&&upright(o,q));
    return kids.some((a,i)=>kids.some((b,j)=>j>i&&dist(mid(a),mid(b))>dist(a[0],a[1])*.9))};
  const res=uniq.map(q=>({q,group:group(q)})),cells=[];
  const wide=b=>{const o=order(b),r=(dist(o[1],o[2])+dist(o[3],o[0]))/(dist(o[0],o[1])+dist(o[2],o[3]));return r>1.28&&r<1.52?1:0};   // card shaped: probably a single card
  const uniqBlocks=[];
  for(const b of blocks.map(q=>({q,w:wide(q),a:area(q)})).sort((x,y)=>x.w-y.w||y.a-x.a))if(!uniqBlocks.some(u=>dist(mid(u.q),mid(b.q))<20&&Math.abs(u.a/b.a-1)<.12))uniqBlocks.push(b);
  for(const {q:b} of uniqBlocks.slice(0,8)){
    const m=mid(b),a=[...b].sort((p,q)=>Math.atan2(p.y-m.y,p.x-m.x)-Math.atan2(q.y-m.y,q.x-m.x));
    let t=0;for(let i=1;i<4;i++)if(a[i].x+a[i].y<a[t].x+a[t].y)t=i;
    const q=[0,1,2,3].map(i=>a[(t+i)%4]),H=homography(q),w=dist(q[0],q[1])+dist(q[2],q[3]),h=dist(q[1],q[2])+dist(q[3],q[0]);
    const at=(u,v)=>{const z=H[6]*u+H[7]*v+1;return {x:(H[0]*u+H[1]*v+H[2])/z,y:(H[3]*u+H[4]*v+H[5])/z}};
    for(const [c,r] of [[2,1],[3,1],[1,2],[2,2],[3,2],[2,3],[3,3],[4,1],[4,2],[4,3]]){
      const f=(h/r)/(w/c);if(f<1.2||f>1.6)continue;
      for(let y=0;y<r;y++)for(let x=0;x<c;x++){
        const n=[at((x+.015)/c,(y+.015)/r),at((x+.985)/c,(y+.015)/r),at((x+.985)/c,(y+.985)/r),at((x+.015)/c,(y+.985)/r)];
        if(![...uniq,...cells].some(u=>dist(mid(u),mid(n))<dist(n[0],n[1])*.1&&Math.abs(area(u)/area(n)-1)<.2))cells.push(n);
      }
    }
  }
  for(const q of cells.slice(0,24))res.push({q,group:false,cell:true});
  return res;
}
/* Projection of the unit square onto a quadrilateral */
function homography(q){
  const [a,b,c,d]=q,dx1=b.x-c.x,dx2=d.x-c.x,dy1=b.y-c.y,dy2=d.y-c.y,sx=a.x-b.x+c.x-d.x,sy=a.y-b.y+c.y-d.y,det=dx1*dy2-dx2*dy1||1e-9;
  const g=(sx*dy2-dx2*sy)/det,h=(dx1*sy-sx*dy1)/det;
  return [b.x-a.x+g*b.x,d.x-a.x+h*d.x,a.x,b.y-a.y+g*b.y,d.y-a.y+h*d.y,a.y,g,h];
}
const fy=new Float32Array(GX*GY),fc=new Float32Array(GX*GY),fr=new Float32Array(GX*GY),flat=new Float32Array(GX*GY),tmp=new Float32Array(GX*GY);
let CLIP=9,HP=0,REFINE=true;
let feat,proj,center;
function features(img,H,inset,k=3){             // k x k samples per cell; tracking uses 2 x 2
  const a=fy,b=fc,c=fr,data=img.data,w=img.width,mx=w-1,my=img.height-1,span=1-2*inset,f=1/(k*k),nx=GX*k,ny=GY*k;
  const [h0,h1,h2,h3,h4,h5,h6,h7]=H,du=span/nx,ax=h0*du,ay=h3*du,az=h6*du,u0=inset+du/2;
  for(let cy=0;cy<GY;cy++)for(let cx=0,n=cy*GX;cx<GX;cx++,n++)a[n]=b[n]=c[n]=0;
  for(let j=0;j<ny;j++){
    const v=inset+span*(j+.5)/ny,row=(j/k|0)*GX;
    let X=h0*u0+h1*v+h2,Y=h3*u0+h4*v+h5,Z=h6*u0+h7*v+1;
    for(let cx=0;cx<GX;cx++){
      let r=0,g=0,l=0;
      for(let i=0;i<k;i++){
        let x=X/Z|0,y=Y/Z|0;X+=ax;Y+=ay;Z+=az;
        x=x<0?0:x>mx?mx:x;y=y<0?0:y>my?my:y;
        const p=(y*w+x)*4;r+=data[p];g+=data[p+1];l+=data[p+2];
      }
      const e=.299*r+.587*g+.114*l,n=row+cx;a[n]+=e*f;b[n]+=(l-e)*f;c[n]+=(r-e)*f;
    }
  }
  if(HP){                                         // subtract the local average: dampens glare and shadow
    const g=fy,t=flat,u=tmp,cl=(v,m)=>v<0?0:v>m?m:v;
    for(let y=0;y<GY;y++)for(let x=0,o=y*GX;x<GX;x++)u[o+x]=g[o+cl(x-2,15)]+g[o+cl(x-1,15)]+g[o+x]+g[o+cl(x+1,15)]+g[o+cl(x+2,15)];
    for(let y=0;y<GY;y++){const a=cl(y-2,21)*GX,b=cl(y-1,21)*GX,c=y*GX,d=cl(y+1,21)*GX,e=cl(y+2,21)*GX;for(let x=0;x<GX;x++)t[c+x]=g[c+x]-HP*(u[a+x]+u[b+x]+u[c+x]+u[d+x]+u[e+x])/25}
    fy.set(flat);
  }
  put(fy,0,GX*GY,5);
  half(fc,GX*GY);half(fr,GX*GY+GX*GY/4);
}
function put(a,off,n,floor){
  let m=0;for(let i=0;i<n;i++)m+=a[i];m/=n;
  let s=0;for(let i=0;i<n;i++)s+=(a[i]-m)**2;s=Math.max(Math.sqrt(s/n),floor);
  for(let i=0;i<n;i++)feat[off+i]=Math.max(-CLIP,Math.min(CLIP,(a[i]-m)/s));
}
const hb=new Float32Array(GX*GY/4);
function half(a,off){
  for(let y=0;y<GY/2;y++)for(let x=0;x<GX/2;x++){const p=y*2*GX+x*2;hb[y*GX/2+x]=(a[p]+a[p+1]+a[p+GX]+a[p+GX+1])/4}
  put(hb,off,hb.length,10);
}
function project(){
  const f=feat,b=basis,o=proj,F0=F,D0=D,c=center;let n=0;
  for(let i=0;i<F0;i++)c[i]=f[i]-mean[i];
  for(let d=0,p=0;d<D0;d++,p+=F0){let s=0;for(let i=0;i<F0;i+=4)s+=b[p+i]*c[i]+b[p+i+1]*c[i+1]+b[p+i+2]*c[i+2]+b[p+i+3]*c[i+3];o[d]=s;n+=s*s}
  n=127*Math.sqrt(n)||1;for(let d=0;d<D0;d++)o[d]/=n;
}
const TOP=14,PRE=32,KEEP=500;
let rough,hist=new Int32Array(1024);
function search(){                              // first roughly on 32 features, then the best 500 exactly
  const id=new Int32Array(TOP).fill(-1),sc=new Float32Array(TOP).fill(-9);
  let hi=-9;hist.fill(0);
  for(let i=0,o=0;i<N;i++,o+=D){
    let s=0;for(let d=0;d<PRE;d+=4)s+=proj[d]*vecs[o+d]+proj[d+1]*vecs[o+d+1]+proj[d+2]*vecs[o+d+2]+proj[d+3]*vecs[o+d+3];
    rough[i]=s;hist[(s+1)*511|0]++;
  }
  let cut=1023,n=0;while(cut>0&&(n+=hist[cut])<KEEP)cut--;
  const min=cut/511-1;
  for(let i=0;i<N;i++){
    if(rough[i]<min)continue;
    const o=i*D;let s=rough[i];for(let d=PRE;d<D;d+=4)s+=proj[d]*vecs[o+d]+proj[d+1]*vecs[o+d+1]+proj[d+2]*vecs[o+d+2]+proj[d+3]*vecs[o+d+3];
    if(s>sc[TOP-1]){let j=TOP-1;while(j&&sc[j-1]<s){sc[j]=sc[j-1];id[j]=id[j-1];j--}sc[j]=s;id[j]=i}
  }
  return {id:[...id],sc:[...sc]};
}
const turn=q=>[q[2],q[3],q[0],q[1]],shrink=(q,f)=>{const c=mid(q);return q.map(p=>({x:p.x+(c.x-p.x)*2*f,y:p.y+(c.y-p.y)*2*f}))};
const look=(img,q,flip)=>{features(img,homography(flip?turn(q):q),0);project();const r=search();r.q=q;r.flip=flip;return r};
function likeness(img,q,flip,ids){              // likeness to a few known cards, without searching everything
  features(img,homography(flip?turn(q):q),0,2);project();let m=-9;
  for(const i of ids){let s=0;const o=i*D;for(let d=0;d<D;d++)s+=proj[d]*vecs[o+d];if(s>m)m=s}
  return m;
}
function settle(img,q,flip,ids,steps){          // move corners and sides until the frame fits the card exactly
  const w=dist(q[0],q[1]);let v=likeness(img,q,flip,ids);
  for(const f of steps)for(const m of f>.02?[[0,1,2,3],[0,1],[1,2],[2,3],[3,0]]:[[0,1],[1,2],[2,3],[3,0],[0],[1],[2],[3]])for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){
    const t=q.map((p,i)=>m.includes(i)?{x:p.x+dx*f*w,y:p.y+dy*f*w}:p),n=likeness(img,t,flip,ids);
    if(n>v){v=n;q=t}
  }
  return {q,v};
}
/* Card in a sleeve or toploader: the edge of the plastic was found, not that of the card */
const inner=q=>{const at=(u,v)=>{const H=homography(q),z=H[6]*u+H[7]*v+1;return {x:(H[0]*u+H[1]*v+H[2])/z,y:(H[3]*u+H[4]*v+H[5])/z}};return [at(.09,.08),at(.91,.08),at(.91,.96),at(.09,.96)]};
// far ahead of every other card: no need to search further
const clear=r=>r.sc[0]>=.8||r.sc[0]>.6&&r.sc[0]-r.sc[3]>.15;
function sharpen(img,best,fit=true){
  if(clear(best))return best;
  const keep=r=>{if(r.sc[0]>best.sc[0])best=r},q=best.q,f=best.flip;
  for(const t of [shrink(q,.03),shrink(q,.06),shrink(q,-.03),shrink(q,-.06),inner(q)]){keep(look(img,t,f));if(clear(best))return best}
  if(REFINE&&fit&&best.sc[0]>.42){const r=look(img,settle(img,best.q,f,best.id.slice(0,8).filter(i=>i>=0),[.03,.012]).q,f);r.settled=true;keep(r)}
  return best;
}
function recognise(img,q){                       // a single frame, for the search frame and the benchmark
  let a=look(img,q,false);
  if(clear(a))return a;
  const b=look(img,q,true);
  if(clear(b))return b;
  const [x,y]=[sharpen(img,a,false),sharpen(img,b,false)];
  return sharpen(img,x.sc[0]>=y.sc[0]?x:y);
}
/* Find the real card edge along every side and intersect four lines: far more precise than the artwork alone */
function snap(img,q,reach=.045){
  const {data,width:W,height:HH}=img,w=(dist(q[0],q[1])+dist(q[2],q[3]))/2,R=Math.max(3,Math.min(16,Math.round(w*reach))),lines=[];let good=0;
  const c=mid(q),lum=(x,y)=>{const X=x|0,Y=y|0;if(X<0||Y<0||X>=W-1||Y>=HH-1)return -1;const a=x-X,b=y-Y,p=(Y*W+X)*4,f=o=>.299*data[o]+.587*data[o+1]+.114*data[o+2];return (f(p)*(1-a)+f(p+4)*a)*(1-b)+(f(p+W*4)*(1-a)+f(p+W*4+4)*a)*b};
  for(let k=0;k<4;k++){
    const a=q[k],b=q[(k+1)%4],L=dist(a,b),tx=(b.x-a.x)/L,ty=(b.y-a.y)/L;let nx=ty,ny=-tx;
    if((a.x+b.x)/2*nx+(a.y+b.y)/2*ny<c.x*nx+c.y*ny){nx=-nx;ny=-ny}      // outwards
    const S=28,prof=[];
    for(let i=0;i<S;i++){const f=.1+.8*(i+.5)/S,x=a.x+(b.x-a.x)*f,y=a.y+(b.y-a.y)*f,v=[];for(let r=-R-1;r<=R+1;r++){let m=0,n=0;for(let o=-1;o<=1;o++){const g=lum(x+nx*r+tx*o*1.5,y+ny*r+ty*o*1.5);if(g>=0){m+=g;n++}}v.push(n?m/n:NaN)}prof.push(v)}
    // all candidates vote for a line: offset and slope along the side
    const cand=prof.map((v,i)=>{const l=[];for(let r=1;r<v.length-1;r++){const g=Math.abs(v[r+1]-v[r-1]);if(g>7&&g>=Math.abs(v[r]-v[r-2]||0)&&g>=Math.abs((v[r+2]??v[r+1])-v[r])){const g0=Math.abs(v[r]-(v[r-2]??v[r])),g1=Math.abs((v[r+2]??v[r])-v[r]),d=g0+g1-2*g,s=d<-1e-6?Math.max(-.5,Math.min(.5,(g0-g1)/2/d)):0;l.push([r-R-1+s,Math.min(g,45)])}}return l});
    let best=0,bo=0,bs=0;
    for(let o=-R;o<=R;o+=.5)for(let sl=-3;sl<=3;sl+=.75){let v=0;for(let i=0;i<S;i++){const e=o+sl*((i+.5)/S-.5)*2;let m=0;for(const [d,g] of cand[i]){const z=Math.abs(d-e);if(z<1.1){const u=(1-z/1.1)*(.4+g/45);if(u>m)m=u}}v+=m}v*=1-.35*Math.abs(o)/R-.03*Math.abs(sl);if(v>best){best=v;bo=o;bs=sl}}
    const P=[];for(let i=0;i<S;i++){const u=((i+.5)/S-.5)*2,e=bo+bs*u;let m=1.3,h=null;for(const [d] of cand[i])if(Math.abs(d-e)<m){m=Math.abs(d-e);h=d}if(h!==null)P.push([u,h])}
    if(P.length<S*.5){lines.push([a.x,a.y,tx,ty]);continue}
    good++;let keep=P,o=bo,sl=bs;
    for(let r=0;r<3;r++){let n=0,x=0,y=0,xx=0,xy=0;for(const [u,h] of keep){n++;x+=u;y+=h;xx+=u*u;xy+=u*h}const D=n*xx-x*x;if(Math.abs(D)<1e-6)break;sl=(n*xy-x*y)/D;o=(y-sl*x)/n;const e=P.filter(([u,h])=>Math.abs(h-o-sl*u)<.7);if(e.length<S*.4)break;keep=e}
    const at=u=>{const f=.5+.4*u,e=o+sl*u;return [a.x+(b.x-a.x)*f+nx*e,a.y+(b.y-a.y)*f+ny*e]},[x0,y0]=at(-1),[x1,y1]=at(1),l=Math.hypot(x1-x0,y1-y0);
    lines.push([x0,y0,(x1-x0)/l,(y1-y0)/l]);
  }
  if(good<2)return null;
  const out=[];
  for(let k=0;k<4;k++){const [x,y,u,v]=lines[(k+3)%4],[X,Y,U,V]=lines[k],d=u*V-v*U;if(Math.abs(d)<.3)return null;const t=((X-x)*V-(Y-y)*U)/d;out.push({x:x+u*t,y:y+v*t})}
  return out.every((p,i)=>dist(p,q[i])<w*reach*1.9)?{q:out,good}:null;
}
function exact(img,q,flip,ids){                  // only accept it if the card fits at least as well
  let v=likeness(img,q,flip,ids);
  for(const r of [.045,.02]){const s=snap(img,q,r);if(!s)break;const n=likeness(img,s.q,flip,ids);if(n<v-.035)break;q=s.q;v=Math.max(v,n)}
  return {q,v};
}
let turnFrame=0;
const overlap=(a,b)=>inside(mid(a),b)||inside(mid(b),a);
const shift=(q,x,y)=>q.map(p=>({x:p.x+x,y:p.y+y}));
/* Cards in a binder lie in a grid: also look in the pockets next to a recognised card */
function neighbours(cards,img){
  const out=[];
  for(const q of cards){
    const w=dist(q[0],q[1]),h=dist(q[1],q[2]),ux={x:(q[1].x-q[0].x+q[2].x-q[3].x)/2/w,y:(q[1].y-q[0].y+q[2].y-q[3].y)/2/w},uy={x:(q[3].x-q[0].x+q[2].x-q[1].x)/2/h,y:(q[3].y-q[0].y+q[2].y-q[1].y)/2/h};
    for(const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]){
      // known distance to another card in the same direction, otherwise a common gap
      let step=(a?w:h)*(a?1.09:1.07),best=1e9;
      for(const o of cards){if(o===q)continue;const d={x:mid(o).x-mid(q).x,y:mid(o).y-mid(q).y},x=d.x*ux.x+d.y*ux.y,y=d.x*uy.x+d.y*uy.y,along=Math.abs(a?x:y),off=Math.abs(a?y:x);
        if(off<w*.2&&along>(a?w:h)*.95&&along<(a?w:h)*1.35&&along<best){best=along;step=along}}
      const u=a?ux:uy,g=a||b,n=shift(q,u.x*step*g,u.y*step*g),m=mid(n);
      if(m.x<w*.35||m.y<h*.35||m.x>img.width-w*.35||m.y>img.height-h*.35)continue;
      if(!out.some(o=>overlap(o,n))&&!cards.some(c=>overlap(c,n)))out.push(n);
    }
  }
  return out;
}
let quads=[],spin=0;
function scan(img,known){
  const t0=performance.now(),out=[],taken=[],late=ms=>performance.now()-t0>ms;
  for(const k of known){                         // follow recognised cards by their artwork
    const w=dist(k.q[0],k.q[1]);let q=k.q,v=likeness(img,q,k.flip,[k.ref]);
    if(v<k.best-.12)for(const r of [.05,.11])for(const [x,y] of [[1,0],[-1,0],[0,1],[0,-1],[.7,.7],[-.7,.7],[.7,-.7],[-.7,-.7]]){const c=shift(k.q,x*r*w,y*r*w),n=likeness(img,c,k.flip,[k.ref]);if(n>v){v=n;q=c}}
    if(v>.3&&v<k.best-.03)({q,v}=settle(img,q,k.flip,[k.ref],v<k.best-.08?[.03,.012]:[.012]));
    else if(v<.93&&turnFrame%4===k.uid%4)({q,v}=settle(img,q,k.flip,[k.ref],[.02,.008]));   // tighten the frame now and then
    if(v>.5||v>k.best-.12&&v>.42){({q,v}=exact(img,q,k.flip,[k.ref]));out.push({q,uid:k.uid,v});taken.push(q)}
  }
  turnFrame++;
  const fresh=!known.length||taken.length<known.length||turnFrame%3===0;
  if(fresh)quads=detect(img);
  // recover lost cards through a detected frame
  for(const k of known){
    if(out.some(o=>o.uid===k.uid))continue;
    let q=null,v=.5;const w=dist(k.q[0],k.q[1]);
    for(const c of quads){if(c.group||dist(mid(c.q),mid(k.q))>w*.6||taken.some(t=>overlap(t,c.q)))continue;const n=likeness(img,c.q,k.flip,[k.ref]);if(n>v){v=n;q=c.q}}
    if(q){out.push({q,uid:k.uid,v});taken.push(q)}
  }
  const other=!(turnFrame&1);                    // alternate between upright and upside down
  const open=fresh?quads.filter(c=>!c.group&&!c.cell&&!taken.some(t=>overlap(t,c.q))).slice(0,30):[];
  const seen=[];
  for(const c of open){
    if(late(140)&&seen.length>8)break;
    const r=look(img,c.q,false);
    if(!clear(r)&&other){const b=look(img,c.q,true);if(clear(b)||b.sc[0]>r.sc[0]+.12){seen.push(b);continue}}
    seen.push(r);
  }
  // the best likeness wins among overlapping frames; without a clear likeness the largest wins
  seen.sort((a,b)=>(b.sc[0]>.5||a.sc[0]>.5)?b.sc[0]-a.sc[0]:area(b.q)-area(a.q));
  const pick=[];
  for(const r of seen)if(!pick.some(p=>overlap(p.q,r.q)))pick.push(r);
  spin++;
  pick.forEach((r,i)=>{
    let m=r;
    if(!clear(r)&&!late(170)&&(i+spin)%Math.max(1,Math.ceil(pick.length/4))===0){
      m=sharpen(img,r,!late(120));
      for(const o of seen.filter(o=>o!==r&&overlap(o.q,r.q)).slice(0,2))if(!clear(m)&&!late(170)){const n=sharpen(img,o,false);if(n.sc[0]>m.sc[0])m=n}
    }
    out.push({q:clear(m)?exact(img,m.q,m.flip,[m.id[0]]).q:m.q,match:m});
  });
  // empty spots in the grid
  const sure=out.filter(o=>o.uid||clear(o.match)),base=sure.map(o=>o.q),flip=known.find(k=>k.flip)?known.filter(k=>k.flip).length*2>known.length:false;
  const cells=[...(base.length?neighbours(base,img):[]),...quads.filter(c=>c.cell&&!base.some(b=>overlap(b,c.q))).map(c=>c.q)];
  if(cells.length){
    for(let j=0;j<cells.length&&!late(190);j++){
      const c=cells[(j+spin)%cells.length];let m=look(img,c,flip);
      if(!clear(m)){m=sharpen(img,m,true)}
      if(m.sc[0]<.55||out.some(o=>overlap(o.q,m.q)&&(o.uid||o.match.sc[0]>=m.sc[0])))continue;
      for(let i=out.length-1;i>=0;i--)if(overlap(out[i].q,m.q))out.splice(i,1);   // a better find replaces the large block
      out.push({q:m.q,match:m});
    }
  }
  return out;
}
async function init(){
  let m=self.cv;if(m instanceof Promise)m=await m;
  while(!m.Mat)await new Promise(r=>setTimeout(r,20));
  cv=m;
}
const started=init();
let paper=null;
onmessage=async e=>{
  const m=e.data;
  try{
    if(m.type==='index'){
      const head=new Uint32Array(m.buffer,0,4);[N,D,F]=head;
      [CLIP,HP]=new Float32Array(m.buffer,16,2);
      let o=24;mean=new Float32Array(m.buffer,o,F);o+=F*4;basis=new Float32Array(m.buffer,o,F*D);o+=F*D*4;vecs=new Int8Array(m.buffer,o,N*D);
      feat=new Float32Array(F);center=new Float32Array(F);rough=new Float32Array(N);proj=new Float32Array(D);
      await started;let offscreen=false;try{offscreen=!!new OffscreenCanvas(4,4).getContext('2d')}catch{}
      postMessage({type:'ready',offscreen});return;
    }
    const t0=performance.now();let img;
    if(m.bitmap){
      if(!paper||paper.canvas.width!==m.w||paper.canvas.height!==m.h)paper=new OffscreenCanvas(m.w,m.h).getContext('2d',{willReadFrequently:true});
      paper.drawImage(m.bitmap,0,0);m.bitmap.close();img=paper.getImageData(0,0,m.w,m.h);
    }else img={data:new Uint8ClampedArray(m.data),width:m.w,height:m.h};
    const out=scan(img,m.known);
    let guide=null;
    if(m.guide)guide=recognise(img,m.guide);
    postMessage({type:'result',out,guide,ms:performance.now()-t0});
  }catch(err){postMessage({type:'error',message:String(err&&err.stack||err)})}
};
