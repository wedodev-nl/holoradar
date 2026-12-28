/* App on the home screen: keep large files, always fetch the app itself fresh first. */
const CACHE='holoradar-2';
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n!==CACHE).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
const save=(req,res)=>{if(res.ok){const c=res.clone();caches.open(CACHE).then(s=>s.put(req,c)).catch(()=>{})}return res};
self.addEventListener('fetch',e=>{
  const r=e.request,u=new URL(r.url);
  if(r.method!=='GET')return;
  if(u.hostname==='cdn.jsdelivr.net'){           // fixed versions: download once
    e.respondWith(caches.match(r).then(h=>h&&h.type!=='opaque'?h:fetch(r.url,{mode:'cors',credentials:'omit'}).then(x=>save(r,x))));
  }else if(u.origin===location.origin&&u.pathname.includes('/data/')){   // start fast, update in the background
    e.respondWith(caches.match(r).then(h=>{const n=fetch(r).then(x=>save(r,x));if(h){e.waitUntil(n.catch(()=>{}));return h}return n}));
  }else if(u.origin===location.origin||u.hostname==='raw.githubusercontent.com'){
    e.respondWith(fetch(r).then(x=>save(r,x)).catch(()=>caches.match(r,{ignoreSearch:true}).then(h=>h||Response.error())));
  }                                              // prices always come straight from the network
});
