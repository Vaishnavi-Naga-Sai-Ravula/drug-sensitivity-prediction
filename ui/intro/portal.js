export default function(component){
 const {data,setStateValue}=component;
 const safeRead=k=>{try{return localStorage.getItem(k)}catch{return null}};
 const safeWrite=(k,v)=>{try{localStorage.setItem(k,v)}catch{}};
 function syncWorkspaceViewport(){
  document.querySelectorAll('#pathdsp-intro-overlay').forEach(el=>el.remove());
  document.body.classList.remove('pathdsp-intro-live');
  document.documentElement.style.overflow='';
  document.body.style.overflow='';
  document.documentElement.style.height='';
  document.body.style.height='';
  try{
   window.scrollTo({top:0,left:0,behavior:'instant'});
   const main=document.querySelector('[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main');
   if(main&&typeof main.scrollTo==='function')main.scrollTo(0,0);
  }catch{}
  const kick=()=>{try{window.dispatchEvent(new Event('resize'))}catch{}};
  requestAnimationFrame(kick);
  setTimeout(kick,120);
  setTimeout(kick,380);
  checkBrowserZoom();
  if(!window.__pathdspZoomListener){window.__pathdspZoomListener=true;window.addEventListener('resize',checkBrowserZoom)}
 }
 function checkBrowserZoom(){
  try{
   const existing=document.getElementById('pathdsp-zoom-tip');
   const zoomedOut=(window.outerWidth>0&&window.innerWidth>0&&(window.outerWidth/window.innerWidth)<0.86);
   if(!zoomedOut){existing?.remove();return}
   if(existing)return;
   const bar=document.createElement('div');
   bar.id='pathdsp-zoom-tip';
   bar.style.cssText='position:fixed;bottom:18px;right:18px;z-index:2147483000;display:flex;align-items:center;gap:12px;padding:12px 16px;border-radius:14px;border:1px solid #67f3ca88;background:#071b2be8;color:#edf7fa;font:600 14px Inter,system-ui,sans-serif;box-shadow:0 12px 32px #00000077;backdrop-filter:blur(12px)';
   bar.innerHTML='<span>Browser zoom is below 100% — press <b>Ctrl + 0</b> for full desktop size</span><button type="button" style="border:1px solid #67f3ca77;background:#103847;color:#67f3ca;border-radius:8px;padding:4px 10px;cursor:pointer;font:600 12px system-ui">Dismiss</button>';
   bar.querySelector('button').onclick=()=>bar.remove();
   document.body.append(bar);
  }catch{}
 }
 if(!window.__pathdspPreferencesAnnounced){
  window.__pathdspPreferencesAnnounced=true;
  const savedTheme=safeRead('pathdsp.theme.v2');
  setStateValue('preferences',{theme:['light','dark'].includes(savedTheme)?savedTheme:'default',reduced:safeRead('pathdsp.motion.v2')==='reduce'});
 }
 if(data.theme){
  safeWrite('pathdsp.theme.v2',data.theme);
  safeWrite('pathdsp.motion.v2',data.reduced?'reduce':'full');
 }
 window.__pathdspDisposeIntro?.();
 if(!data.active||window.__pathdspFinishedGen===data.generation){
  syncWorkspaceViewport();
  return;
 }
 const root=document.createElement('section');
 root.id='pathdsp-intro-overlay';
 root.setAttribute('role','dialog');
 root.setAttribute('aria-modal','true');
 root.setAttribute('aria-label','BIOVYRA introduction');
 root.innerHTML='<div class="ambient"></div><video id="pathdsp-intro-video" muted playsinline preload="auto" aria-label="BIOVYRA introduction"></video><div class="intro-top"><span class="intro-wordmark">BIOVYRA · COMPUTATIONAL ONCOLOGY</span><button id="pathdsp-skip-intro" type="button">Skip Intro <span aria-hidden="true">↗</span></button></div><div class="intro-fallback" hidden><p>Begin your exploration of molecular intelligence.</p><button id="pathdsp-play-intro" type="button">Play Intro</button><p>Or skip immediately to the research workspace.</p></div><div class="intro-bottom"><span>EXPLAINABLE DRUG RESPONSE RESEARCH</span><div class="intro-track"><div class="intro-progress"></div></div></div>';
 document.body.append(root);
 document.body.classList.add('pathdsp-intro-live');
 const video=root.querySelector('video'),skip=root.querySelector('#pathdsp-skip-intro'),play=root.querySelector('#pathdsp-play-intro'),fallback=root.querySelector('.intro-fallback');
 let done=false,timer,exitTimer;
 video.muted=true;
 video.src=new URL(data.video_url,document.baseURI).href;
 function fit(){
  const ratio=innerWidth/Math.max(1,innerHeight);
  root.classList.toggle('portrait',ratio<0.95||ratio>2.5);
 }
 fit();
 function dispose(){
  if(window.__pathdspDisposeIntro!==dispose)return;
  delete window.__pathdspDisposeIntro;
  clearTimeout(timer);clearTimeout(exitTimer);
  video.onended=null;video.onerror=null;video.ontimeupdate=null;
  video.pause();video.removeAttribute('src');video.load();
  window.removeEventListener('resize',fit);
  root.removeEventListener('keydown',keyHandler);
  root.remove();
  document.body.classList.remove('pathdsp-intro-live');
 }
 function finish(reason){
  if(done)return;
  done=true;
  window.__pathdspFinishedGen=data.generation;
  clearTimeout(timer);
  video.pause();
  root.classList.add('leaving');
  exitTimer=setTimeout(()=>{
   dispose();
   syncWorkspaceViewport();
   setStateValue('finished',{generation:data.generation,reason});
  },data.reduced?0:220);
 }
 function attempt(){
  fallback.hidden=true;
  video.play().catch(()=>{fallback.hidden=false;play.focus()});
 }
 skip.onclick=()=>finish('skip');
 play.onclick=attempt;
 video.onended=()=>finish('ended');
 video.onerror=()=>finish('error');
 video.ontimeupdate=()=>{if(video.duration)root.querySelector('.intro-progress').style.width=(100*video.currentTime/video.duration)+'%'};
 const keyHandler=e=>{
  if(e.key==='Escape'){finish('skip');return}
  if(e.key==='Tab'){
   const controls=[skip,...(fallback.hidden?[]:[play])];
   e.preventDefault();
   controls[(controls.indexOf(document.activeElement)+(e.shiftKey?-1:1)+controls.length)%controls.length].focus();
  }
 };
 root.addEventListener('keydown',keyHandler);
 window.addEventListener('resize',fit);
 skip.focus();
 if(data.reduced||matchMedia('(prefers-reduced-motion: reduce)').matches){
  finish('reduced');
 }else{
  attempt();
  timer=setTimeout(()=>{if(video.readyState<1)finish('error')},12000);
 }
 window.__pathdspDisposeIntro=dispose;
 return dispose;
}
