"""Build a standalone HTML player for the data-driven 'perfect mouth'.

Computes the per-frame poses from the gt_4446 EMA (same gain+smoothing as
perfect_generation.py) and emits generation_player.html: a canvas port of
perfect_mouth.draw() with play/pause, speed (0.25x/0.5x/1x), frame-step, and a
scrub slider. Fully self-contained (data embedded), no server needed.

  python build_player.py  ->  generation_player.html
"""
import csv, json, numpy as np
from scipy.ndimage import gaussian_filter1d

CSV = "outputs/gt_4446_2273_000021_000001_ema.csv"
FR  = 49.7
SENTENCE = "I don't drink it myself but I like to see it behave when it's poured"

K = 3
REL = {"TD_x":0.65,"TD_y":0.55,"TB_x":0.85,"TB_y":0.80,"TT_x":1.00,"TT_y":1.10,
       "LI_x":0.28,"LI_y":0.82,"UL_x":0.15,"UL_y":0.22,"LL_x":0.28,"LL_y":0.73}
SMOOTH_SIGMA = 1.1
REST_UL_y, REST_LL_y = 2.0, -4.0

rows = list(csv.reader(open(CSV))); names = rows[0]
D = np.array([[float(x) for x in r] for r in rows[1:]])
col = {n:i for i,n in enumerate(names)}
N = len(D)
D = gaussian_filter1d(D, sigma=SMOOTH_SIGMA, axis=0, mode="nearest")

def dev(ch, i): return D[i, col[ch]] * K * REL[ch]
clip = lambda v,lo,hi: float(np.clip(v,lo,hi))

LIP_V = 1.0   # no lip exaggeration: lips at true SPARC scale (matches perfect_generation.py)

def pose(i):
    dors  = 49 + dev("TD_y", i); body = 47 + dev("TB_y", i)
    tipy  = 49 + dev("TT_y", i); blade = 47 + 0.5*(dev("TB_y", i)+dev("TT_y", i))
    tipx  = 71 + dev("TT_x", i); jaw = 0.30 - dev("LI_y", i)*0.06
    # independent lips: upper (UL_y) vs lower (LL_y) so /f,v/ differ from bilabials
    ul_dy = dev("UL_y", i)*LIP_V; ll_dy = dev("LL_y", i)*LIP_V
    ul_dx = dev("UL_x", i); ll_dx = dev("LL_x", i)
    return dict(jaw=round(clip(jaw,0.02,1.0),3), tipx=round(clip(tipx,62,74),2),
                tipy=round(clip(tipy,40,58),2), dors=round(clip(dors,40,64),2),
                body=round(clip(body,40,58),2), blade=round(clip(blade,40,58),2),
                ul_dy=round(clip(ul_dy,-4,5),2), ll_dy=round(clip(ll_dy,-6,6),2),
                ul_dx=round(clip(ul_dx,-2,2),2), ll_dx=round(clip(ll_dx,-3,3),2))

POSES = [pose(i) for i in range(N)]

# ---- karaoke data: word spans (frames) + phoneme track --------------------
align = json.load(open("outputs/alignment.json"))     # per-word char timings
disp  = SENTENCE.split()                               # display orthography, in order
assert len(disp) == len(align), (len(disp), len(align))
WORDS = [{"w": dw, "f0": a["chars"][0]["f0"], "f1": a["chars"][-1]["f1"]}
         for dw, a in zip(disp, align)]
PHON = json.load(open("outputs/phonemes.json"))        # {t,frame,ipa,arpabet,word,manner,place,voicing}

HTML = r"""<title>SPARC generation — mouth player</title>
<style>
 :root{--bg:#f4efe6;--ink:#4a3b34;--accent:#c25f6d;--panel:#ece3d3}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--ink);
      font:14px/1.4 system-ui,-apple-system,sans-serif;
      display:flex;flex-direction:column;align-items:center;gap:14px;padding:20px}
 h1{font-size:15px;font-weight:600;margin:0;text-align:center;max-width:460px;opacity:.85}
 canvas{background:var(--bg);border:1px solid #ddd1bd;border-radius:12px}
 .panel{width:460px;max-width:92vw;display:flex;flex-direction:column;gap:12px}
 .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;justify-content:center}
 button{background:var(--panel);color:var(--ink);border:1px solid #d8cbb8;
        border-radius:8px;padding:8px 14px;cursor:pointer;font-size:14px;font-weight:500}
 button:hover{background:#e2d7c4}
 button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
 input[type=range]{width:100%;accent-color:var(--accent)}
 .time{font-variant-numeric:tabular-nums;opacity:.7;min-width:118px;text-align:center}
 .lbl{opacity:.55;font-size:12px;margin-right:2px}
 /* karaoke caption */
 #caption{font-size:17px;font-weight:600;text-align:center;max-width:470px;
          line-height:1.5;letter-spacing:.2px}
 #caption .w{opacity:.35;transition:opacity .08s,color .08s;padding:0 1px}
 #caption .w.on{opacity:1;color:var(--accent)}
 #phon{display:flex;align-items:baseline;gap:12px;justify-content:center;
       min-height:44px;font-variant-numeric:tabular-nums}
 #phon .ipa{font-size:30px;font-weight:700;color:var(--accent);min-width:52px;text-align:center}
 #phon .arp{font-size:13px;opacity:.6;font-family:ui-monospace,Menlo,monospace}
 #phon .feat{font-size:12.5px;opacity:.75;text-align:left;max-width:250px}
 #phon .gest{font-weight:600;color:var(--ink);opacity:.9}
</style>
<div id="caption">__WORDSPANS__</div>
<canvas id="c" width="480" height="600"></canvas>
<div id="phon"><span class="ipa"></span><span class="arp"></span><span class="feat"></span></div>
<div class="panel">
 <input id="scrub" type="range" min="0" max="__NM1__" value="0" step="1"/>
 <div class="row">
  <button id="play">▶ Play</button>
  <button id="step-" title="prev frame">⟨</button>
  <button id="step+" title="next frame">⟩</button>
  <span class="lbl">speed</span>
  <button class="spd" data-s="0.25">0.25×</button>
  <button class="spd" data-s="0.5">0.5×</button>
  <button class="spd on" data-s="1">1×</button>
  <span id="time" class="time"></span>
 </div>
</div>
<script>
const POSES=__POSES__, FR=__FR__, N=POSES.length, SENT="__SENTENCE__";
const WORDS=__WORDS__, PHON=__PHON__;
const cv=document.getElementById('c'), ctx=cv.getContext('2d');
// ---- world (matplotlib coords, y up) -> canvas ----
const WX0=10,WX1=100,WY0=4,WY1=116, PAD=28;
const S=Math.min((cv.width-2*PAD)/(WX1-WX0),(cv.height-2*PAD)/(WY1-WY0));
const offX=(cv.width-(WX1-WX0)*S)/2, offY=(cv.height-(WY1-WY0)*S)/2;
const X=x=>offX+(x-WX0)*S, Y=y=>cv.height-offY-(y-WY0)*S;
// ---- palette ----
const BG="#f4efe6",INK="#4a3b34",SKIN="#f7e9d8",TONGUE="#e08894",
      TONGUE_E="#c25f6d",TEETH="#ffffff",LIP="#d07a7d";
// ---- catmull-rom (port of perfect_mouth.catmull) ----
function catmull(cps,seg=26,closed=false){
 let c;
 if(closed) c=[cps[cps.length-1],...cps,cps[0],cps[1]];
 else c=[[2*cps[0][0]-cps[1][0],2*cps[0][1]-cps[1][1]],...cps,
         [2*cps[cps.length-1][0]-cps[cps.length-2][0],2*cps[cps.length-1][1]-cps[cps.length-2][1]]];
 const out=[];
 for(let i=1;i<c.length-2;i++){const p0=c[i-1],p1=c[i],p2=c[i+1],p3=c[i+2];
  for(let k=0;k<seg;k++){const t=k/seg,t2=t*t,t3=t2*t;out.push([
   0.5*((2*p1[0])+(-p0[0]+p2[0])*t+(2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*t2+(-p0[0]+3*p1[0]-3*p2[0]+p3[0])*t3),
   0.5*((2*p1[1])+(-p0[1]+p2[1])*t+(2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*t2+(-p0[1]+3*p1[1]-3*p2[1]+p3[1])*t3)]);}}
 if(!closed) out.push(c[c.length-2]);
 return out;
}
function path(pts){ctx.beginPath();pts.forEach((p,i)=>{const x=X(p[0]),y=Y(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});}
function poly(pts,fill,edge,lw){path(pts);ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill();}if(edge){ctx.strokeStyle=edge;ctx.lineWidth=lw*S/5;ctx.lineJoin='round';ctx.stroke();}}
function line(pts,col,lw){path(pts);ctx.strokeStyle=col;ctx.lineWidth=lw*S/5;ctx.lineCap='round';ctx.lineJoin='round';ctx.stroke();}
function dot(p,r,fill,edge){ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),r*S/5,0,7);ctx.fillStyle=fill;ctx.fill();if(edge){ctx.strokeStyle=edge;ctx.lineWidth=1*S/5;ctx.stroke();}}

const ROOF=[[38,50],[40,57],[45,63],[54,66],[62,64],[68,60],[71,57]];
const PHARYNX=[[38,50],[38,40],[40,30],[43,22]];
const RIDGE=[71,57], UP_TEETH=[[72,56],[73,49]], UP_LIP=[85,55];

function draw(p){
 ctx.clearRect(0,0,cv.width,cv.height);
 const jd=15*p.jaw;
 // independent lips (UL_y vs LL_y) so /f,v/ read differently from bilabials
 const ulx=UP_LIP[0]+(p.ul_dx||0), uly=UP_LIP[1]+(p.ul_dy||0);
 const llx=UP_LIP[0]-0.5+(p.ll_dx||0), lly=(UP_LIP[1]-6)+(p.ll_dy||0);
 // head silhouette
 const head=[[50,112],[66,108],[74,98],[77,86],[77,76],[92,66],[86,62],[82,59],
   [ulx,uly+1.5],[ulx+1,uly-0.5],[llx+1,lly-0.5],[llx,lly-2.0],
   [80,30-jd],[70,22-jd],[57,20-jd],[48,24],[45,10],[30,10],[16,40],[17,74],[30,100]];
 poly(catmull(head,20,true),SKIN,INK,2.5);
 // tongue
 const root=[40,40-jd*0.4];
 const surf=catmull([root,[45,p.dors-5],[50,p.dors],[58,p.body],[65,p.blade],[p.tipx,p.tipy]],30);
 const floor=32-jd*0.5;
 const under=catmull([[p.tipx,p.tipy-1.5],[p.tipx-3,floor+3],[55,floor],[46,floor+1],[40,floor+4],root],22);
 poly(surf.concat(under),TONGUE,TONGUE_E,2);
 // palate + pharynx + ridge
 line(catmull(ROOF,26),INK,2.2);
 line(catmull(PHARYNX,16),INK,2.2);
 dot(RIDGE,3.5,INK,null);
 // teeth
 line(UP_TEETH,TEETH,5);
 line([[72.5,lly+7],[73,lly+2]],TEETH,5);
 // lips
 dot([ulx+0.5,uly+0.5],2.4,LIP,INK);
 dot([llx+0.5,lly-0.5],2.6,LIP,INK);
}

// ---- karaoke caption ----
const capEl=document.getElementById('caption'), wEls=[...capEl.querySelectorAll('.w')];
const ipaEl=document.querySelector('#phon .ipa'), arpEl=document.querySelector('#phon .arp'),
      featEl=document.querySelector('#phon .feat');
// short gesture label from articulatory features
function gesture(p){
 const m=p.manner, pl=p.place;
 if(m==='stop'&&pl.includes('bilabial')) return 'lips seal (bilabial)';
 if(m==='nasal'&&pl.includes('bilabial')) return 'lips seal (nasal)';
 if(m==='fricative'&&pl.includes('sibilant')) return 'tongue-tip groove (sibilant)';
 if(m==='fricative'&&pl.includes('labiodental')) return 'lip-to-teeth';
 if(m==='stop'&&pl.includes('alveolar')) return 'tongue tip → ridge';
 if(m==='nasal'&&pl.includes('alveolar')) return 'tongue tip → ridge (nasal)';
 if(pl.includes('velar')) return 'tongue dorsum → soft palate';
 if(m==='approximant'&&pl.includes('retroflex')) return 'tongue bunched (rhotic)';
 if(m==='approximant'&&pl.includes('lateral')) return 'tongue-tip lateral';
 if(m==='approximant') return 'glide';
 if(m==='diphthong'||m==='vowel') return 'vowel — jaw/tongue shape';
 return m;
}
function caption(frame){
 // active word: within [f0,f1]
 let wi=-1;
 for(let k=0;k<WORDS.length;k++){ if(frame>=WORDS[k].f0 && frame<=WORDS[k].f1){wi=k;break;} }
 wEls.forEach((el,k)=>el.classList.toggle('on', k===wi));
 // active phoneme: last onset <= frame
 let p=null;
 for(let k=0;k<PHON.length;k++){ if(PHON[k].frame<=frame) p=PHON[k]; else break; }
 if(p){ ipaEl.textContent=p.ipa; arpEl.textContent=p.arpabet;
   featEl.innerHTML=`<span class="gest">${gesture(p)}</span><br>${p.place} · ${p.voicing}`; }
 else { ipaEl.textContent=''; arpEl.textContent=''; featEl.textContent=''; }
}

// ---- playback ----
const scrub=document.getElementById('scrub'), playBtn=document.getElementById('play'),
      timeEl=document.getElementById('time');
let frame=0, playing=false, speed=1, last=0, acc=0;
function show(f){frame=Math.max(0,Math.min(N-1,Math.round(f)));draw(POSES[frame]);
 scrub.value=frame;timeEl.textContent=`${(frame/FR).toFixed(2)}s · f${frame}/${N-1}`;caption(frame);}
function loop(ts){if(!playing)return;if(!last)last=ts;
 acc+=(ts-last)/1000*FR*speed; last=ts;
 if(acc>=1){let nf=frame+Math.floor(acc);acc-=Math.floor(acc);
  if(nf>=N){nf=0;} show(nf);}
 requestAnimationFrame(loop);}
function setPlay(v){playing=v;playBtn.textContent=v?'⏸ Pause':'▶ Play';playBtn.classList.toggle('on',v);
 if(v){last=0;acc=0;if(frame>=N-1)show(0);requestAnimationFrame(loop);}}
playBtn.onclick=()=>setPlay(!playing);
scrub.oninput=()=>{setPlay(false);show(+scrub.value);};
document.getElementById('step+').onclick=()=>{setPlay(false);show(frame+1);};
document.getElementById('step-').onclick=()=>{setPlay(false);show(frame-1);};
document.querySelectorAll('.spd').forEach(b=>b.onclick=()=>{
 speed=+b.dataset.s;document.querySelectorAll('.spd').forEach(x=>x.classList.remove('on'));b.classList.add('on');});
window.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();setPlay(!playing);}
 else if(e.code==='ArrowRight'){setPlay(false);show(frame+1);}
 else if(e.code==='ArrowLeft'){setPlay(false);show(frame-1);}});
show(0);
</script>
"""

wordspans = " ".join(f'<span class="w">{w["w"]}</span>' for w in WORDS)

html = (HTML.replace("__POSES__", json.dumps(POSES))
            .replace("__WORDS__", json.dumps(WORDS))
            .replace("__PHON__", json.dumps(PHON, ensure_ascii=False))
            .replace("__WORDSPANS__", wordspans)
            .replace("__FR__", str(FR))
            .replace("__NM1__", str(N-1))
            .replace("__SENTENCE__", SENTENCE))
with open("generation_player.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"wrote generation_player.html ({N} frames, {len(WORDS)} words, {len(PHON)} phonemes)")
