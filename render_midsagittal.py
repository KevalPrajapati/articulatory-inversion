"""Midsagittal renderer for SPARC EMA + motion validation.

DO NOT touch SPARC / z-score inversion / anchoring math (verified correct).
Work is in the renderer + rest-position template only.

anchoring: physical = rest + normalized * k   (global k)

Emits:
  - midsagittal.html          (animated, all 169 frames, data-driven lips)
  - outputs/midsagittal_frame80.png       (static re-render, matplotlib)
  - outputs/bilabial_closure.png          (a min-aperture frame)
  - outputs/midsagittal_anim.gif          (motion, matplotlib, chosen k)
and prints Gates 0-4.
"""
import csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import gaussian_filter1d

CSV = "outputs/gt_4446_2273_000021_000001_ema.csv"
FRAME = 80
FR = 49.7  # Hz

HTML = r"""<title>SPARC midsagittal — animated</title>
<style>
 body{margin:0;background:#0d1117;color:#c9d1d9;font:14px system-ui,sans-serif;
      display:flex;flex-direction:column;align-items:center;gap:10px;padding:16px}
 canvas{background:#12161c;border:1px solid #30363d;border-radius:8px}
 .row{display:flex;gap:12px;align-items:center}
 button{background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:6px 12px;cursor:pointer}
 input[type=range]{width:420px}
 #meta{opacity:.75;font-size:12px}
</style>
<canvas id="c" width="680" height="540"></canvas>
<div class="row">
 <button id="play">▶ play</button>
 <input id="scrub" type="range" min="0" value="0"/>
 <span id="fnum"></span>
</div>
<div id="meta"></div>
<script>
const DATA = /*__DATA__*/;
const cv=document.getElementById('c'), ctx=cv.getContext('2d');
const S=6.6, PADX=95, PADY=64;
const X=mx=>PADX+(mx+14)*S, Y=my=>cv.height-PADY-(my+32)*S, P=p=>[X(p[0]),Y(p[1])];
function stroke(pts,col,w){ctx.beginPath();pts.forEach((p,i)=>{const[x,y]=P(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.strokeStyle=col;ctx.lineWidth=w;ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke();}
function fill(pts,col){ctx.beginPath();pts.forEach((p,i)=>{const[x,y]=P(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath();ctx.fillStyle=col;ctx.fill();}
function catmull(cps,seg=32){const n=cps.length;const c=[[2*cps[0][0]-cps[1][0],2*cps[0][1]-cps[1][1]],...cps,[2*cps[n-1][0]-cps[n-2][0],2*cps[n-1][1]-cps[n-2][1]]];const o=[];
 for(let i=1;i<c.length-2;i++){const p0=c[i-1],p1=c[i],p2=c[i+1],p3=c[i+2];
  for(let t=0;t<seg;t++){const s=t/seg,s2=s*s,s3=s2*s;o.push([
   0.5*((2*p1[0])+(-p0[0]+p2[0])*s+(2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*s2+(-p0[0]+3*p1[0]-3*p2[0]+p3[0])*s3),
   0.5*((2*p1[1])+(-p0[1]+p2[1])*s+(2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*s2+(-p0[1]+3*p1[1]-3*p2[1]+p3[1])*s3)]);}}
 o.push(cps[n-1]);return o;}
function quad(P0,Pc,P1,seg=16){const o=[];for(let i=0;i<=seg;i++){const t=i/seg;o.push([
 (1-t)**2*P0[0]+2*(1-t)*t*Pc[0]+t*t*P1[0],(1-t)**2*P0[1]+2*(1-t)*t*Pc[1]+t*t*P1[1]]);}return o;}
function lips(UL,LL){const w=3.4,T=2.6,cx=(UL[0]+LL[0])/2,xb=cx-w,xf=cx+w,mid=(UL[1]+LL[1])/2;
 const uyi=Math.max(UL[1],mid),lyi=Math.min(LL[1],mid);
 const up=[...quad([xb,mid],[cx,uyi],[xf,mid]),...quad([xf,mid],[cx,uyi+T],[xb,mid])];
 const lo=[...quad([xb,mid],[cx,lyi],[xf,mid]),...quad([xf,mid],[cx,lyi-T],[xb,mid])];
 return[up,lo];}
function draw(idx){const f=DATA.frames[idx];ctx.clearRect(0,0,cv.width,cv.height);
 stroke(DATA.palate,'#8b949e',3); stroke(DATA.floor,'#2f343b',2);
 stroke(DATA.teeth,'#e6edf3',4);
 const[ax,ay]=P(DATA.alveolar); ctx.fillStyle='#f0a35e';ctx.fillRect(ax-3,ay-3,6,6);
 ctx.fillStyle='#f0a35e';ctx.font='11px system-ui';ctx.fillText('alveolar ridge',ax-96,ay+4);
 const[tx,ty]=P(DATA.teeth[1]);ctx.fillStyle='#e6edf3';ctx.fillText('upper teeth',tx+6,ty+4);
 // tongue: thick surface stroke + smooth underside fill (no invented vertex)
 const root=[f.TD[0]-15,f.TD[1]-11];
 const surf=catmull([root,f.TD,f.TB,f.TT]);
 const lower=catmull([[root[0],root[1]-6],[f.TD[0]-2,f.TD[1]-11],[f.TB[0],f.TB[1]-9],[f.TT[0],f.TT[1]-7]]);
 fill([...surf,...lower.reverse()],'rgba(224,108,117,0.35)');
 stroke(surf,'#e06c75',4);
 // lips: one data-driven mouth, seals when UL_y==LL_y
 const[up,lo]=lips(f.UL,f.LL); fill(up,'#58a6ff'); fill(lo,'#4a90d9');
 const cmap={TD:'#e06c75',TB:'#e06c75',TT:'#e06c75',LI:'#e3b341',UL:'#58a6ff',LL:'#58a6ff'};
 for(const s of['TD','TB','TT','LI','UL','LL']){const[x,y]=P(f[s]);ctx.fillStyle=cmap[s];
  ctx.beginPath();ctx.arc(x,y,3,0,7);ctx.fill();ctx.fillStyle='#c9d1d9';ctx.font='11px monospace';ctx.fillText(s,x+5,y-5);}
 ctx.fillStyle='#6e7681';ctx.font='12px system-ui';ctx.fillText('front →',cv.width-88,cv.height-18);ctx.fillText('← pharynx',14,cv.height-18);
 const ap=(f.UL[1]-f.LL[1]).toFixed(1);
 document.getElementById('fnum').textContent=`frame ${idx}/${DATA.N-1} · ${(idx/DATA.fr).toFixed(2)}s`;
 document.getElementById('meta').textContent=`k=${DATA.K} · tongue-order ${DATA.orderPct}% · lip aperture ${ap} (range ${DATA.apMin}..${DATA.apMax})`;
}
const scrub=document.getElementById('scrub'); scrub.max=DATA.N-1;
let i=Math.min(80,DATA.N-1), playing=false; scrub.value=i; draw(i);
scrub.oninput=()=>{i=+scrub.value;draw(i);};
document.getElementById('play').onclick=e=>{playing=!playing;e.target.textContent=playing?'⏸ pause':'▶ play';};
setInterval(()=>{if(playing){i=(i+1)%DATA.N;scrub.value=i;draw(i);}},20);
</script>
"""

rows = list(csv.reader(open(CSV))); names = rows[0]
D = np.array([[float(x) for x in r] for r in rows[1:]])
col = {n: i for i, n in enumerate(names)}
N = len(D)

# post-gain jitter kill: smooth each channel along the frame axis (sigma below)
SMOOTH_SIGMA = 1.1
D = gaussian_filter1d(D, sigma=SMOOTH_SIGMA, axis=0, mode="nearest")

# ---- rest template (model coords: +x=front, +y=up), mm ---------------------
# Lips: close together at rest (~3mm gap), anchored to the front-teeth line,
# forward of the teeth; UL just above & slightly forward of LL.
REST = {
    "TD": (5.0,  -4.0),
    "TB": (22.0, -8.0),
    "TT": (40.0, -12.0),
    "LI": (44.0, -18.0),
    "UL": (56.0,  2.0),
    "LL": (55.0, -4.0),   # rest aperture UL_y-LL_y = 6 (see Gate 2 note)
}

# ---- per-channel relative gain -------------------------------------------
# SPARC emits ~unit-variance on every channel, flattening the real amplitude
# hierarchy (tongue tip/jaw sweep mm; upper lip barely moves). REL restores it,
# normalised so tongue tip ~= 1.0; the global scale K (chosen by GATE 3) then
# sizes everything at once.  physical = rest + z * K * REL[channel]
REL = {
    "TD_x": 0.65, "TD_y": 0.55,
    "TB_x": 0.85, "TB_y": 0.80,
    "TT_x": 1.00, "TT_y": 1.10,
    "LI_x": 0.28, "LI_y": 0.82,
    "UL_x": 0.15, "UL_y": 0.22,
    "LL_x": 0.28, "LL_y": 0.73,
}

# ---- anatomical background (hardcoded) -------------------------------------
PALATE = [[50,2],[46,8],[38,13],[28,15],[18,14],[8,10],[0,4],[-5,-4],[-8,-16],[-9,-30]]
ROOF_X = [-5,0,8,18,28,38,46,50]           # for palate-clipping interpolation
ROOF_Y = [-4,4,10,14,15,13,8,2]
UPPER_TEETH = [[50,2],[50,-6]]             # upper incisor edge, hangs from palate front
ALVEOLAR = [44.0, -6.5]                    # alveolar ridge: behind teeth (tooth-tip height), coronal target
FLOOR = [[48,-24],[30,-26],[12,-25],[-2,-22],[-9,-30]]

def anchor(row, k):
    # physical = rest + z * k * REL[channel]  (per-channel amplitude hierarchy)
    return {s: (rx + row[col[s+"_x"]]*k*REL[s+"_x"],
                ry + row[col[s+"_y"]]*k*REL[s+"_y"])
            for s,(rx,ry) in REST.items()}

def tongue_ctrl(f):
    """Control points for the tongue surface: a stable posterior root that
    tracks the dorsum (fixed offset) + the three sensors. The extra anchor
    gives the spline a well-defined back tangent so it stops snapping as the
    three points move."""
    td = np.asarray(f["TD"], float)
    root = (td[0]-15.0, td[1]-11.0)
    return [root, f["TD"], f["TB"], f["TT"]]

def catmull(cps, seg=32):
    cps = np.asarray(cps, float)
    c = np.vstack([2*cps[0]-cps[1], cps, 2*cps[-1]-cps[-2]]); out=[]
    for i in range(1, len(c)-2):
        p0,p1,p2,p3 = c[i-1],c[i],c[i+1],c[i+2]
        for t in np.linspace(0,1,seg,endpoint=False):
            out.append(0.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    out.append(cps[-1]); return np.array(out)

# ===========================================================================
# GATE 3 : k-calibration -- no palate clipping + visible motion.
# Run FIRST so the chosen k drives every other gate + the render.
# ===========================================================================
def palate_y(x): return np.interp(x, ROOF_X, ROOF_Y)
print(f"\n=== GATE 3  k-sweep (palate clipping / motion) ===")
print(f"  {'k':>3} {'clip_frames':>12} {'min_margin':>11} {'motion(TT/TB/TD y-range)':>28}")
best_k = None; results={}
for k in [1,2,3,4,5]:
    clip_frames = 0; min_margin = 1e9
    yr = {s: [] for s in ("TT","TB","TD")}
    for i in range(N):
        f = anchor(D[i], k)
        for s in yr: yr[s].append(f[s][1])
        surf = catmull(tongue_ctrl(f))
        # only check samples under the hard-palate roof span
        m = surf[:,0] <= max(ROOF_X)
        margins = palate_y(surf[m,0]) - surf[m,1]   # >0 means tongue below palate
        mm = margins.min()
        min_margin = min(min_margin, mm)
        if mm < 0.5: clip_frames += 1               # 0.5mm safety margin
    ranges = {s: (np.max(yr[s])-np.min(yr[s])) for s in yr}
    motion_ok = min(ranges.values()) > 3.0
    results[k] = (clip_frames, min_margin, ranges, motion_ok)
    print(f"  {k:>3} {clip_frames:>12} {min_margin:>11.2f}   "
          f"TT={ranges['TT']:.1f} TB={ranges['TB']:.1f} TD={ranges['TD']:.1f}"
          f"  {'motion_ok' if motion_ok else 'TOO_STILL'}")
# pick largest k with zero clipping AND visible motion
ok = [k for k in [1,2,3,4,5] if results[k][0]==0 and results[k][3]]
best_k = max(ok) if ok else None
if best_k is None:
    print("  !! no single global k satisfies both -> would need per-axis gains")
    best_k = 3
print(f"  CHOSEN k = {best_k}")
K = best_k  # adopt for all subsequent gates + rendering

# ===========================================================================
# GATE 0 : tongue ordering (must remain ~100% after new template) -- at chosen k
# ===========================================================================
TTx = REST["TT"][0] + D[:,col["TT_x"]]*K*REL["TT_x"]
TBx = REST["TB"][0] + D[:,col["TB_x"]]*K*REL["TB_x"]
TDx = REST["TD"][0] + D[:,col["TD_x"]]*K*REL["TD_x"]
order_pct = 100*np.mean((TTx>TBx)&(TBx>TDx))
print(f"\n=== GATE 0  tongue ordering (k={K}) ===")
print(f"  TT_x > TB_x > TD_x : {order_pct:.1f}%   (must be ~100%)")

# ===========================================================================
# GATE 1 : lip aperture is real (drawn opening == data-driven, and it varies)
# ===========================================================================
ULy = REST["UL"][1] + D[:,col["UL_y"]]*K*REL["UL_y"]
LLy = REST["LL"][1] + D[:,col["LL_y"]]*K*REL["LL_y"]
aperture = ULy - LLy                       # anchored, signed (what drives drawing)
drawn = np.clip(aperture, 0, None)         # what the renderer shows (seal clamp)
data_ref = D[:,col["UL_y"]] - D[:,col["LL_y"]]   # raw normalized aperture signal
print(f"\n=== GATE 1  lip aperture is data-driven (k={K}) ===")
print(f"  corr(anchored aperture, raw UL_y-LL_y)   = {np.corrcoef(aperture, data_ref)[0,1]:.4f}  (drawing keeps the signal)")
print(f"  corr(drawn opening,     anchored aperture)= {np.corrcoef(drawn, aperture)[0,1]:.4f}  (<1 only from seal-clamp at 0)")
print(f"  drawn aperture  min={drawn.min():.2f}  max={drawn.max():.2f}  (varies, not constant)")

# ===========================================================================
# GATE 2 : bilabial closure (m/b/p in myself/but/behave/poured) -> lips seal
# ===========================================================================
order = np.argsort(aperture)               # smallest aperture first
print(f"\n=== GATE 2  bilabial closure (k={K}) ===")
print(f"  min anchored aperture = {aperture.min():.2f}  (<=0 => lips seal)")
print(f"  5 tightest frames (frame @ time s, aperture):")
for fr in order[:5]:
    print(f"    f{fr:3d} @ {fr/FR:.2f}s  aperture={aperture[fr]:+.2f}"
          + ("  SEALED" if aperture[fr] <= 0.3 else ""))
seals = int(np.sum(aperture <= 0.3))
print(f"  frames reaching seal (aperture<=0.3): {seals}  ({100*seals/N:.0f}% of utterance)")

# ===========================================================================
# GATE 4 : coronal target -- /t,d,n/ in "don't/drink/it" raise TT toward ridge
# ===========================================================================
TTy = REST["TT"][1] + D[:,col["TT_y"]]*K*REL["TT_y"]
TTx_k = REST["TT"][0] + D[:,col["TT_x"]]*K*REL["TT_x"]
dist = np.hypot(TTx_k-ALVEOLAR[0], TTy-ALVEOLAR[1])
hi = np.argsort(-TTy)[:6]                    # highest tongue-tip frames
close = np.argsort(dist)[:6]                 # closest approaches to ridge
print(f"\n=== GATE 4  coronal target (alveolar ridge {ALVEOLAR}) ===")
print(f"  TT_y range: {TTy.min():.1f}..{TTy.max():.1f} ;  TT->ridge dist min={dist.min():.1f}")
print(f"  highest TT_y frames:   " + ", ".join(f"f{f}@{f/FR:.2f}s" for f in sorted(hi)))
print(f"  closest-to-ridge frames:" + ", ".join(f"f{f}@{f/FR:.2f}s(d={dist[f]:.1f})" for f in sorted(close)))
# coronals cluster in "don't drink it" ~ first ~1.1s (frames < ~55)
early = [f for f in close if f < 60]
print(f"  closest approaches falling in early coronal region (<1.2s): {sorted(early)}")

# ===========================================================================
# DRAWING (shared geometry for matplotlib + JS)
# ===========================================================================
def lip_curves(ux,uy,lx,ly, w=3.4, T=2.6, seg=16):
    """Return (upper_poly, lower_poly) as np arrays. Lens crescents that share
    back/front corners -> one connected mouth; opening = uy-ly, seals at 0."""
    cx=(ux+lx)/2; xb,xf = cx-w, cx+w; mid=(uy+ly)/2
    uyi=max(uy,mid); lyi=min(ly,mid)           # inner edges can't cross (seal clamp)
    def quad(P0,Pc,P1):
        t=np.linspace(0,1,seg)[:,None]
        return (1-t)**2*np.array(P0)+2*(1-t)*t*np.array(Pc)+t**2*np.array(P1)
    up = np.vstack([quad((xb,mid),(cx,uyi),(xf,mid)),
                    quad((xf,mid),(cx,uyi+T),(xb,mid))])
    lo = np.vstack([quad((xb,mid),(cx,lyi),(xf,mid)),
                    quad((xf,mid),(cx,lyi-T),(xb,mid))])
    return up, lo

def tongue_body(f):
    surf = catmull(tongue_ctrl(f))
    tt=np.array(f["TT"]); tb=np.array(f["TB"]); td=np.array(f["TD"])
    root=(td[0]-15.0, td[1]-11.0)
    lower = catmull([[root[0],root[1]-6],[td[0]-2,td[1]-11],[tb[0],tb[1]-9],[tt[0],tt[1]-7]])
    body = np.vstack([surf, lower[::-1]])       # smooth underside, no sharp vertex
    return surf, body

def draw_mpl(ax, f):
    ax.clear(); ax.set_facecolor("#12161c")
    P=np.array(PALATE); ax.plot(P[:,0],P[:,1],color="#8b949e",lw=3)
    Fl=np.array(FLOOR); ax.plot(Fl[:,0],Fl[:,1],color="#2f343b",lw=2)
    # teeth + alveolar ridge (labeled)
    T=np.array(UPPER_TEETH); ax.plot(T[:,0],T[:,1],color="#e6edf3",lw=4)
    ax.annotate("upper teeth",(50,-6),textcoords="offset points",xytext=(4,-2),color="#e6edf3",fontsize=8)
    ax.plot(*ALVEOLAR,'s',color="#f0a35e",ms=6)
    ax.annotate("alveolar ridge",ALVEOLAR,textcoords="offset points",xytext=(-72,4),color="#f0a35e",fontsize=8)
    # tongue
    surf, body = tongue_body(f)
    ax.fill(body[:,0],body[:,1],color="#e06c75",alpha=0.35)
    ax.plot(surf[:,0],surf[:,1],color="#e06c75",lw=4)
    # lips (single data-driven mouth)
    up,lo = lip_curves(*f["UL"],*f["LL"])
    ax.fill(up[:,0],up[:,1],color="#58a6ff",alpha=0.9)
    ax.fill(lo[:,0],lo[:,1],color="#4a90d9",alpha=0.9)
    # sensor dots
    cmap={"TD":"#e06c75","TB":"#e06c75","TT":"#e06c75","LI":"#e3b341","UL":"#58a6ff","LL":"#58a6ff"}
    for s in REST:
        ax.plot(*f[s],'o',color=cmap[s],ms=5)
        ax.annotate(s,f[s],textcoords="offset points",xytext=(5,4),color="#c9d1d9",fontsize=8)
    ax.set_xlim(-14,64); ax.set_ylim(-34,22); ax.set_aspect("equal")
    ax.text(54,-32,"front →",color="#6e7681"); ax.text(-12,-32,"← pharynx",color="#6e7681")
    ax.tick_params(colors="#6e7681")

# ---- static frame 80 -------------------------------------------------------
fig,ax=plt.subplots(figsize=(7.2,5.6)); fig.set_facecolor("#0d1117")
draw_mpl(ax, anchor(D[FRAME], K)); ax.set_title(f"frame {FRAME}  (k={K})",color="#c9d1d9")
plt.tight_layout(); plt.savefig("outputs/midsagittal_frame80.png",dpi=110); plt.close(fig)

# ---- bilabial closure frame ------------------------------------------------
bf=int(order[0])
fig,ax=plt.subplots(figsize=(7.2,5.6)); fig.set_facecolor("#0d1117")
draw_mpl(ax, anchor(D[bf], K)); ax.set_title(f"bilabial closure  frame {bf} @ {bf/FR:.2f}s  aperture={aperture[bf]:+.2f}",color="#c9d1d9")
plt.tight_layout(); plt.savefig("outputs/bilabial_closure.png",dpi=110); plt.close(fig)

# ---- animation GIF ---------------------------------------------------------
fig,ax=plt.subplots(figsize=(7.2,5.6)); fig.set_facecolor("#0d1117")
def upd(i): draw_mpl(ax, anchor(D[i], K)); ax.set_title(f"frame {i}/{N-1}  ({i/FR:.2f}s)  k={K}",color="#c9d1d9")
anim=FuncAnimation(fig, upd, frames=range(0,N), interval=20)
anim.save("outputs/midsagittal_anim.gif", writer=PillowWriter(fps=50)); plt.close(fig)
print("\nwrote outputs/midsagittal_frame80.png, outputs/bilabial_closure.png, outputs/midsagittal_anim.gif")

# ===========================================================================
# HTML (animated, all frames anchored with chosen K)
# ===========================================================================
frames=[anchor(D[i], K) for i in range(N)]
DATA={"K":K,"N":N,"fr":FR,"frames":frames,"palate":PALATE,"teeth":UPPER_TEETH,
      "alveolar":ALVEOLAR,"floor":FLOOR,"orderPct":round(order_pct,1),
      "apMin":round(float(aperture.min()),2),"apMax":round(float(aperture.max()),2)}
with open("midsagittal.html","w") as fh: fh.write(HTML.replace("/*__DATA__*/", json.dumps(DATA)))
print("wrote midsagittal.html (animated,", N, "frames, k="+str(K)+")")
