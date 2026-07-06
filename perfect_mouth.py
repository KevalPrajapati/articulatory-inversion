"""Hand-authored midsagittal talking-mouth animation (NOT data-derived).

A clean phonetics-textbook style sagittal head, animated through "ta-ka-pa"
(tongue tip / tongue dorsum / lips). Poses are placed by hand and interpolated
with smoothstep easing.

  python perfect_mouth.py poses   -> outputs/poses_check.png
  python perfect_mouth.py gif     -> outputs/perfect_mouth.gif
"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------- smooth curves ---------------------------------------------------
def catmull(cps, seg=26, closed=False):
    cps = np.asarray(cps, float)
    if closed: cps = np.vstack([cps[-1], cps, cps[0], cps[1]])
    else:      cps = np.vstack([2*cps[0]-cps[1], cps, 2*cps[-1]-cps[-2]])
    out = []
    for i in range(1, len(cps)-2):
        p0,p1,p2,p3 = cps[i-1],cps[i],cps[i+1],cps[i+2]
        for t in np.linspace(0,1,seg,endpoint=False):
            out.append(0.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    if not closed: out.append(cps[-2])
    return np.array(out)

def ss(a,b,t): t=np.clip(t,0,1); return a+(b-a)*(t*t*(3-2*t))

# ---------- palette ---------------------------------------------------------
BG="#f3 ".strip(); BG="#f4efe6"; INK="#4a3b34"; SKIN="#f7e9d8"
TONGUE="#e08894"; TONGUE_E="#c25f6d"; TEETH="#ffffff"; LIP="#d07a7d"; PAL="#efd9c4"

# ---------- fixed anatomy (upper tract; jaw parts added per-frame) ----------
# box ~ [10,100] x [4,116]; face points right (+x = front)
# interior roof: uvula/velum -> hard palate -> alveolar ridge
ROOF = [[38,50],[40,57],[45,63],[54,66],[62,64],[68,60],[71,57]]
RIDGE = [71,57]
PHARYNX = [[38,50],[38,40],[40,30],[43,22]]      # back wall down to larynx
UP_TEETH = [[72,56],[73,49]]
UP_LIP = [85,55]

# ---------- poses (hand placed, new coord scale) ---------------------------
# jaw 0..1 ; tongue surface ys ; tip xy ; lip_gap (0 sealed) ; velar hump
POSES = {
 "rest": dict(jaw=.30, tipx=71, tipy=49, dors=49, body=47, blade=47, gap=5),
 "T":    dict(jaw=.34, tipx=72, tipy=56, dors=49, body=48, blade=53, gap=7),
 "A":    dict(jaw=.95, tipx=67, tipy=41, dors=41, body=39, blade=40, gap=13),
 "K":    dict(jaw=.44, tipx=64, tipy=44, dors=61, body=51, blade=45, gap=7),
 "P":    dict(jaw=.14, tipx=70, tipy=50, dors=49, body=47, blade=47, gap=0),
}
def lerp(pa,pb,t): return {k:ss(pa[k],pb[k],t) for k in pa}

# ---------- draw ------------------------------------------------------------
def draw(ax, p, cap=""):
    ax.clear(); ax.set_facecolor(BG)
    jd = 15*p["jaw"]                                   # jaw drop
    ulx0,uly0 = UP_LIP
    if "ul_dy" in p:
        # data-driven: upper & lower lip move INDEPENDENTLY (UL_y vs LL_y).
        # lets /f,v/ (lower lip alone rises) look different from /m,b,p/ (both meet).
        ulx = ulx0 + p.get("ul_dx", 0.0); uly = uly0 + p["ul_dy"]
        llx = ulx0 - 0.5 + p.get("ll_dx", 0.0); lly = (uly0 - 6.0) + p["ll_dy"]
    else:
        ulx, uly = ulx0, uly0
        llx, lly = ulx-0.5, uly - p["gap"] - jd*0.35   # legacy: aperture + jaw (ta-ka-pa demo)

    # ---- outer head silhouette (smooth closed curve) ----
    head = [[50,112],[66,108],[74,98],[77,86],        # crown, forehead, brow
            [77,76],[92,66],[86,62],[82,59],           # nose bridge/tip/nostril
            [ulx,uly+1.5],[ulx+1,uly-0.5],             # upper lip (out & corner)
            [llx+1,lly-0.5],[llx,lly-2.0],             # lower lip
            [80,30-jd],[70,22-jd],[57,20-jd],          # chin -> jawline
            [48,24],[45,10],[30,10],                   # throat -> neck front/back
            [16,40],[17,74],[30,100]]                  # back of head/skull -> crown
    H = catmull(head, seg=20, closed=True)
    ax.add_patch(plt.Polygon(H, closed=True, facecolor=SKIN, edgecolor=INK, lw=2.5, zorder=1))

    # ---- palate band (roof of mouth, thick soft stroke) ----
    roof = catmull(ROOF, seg=26)
    ax.plot(roof[:,0], roof[:,1], color=INK, lw=2.2, zorder=4)
    # pharynx back wall
    ph = catmull(PHARYNX, seg=16)
    ax.plot(ph[:,0], ph[:,1], color=INK, lw=2.2, zorder=4)
    ax.plot(*RIDGE,'o',ms=3.5,color=INK,zorder=5)      # alveolar ridge

    # ---- tongue (smooth filled body) ----
    root=[40,40-jd*0.4]
    surf=[root,[45,p["dors"]-5],[50,p["dors"]],[58,p["body"]],
          [65,p["blade"]],[p["tipx"],p["tipy"]]]
    surf=catmull(surf, seg=30)
    floor=32-jd*0.5
    under=catmull([[p["tipx"],p["tipy"]-1.5],[p["tipx"]-3,floor+3],
                   [55,floor],[46,floor+1],[40,floor+4],root], seg=22)
    body=np.vstack([surf,under])
    ax.add_patch(plt.Polygon(body, closed=True, facecolor=TONGUE, edgecolor=TONGUE_E, lw=2, zorder=3))

    # ---- teeth ----
    ax.plot([UP_TEETH[0][0],UP_TEETH[1][0]],[UP_TEETH[0][1],UP_TEETH[1][1]],
            color=TEETH, lw=5, zorder=6, solid_capstyle="round")
    ax.plot([72.5,73],[lly+7,lly+2], color=TEETH, lw=5, zorder=6, solid_capstyle="round")  # lower teeth

    # ---- lips (integrated, seal when gap->0) ----
    ax.add_patch(plt.Circle((ulx+0.5, uly+0.5), 2.4, color=LIP, zorder=7, ec=INK, lw=1))
    ax.add_patch(plt.Circle((llx+0.5, lly-0.5), 2.6, color=LIP, zorder=7, ec=INK, lw=1))

    ax.set_xlim(10,100); ax.set_ylim(4,116); ax.set_aspect("equal"); ax.axis("off")
    if cap:
        ax.text(60, 8, cap, ha="center", color=INK, fontsize=30, fontweight="bold",
                family="DejaVu Sans")

# ---------- outputs ---------------------------------------------------------
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "poses"
    if mode=="poses":
        keys=["rest","T","A","K","P"]
        fig,axs=plt.subplots(1,5,figsize=(20,5.5)); fig.set_facecolor(BG)
        for ax,k in zip(axs,keys): draw(ax,POSES[k],k)
        plt.tight_layout(); plt.savefig("outputs/poses_check.png",dpi=90,facecolor=BG)
        print("wrote outputs/poses_check.png")
    else:
        KF=[(0.0,"rest",""),(0.22,"T","ta"),(0.42,"A","ta"),(0.70,"K","ka"),
            (0.90,"A","ka"),(1.20,"P","pa"),(1.40,"A","pa"),(1.75,"rest","")]
        fps=30; N=int(KF[-1][0]*fps)
        fig,ax=plt.subplots(figsize=(6,7)); fig.set_facecolor(BG)
        def fr(i):
            t=i/fps
            for j in range(len(KF)-1):
                t0,k0,_=KF[j]; t1,k1,cap=KF[j+1]
                if t0<=t<=t1:
                    u=(t-t0)/(t1-t0); draw(ax,lerp(POSES[k0],POSES[k1],u),cap if 0.25<u<0.95 else "")
                    return
        anim=FuncAnimation(fig, fr, frames=N, interval=1000/fps)
        anim.save("outputs/perfect_mouth.gif", writer=PillowWriter(fps=fps), dpi=80)
        print("wrote outputs/perfect_mouth.gif")
