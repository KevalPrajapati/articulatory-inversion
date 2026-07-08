// Renders one articulation frame: static vocal-tract outline + a filled smooth
// tongue, filled lips, and a jaw line. EVERYTHING is drawn through ONE shared
// transform `_p` (scale + offset + y-flip) so the tract, tongue, lips and jaw
// register in the same frame. Input coords are y-up LAYOUT units (same space as
// visualize.py's ANATOMICAL_ANCHORS and _BACKDROP_CURVES).

import { catmullRomOpen, catmullRomClosed } from "./geom.js";

// Articulator indices inside a layout frame (matches EMA_ARTICULATORS order).
const TD = 0, TB = 1, TT = 2, LI = 3, UL = 4, LL = 5;

// The tongue underside is built RELATIVE to the moving top surface (TT,TB,TD)
// so the shape keeps a real body in every posture — a fixed underside collapses
// to a sliver when the tip drops low (e.g. "education"). Each underside point
// sits THICK below its surface point, but never below FLOOR (rests on the floor
// of the mouth). The root drops behind the dorsum into the lower pharynx.
const TONGUE_THICK = 0.95;   // min vertical thickness under the surface
const TONGUE_FLOOR = -1.90;  // lowest the underside/base may reach
const ROOT_FLOOR = -1.15;    // lowest the tongue root may reach
const ROOT_BACK = 0.28;      // how far behind the dorsum the root sits

// Fixed extent used ONLY to frame the viewBox (not to build the shape).
const TONGUE_BASE_FRAME = [[-3.0, ROOT_FLOOR], [-1.4, TONGUE_FLOOR], [0.2, TONGUE_FLOOR]];

// The lips' raw ema_to_layout motion is gain-equalized and overshoots (the
// upper lip flies well above the palate, per visualize.py's own comment). For a
// readable mouth we damp their displacement around the anchor so they stay at
// the mouth opening while still tracking the direction/relative size of motion.
const LIP_DAMP = 0.3;
const JAW_DAMP = 0.55;

export class Scene {
  constructor(canvas, backdrop) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.backdrop = backdrop;
    this.anchors = backdrop.anchors;
    this._computeViewBox();
  }

  // Frame the drawing from the STATIC tract geometry (backdrop curves, ridge,
  // anchors, tongue base) — NOT the raw motion extremes, which overshoot and
  // would shrink/offset the mouth. Damped moving parts stay inside this frame.
  _computeViewBox() {
    const b = this.backdrop;
    const pts = [];
    for (const c of Object.values(b.curves)) pts.push(...c);
    pts.push(...b.alveolarRidge, ...b.anchors, ...TONGUE_BASE_FRAME);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of pts) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
    // A little extra headroom for tongue swings that exceed the anchors.
    const padX = (maxX - minX) * 0.09, padY = (maxY - minY) * 0.11;
    this.vb = { minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY };
  }

  // Fit the viewBox into the canvas backing store (device pixels), y flipped.
  resize() {
    const dpr = window.devicePixelRatio || 1;
    const cssW = this.canvas.clientWidth, cssH = this.canvas.clientHeight;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
    const vbW = this.vb.maxX - this.vb.minX, vbH = this.vb.maxY - this.vb.minY;
    const s = Math.min(this.canvas.width / vbW, this.canvas.height / vbH) * 0.94;
    this.scale = s;
    this.ox = (this.canvas.width - vbW * s) / 2;
    this.oy = (this.canvas.height - vbH * s) / 2;
  }

  // THE shared transform: y-up layout -> screen pixels (y grows down).
  _p([x, y]) {
    return [this.ox + (x - this.vb.minX) * this.scale,
            this.oy + (this.vb.maxY - y) * this.scale];
  }
  _pts(arr) { return arr.map((p) => this._p(p)); }

  // Damped moving-point position, in layout coords, around its anchor.
  _damped(frame, idx, k) {
    const a = this.anchors[idx], p = frame[idx];
    return [a[0] + (p[0] - a[0]) * k, a[1] + (p[1] - a[1]) * k];
  }

  clear() {
    const { ctx, canvas } = this;
    const g = ctx.createLinearGradient(0, 0, 0, canvas.height);
    g.addColorStop(0, "#fbfcfe");
    g.addColorStop(1, "#eef1f6");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  _stroke(screenPts, color, w, closed = false) {
    const { ctx } = this;
    ctx.beginPath();
    if (closed) catmullRomClosed(ctx, screenPts);
    else catmullRomOpen(ctx, screenPts);
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();
  }

  // Fill a smooth closed region from layout control points.
  _fill(layoutPts, style, { shadow = null } = {}) {
    const { ctx } = this;
    ctx.save();
    ctx.beginPath();
    catmullRomClosed(ctx, this._pts(layoutPts), 0.5);
    ctx.fillStyle = style;
    if (shadow) { ctx.shadowColor = shadow.color; ctx.shadowBlur = shadow.blur; ctx.shadowOffsetY = shadow.dy || 0; }
    ctx.fill();
    ctx.restore();
  }

  // Anatomical, filled mid-sagittal tract (MRI-style soft tissue regions):
  // warm-grey head, a pale carved airway, and a soft pink palate/pharynx lining
  // — the tongue nests inside. Speaker faces right.
  drawAnatomy(frame) {
    const { ctx } = this;
    const b = this.backdrop;
    const sw = this.scale / 340;

    // 1) Head/soft-tissue mass (outer silhouette), warm grey with a soft edge.
    const head = [...b.head.front, ...b.head.chin, ...b.head.back];
    const [hx0, hy0] = this._p([0, 2.8]);
    const [hx1, hy1] = this._p([0, -2.8]);
    const hg = ctx.createLinearGradient(hx0, hy0, hx1, hy1);
    hg.addColorStop(0, "#e7e1db");
    hg.addColorStop(1, "#dcd4cd");
    this._fill(head, hg, { shadow: { color: "rgba(90,80,70,0.10)", blur: 18 * sw } });

    // 2) Carved oral + pharyngeal airway (palate -> back wall -> floor -> teeth),
    //    a pale near-white pocket inside the tissue.
    const jawRev = [...b.curves.jaw].reverse();
    const teethRev = [...b.curves.upper_teeth].reverse();
    const cavity = [...b.curves.hard_palate, ...b.curves.pharynx, ...jawRev, ...teethRev];
    this._fill(cavity, "#f6f0ed");

    // 3) Soft pink mucosa lining the palate, pharyngeal wall and floor — thick,
    //    semi-transparent strokes so they read as filled tissue, not lines.
    ctx.save();
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    const line = (pts, color, w) => {
      ctx.beginPath(); catmullRomOpen(ctx, this._pts(pts));
      ctx.strokeStyle = color; ctx.lineWidth = w; ctx.stroke();
    };
    line(b.curves.hard_palate, "rgba(226,178,180,0.85)", 26 * sw);   // palate roof
    line(b.curves.pharynx, "rgba(226,178,180,0.7)", 22 * sw);        // back wall
    line(b.curves.jaw, "rgba(224,182,176,0.6)", 22 * sw);            // floor
    // Alveolar ridge: a slightly deeper pink landmark (the /t d/ tip target).
    line(b.alveolarRidge, "rgba(198,140,140,0.9)", 9 * sw);
    ctx.restore();

    // 4) Pharyngeal wall marker: thin darker line down the back, like the ref.
    this._stroke(this._pts(b.curves.pharynx), "rgba(150,100,90,0.55)", 2.4 * sw);
  }

  // Closed tongue outline (layout coords): top surface front->back, then the
  // relative underside back->front, so the body thickness is always preserved.
  _tongueLoop(frame) {
    const tt = frame[TT], tb = frame[TB], td = frame[TD];
    const under = (y) => Math.max(y - TONGUE_THICK, TONGUE_FLOOR);
    const root = [td[0] - ROOT_BACK, Math.max(td[1] - 1.1, ROOT_FLOOR)];
    const baseMid = [tb[0], under(tb[1])];
    const baseFront = [tt[0] - 0.12, under(tt[1])];
    return [tt, tb, td, root, baseMid, baseFront];
  }

  // ---- filled smooth tongue (the focal element) --------------------------
  drawTongue(frame) {
    const { ctx } = this;
    const sw = this.scale / 340;
    // Top surface front->back (tip, body, dorsum) + relative underside: a closed
    // loop. Tip is at +x (front/right); dorsum at -x (back/left).
    const loop = this._pts(this._tongueLoop(frame));

    ctx.save();
    ctx.beginPath();
    catmullRomClosed(ctx, loop, 0.5);
    const ys = loop.map((p) => p[1]);
    // Muted dusty-rose mass, like the anatomical reference.
    const g = ctx.createLinearGradient(0, Math.min(...ys), 0, Math.max(...ys));
    g.addColorStop(0, "#dda199");
    g.addColorStop(0.5, "#d08a80");
    g.addColorStop(1, "#c17a70");
    ctx.fillStyle = g;
    ctx.shadowColor = "rgba(120,70,60,0.16)";
    ctx.shadowBlur = 16 * sw;
    ctx.shadowOffsetY = 3 * sw;
    ctx.fill();

    // Soft edge (low-contrast, anatomical) rather than a hard outline.
    ctx.shadowColor = "transparent";
    ctx.strokeStyle = "rgba(165,105,95,0.55)";
    ctx.lineWidth = 1.6 * sw;
    ctx.lineJoin = "round";
    ctx.stroke();

    // Faint sheen along the upper (moving) surface for a moist highlight.
    const surf = this._pts([frame[TT], frame[TB], frame[TD]]);
    ctx.beginPath();
    catmullRomOpen(ctx, surf);
    ctx.strokeStyle = "rgba(255,235,228,0.4)";
    ctx.lineWidth = 3 * sw;
    ctx.lineCap = "round";
    ctx.stroke();
    ctx.restore();
  }

  // ---- filled lips (damped) at the mouth opening, front-right -------------
  drawLips(frame) {
    const { ctx } = this;
    const rest = this.backdrop.lipRest;
    const lip = (layoutPos, dims, color) => {
      const [cx, cy] = this._p(layoutPos);
      ctx.beginPath();
      ctx.ellipse(cx, cy, (dims.width / 2) * 0.72 * this.scale,
                  (dims.height / 2) * 0.82 * this.scale, 0, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.shadowColor = "rgba(120,70,60,0.14)";
      ctx.shadowBlur = 8 * (this.scale / 340);
      ctx.fill();
      ctx.shadowColor = "transparent";
      ctx.strokeStyle = "rgba(165,105,95,0.5)";
      ctx.lineWidth = 1.4 * (this.scale / 340);
      ctx.stroke();
    };
    ctx.save();
    lip(this._damped(frame, UL, LIP_DAMP), rest.upper, "#d99a92");
    lip(this._damped(frame, LL, LIP_DAMP), rest.lower, "#cf8b81");
    ctx.restore();
  }

  // ---- jaw / lower-face line tracking LI (jaw), damped -------------------
  drawJaw(frame) {
    const anchor = this.anchors[LI];
    const dx = (frame[LI][0] - anchor[0]) * JAW_DAMP;
    const dy = (frame[LI][1] - anchor[1]) * JAW_DAMP;
    const jawLayout = this.backdrop.curves.jaw.map(([x, y]) => [x + dx, y + dy]);
    this._stroke(this._pts(jawLayout), "rgba(180,150,140,0.30)", 5 * (this.scale / 340));
  }

  // Optional overlay to verify registration/orientation of every point.
  _drawDebug(frame) {
    const { ctx } = this;
    const names = ["TD", "TB", "TT", "LI", "UL", "LL"];
    const positions = [
      frame[TD], frame[TB], frame[TT], frame[LI],
      this._damped(frame, UL, LIP_DAMP), this._damped(frame, LL, LIP_DAMP),
    ];
    ctx.save();
    ctx.font = `${14 * (this.scale / 340)}px sans-serif`;
    positions.forEach((p, i) => {
      const [x, y] = this._p(p);
      ctx.beginPath();
      ctx.arc(x, y, 5 * (this.scale / 340), 0, Math.PI * 2);
      ctx.fillStyle = "#1b6fb3";
      ctx.fill();
      ctx.fillStyle = "#0b3a5e";
      ctx.fillText(names[i], x + 8 * (this.scale / 340), y - 6 * (this.scale / 340));
    });
    // Ridge target ring.
    const [rx, ry] = this._p(this.backdrop.ridgeTarget);
    ctx.beginPath();
    ctx.arc(rx, ry, 9 * (this.scale / 340), 0, Math.PI * 2);
    ctx.strokeStyle = "#c0392b";
    ctx.lineWidth = 2.5 * (this.scale / 340);
    ctx.stroke();
    ctx.fillStyle = "#c0392b";
    ctx.fillText("ridge", rx + 11 * (this.scale / 340), ry + 4 * (this.scale / 340));
    ctx.restore();
  }

  renderFrame(frame, { debug = false } = {}) {
    this.clear();
    this.drawBackdrop(frame);
    this.drawJaw(frame);
    this.drawTongue(frame);
    this.drawLips(frame);
    if (debug) this._drawDebug(frame);
  }
}
