// Smooth-spline helpers shared by the backdrop and the filled tongue.
// Catmull-Rom -> cubic Bezier so curves have no polyline kinks.

// Trace an OPEN Catmull-Rom curve through `pts` onto a canvas path.
// `pts` is [[x,y], ...] already in screen pixels. Caller does begin/stroke.
export function catmullRomOpen(ctx, pts, tension = 0.5, moveTo = true) {
  if (pts.length < 2) return;
  if (moveTo) ctx.moveTo(pts[0][0], pts[0][1]);
  const n = pts.length;
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[i === 0 ? 0 : i - 1];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[i + 2 < n ? i + 2 : n - 1];
    const c1x = p1[0] + ((p2[0] - p0[0]) / 6) * tension * 2;
    const c1y = p1[1] + ((p2[1] - p0[1]) / 6) * tension * 2;
    const c2x = p2[0] - ((p3[0] - p1[0]) / 6) * tension * 2;
    const c2y = p2[1] - ((p3[1] - p1[1]) / 6) * tension * 2;
    ctx.bezierCurveTo(c1x, c1y, c2x, c2y, p2[0], p2[1]);
  }
}

// Trace a CLOSED Catmull-Rom loop through `pts` (screen pixels) — the tongue
// outline. Wraps neighbor indices so the join is smooth all the way around.
export function catmullRomClosed(ctx, pts, tension = 0.5) {
  const n = pts.length;
  if (n < 3) return;
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const p3 = pts[(i + 2) % n];
    const c1x = p1[0] + ((p2[0] - p0[0]) / 6) * tension * 2;
    const c1y = p1[1] + ((p2[1] - p0[1]) / 6) * tension * 2;
    const c2x = p2[0] - ((p3[0] - p1[0]) / 6) * tension * 2;
    const c2y = p2[1] - ((p3[1] - p1[1]) / 6) * tension * 2;
    ctx.bezierCurveTo(c1x, c1y, c2x, c2y, p2[0], p2[1]);
  }
  ctx.closePath();
}
