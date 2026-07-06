// Trajectory sources. The renderer consumes an ARTICULATION FRAME shape only:
//   { numFrames, frameRate, layoutAt(i) -> [[x,y]*6], backdrop, word, ipa,
//     segments, audioUrl }
// so a live source (record -> local invert() endpoint -> ema_to_layout) can be
// dropped in later behind the same interface with no renderer changes.

// Loads a pre-generated clip written by generate_data.py.
export class StoredClipSource {
  constructor(meta, dir) {
    this._meta = meta;
    this._dir = dir;
  }

  static async load(clipDir) {
    const meta = await fetch(`${clipDir}/layout.json`).then((r) => {
      if (!r.ok) throw new Error(`layout.json ${r.status}`);
      return r.json();
    });
    return new StoredClipSource(meta, clipDir);
  }

  get numFrames() { return this._meta.numFrames; }
  get frameRate() { return this._meta.frameRate; }
  get durationSec() { return this._meta.durationSec; }
  get word() { return this._meta.word; }
  get ipa() { return this._meta.ipa; }
  get segments() { return this._meta.segments; }
  get segmentsApproximate() { return this._meta.segmentsApproximate; }
  get backdrop() { return this._meta.backdrop; }
  get articulators() { return this._meta.articulators; }
  get audioUrl() { return `${this._dir}/${this._meta.audio}`; }

  // (6,2) y-up layout coords for frame i; clamped to valid range.
  layoutAt(i) {
    const L = this._meta.layout;
    const k = Math.max(0, Math.min(L.length - 1, i | 0));
    return L[k];
  }

  // (6,2) coords at a FRACTIONAL frame index, linearly interpolated between the
  // two bracketing frames so playback is smooth above the 50 Hz sample rate.
  layoutAtFrac(f) {
    const L = this._meta.layout;
    const last = L.length - 1;
    if (f <= 0) return L[0];
    if (f >= last) return L[last];
    const i = Math.floor(f), t = f - i;
    const a = L[i], b = L[i + 1];
    return a.map(([ax, ay], j) => [ax + (b[j][0] - ax) * t, ay + (b[j][1] - ay) * t]);
  }

  // Convert a media time (seconds) to a fractional frame index.
  frameAtTime(t) { return t * this._meta.frameRate; }

  // Min/max of every articulator position across ALL frames, so the renderer
  // can frame the full motion range and never clip a moving point.
  get motionBounds() {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const frame of this._meta.layout) {
      for (const [x, y] of frame) {
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
    return { minX, maxX, minY, maxY };
  }
}

// Placeholder so the wiring for live capture already exists. Not used this pass.
// A real version would POST recorded audio to a local endpoint that calls the
// same invert() + ema_to_layout, then expose the identical interface above.
export class LiveInversionSource {
  constructor() { throw new Error("LiveInversionSource: backend not built yet"); }
}
