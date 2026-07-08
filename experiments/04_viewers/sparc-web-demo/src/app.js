// Bootstrap + playback. Steps (a)-(c): static still, smooth animation, and now
// audio sync + phoneme caption. The <audio> element is the clock: while playing
// we read audio.currentTime and render the interpolated articulation frame, so
// mouth and sound stay locked. Scrub seeks the audio; the caption ticks along.

import { StoredClipSource } from "./dataSource.js";
import { Scene } from "./scene.js";

const CLIPS = [
  { id: "tea", dir: "./data/tea", label: "tea" },
  { id: "education", dir: "./data/education", label: "education" },
  { id: "perfect_education", dir: "./data/perfect_education", label: "education (2)" },
];

const $ = (id) => document.getElementById(id);
const canvas = $("c");
const statusEl = $("status"), wordEl = $("word"), clipsEl = $("clips");
const playBtn = $("play"), scrub = $("scrub"), timeEl = $("time");
const captionEl = $("caption"), capnoteEl = $("capnote"), trackEl = $("track");

const params = new URLSearchParams(location.search);
const DEBUG = params.has("debug");
// Static-capture hooks for screenshots: ?frame=N (fractional ok) or ?t=seconds.
const FIXED_FRAME = params.has("frame") ? parseFloat(params.get("frame")) : undefined;

// The audio element is the master clock during playback.
const audio = new Audio();
audio.preload = "auto";

let scene = null;
let source = null;
let rafId = 0;
let segEls = [];
let cursorEl = null;

async function loadClip(clip) {
  stop();
  statusEl.textContent = `Loading ${clip.label}…`;
  source = await StoredClipSource.load(clip.dir);
  scene = new Scene(canvas, source.backdrop);
  audio.src = source.audioUrl;
  audio.currentTime = 0;
  wordEl.innerHTML = `<b>${source.word}</b> ${source.ipa ? source.ipa : ""}`;
  for (const b of clipsEl.children) b.classList.toggle("active", b.dataset.id === clip.id);

  buildCaption();

  // Optional static capture for screenshots (no autoplay).
  if (FIXED_FRAME !== undefined) audio.currentTime = FIXED_FRAME / source.frameRate;
  else if (params.has("t")) audio.currentTime = parseFloat(params.get("t"));

  render();
  syncUI();
  const approx = source.segmentsApproximate ? " · phoneme spans approximate" : "";
  statusEl.textContent =
    `${source.numFrames} frames @ ${source.frameRate} Hz · ${source.durationSec.toFixed(2)}s${approx}`;
}

function currentTime() { return audio.currentTime || 0; }

function render() {
  if (!scene || !source) return;
  scene.resize();
  const frame = source.layoutAtFrac(currentTime() * source.frameRate);
  scene.renderFrame(frame, { debug: DEBUG });
}

function syncUI() {
  if (!source) return;
  const t = currentTime(), dur = source.durationSec;
  scrub.value = String(Math.round((t / dur) * 1000) || 0);
  timeEl.textContent = `${t.toFixed(2)} / ${dur.toFixed(2)}s`;
  playBtn.textContent = audio.paused ? "▶" : "❚❚";
  updateCaption(t);
}

// ---- caption strip ------------------------------------------------------
function buildCaption() {
  trackEl.innerHTML = "";
  segEls = [];
  cursorEl = null;
  const segs = source.segments;
  if (!segs || !segs.length) {
    captionEl.classList.add("empty");
    return;
  }
  captionEl.classList.remove("empty");
  capnoteEl.textContent = source.segmentsApproximate
    ? "Phoneme timing (approximate)" : "Phoneme timing";
  const dur = source.durationSec;
  for (const s of segs) {
    const el = document.createElement("div");
    el.className = "seg";
    el.style.flex = `${Math.max(0.001, (s.end - s.start) / dur)} 0 0`;
    el.textContent = s.label;
    el.title = s.ipa ? `/${s.ipa}/` : s.label;
    trackEl.appendChild(el);
    segEls.push({ el, start: s.start, end: s.end });
  }
  cursorEl = document.createElement("div");
  cursorEl.className = "cursor";
  trackEl.appendChild(cursorEl);
}

function updateCaption(t) {
  if (!segEls.length) return;
  for (const { el, start, end } of segEls)
    el.classList.toggle("active", t >= start && t < end);
  if (cursorEl) cursorEl.style.left = `${(t / source.durationSec) * 100}%`;
}

// ---- playback loop (audio-driven) --------------------------------------
function loop() {
  render();
  syncUI();
  if (!audio.paused && !audio.ended) rafId = requestAnimationFrame(loop);
}

function play() {
  if (!source) return;
  if (audio.ended || audio.currentTime >= source.durationSec - 1e-3) audio.currentTime = 0;
  audio.play().then(() => {
    playBtn.textContent = "❚❚";
    cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(loop);
  }).catch((e) => {
    statusEl.textContent = `Audio blocked (${e.name}); animating without sound.`;
    // Fallback: still animate even if autoplay/audio is unavailable.
    fallbackAnimate();
  });
}

function stop() {
  audio.pause();
  cancelAnimationFrame(rafId);
  playBtn.textContent = "▶";
}

// Clock fallback if the browser refuses to play audio (rare; e.g. headless).
function fallbackAnimate() {
  const start = performance.now() - currentTime() * 1000;
  const step = (now) => {
    const t = (now - start) / 1000;
    audio.currentTime = Math.min(t, source.durationSec);
    render();
    syncUI();
    if (t < source.durationSec) rafId = requestAnimationFrame(step);
    else stop();
  };
  rafId = requestAnimationFrame(step);
}

audio.addEventListener("ended", stop);

playBtn.onclick = () => (audio.paused ? play() : stop());
scrub.oninput = () => {
  if (!source) return;
  stop();
  audio.currentTime = (scrub.value / 1000) * source.durationSec;
  render();
  syncUI();
};

function buildClipButtons() {
  for (const clip of CLIPS) {
    const b = document.createElement("button");
    b.textContent = clip.label;
    b.dataset.id = clip.id;
    b.onclick = () => loadClip(clip);
    clipsEl.appendChild(b);
  }
}

window.addEventListener("resize", render);
buildClipButtons();
const initial = CLIPS.find((c) => c.id === params.get("clip")) || CLIPS[0];
loadClip(initial).catch((e) => {
  statusEl.textContent = `Error: ${e.message}`;
  console.error(e);
});
