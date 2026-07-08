(async () => {
  const DATA_URL = "education_american_target.json";
  const X0 = 520;
  const Y0 = 350;
  const SX = 132;
  const SY = 82;
  const RAIL_WIDTH = 748;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const C = {
    TD_X: 0,
    TD_Y: 1,
    TB_X: 2,
    TB_Y: 3,
    TT_X: 4,
    TT_Y: 5,
    LI_X: 6,
    LI_Y: 7,
    UL_X: 8,
    UL_Y: 9,
    LL_X: 10,
    LL_Y: 11,
  };

  const tongue = document.getElementById("tongue");
  const tongueHighlight = document.getElementById("tongueHighlight");
  const jawGroup = document.getElementById("jawGroup");
  const upperLip = document.getElementById("upperLip");
  const lowerLip = document.getElementById("lowerLip");
  const airflow = document.getElementById("airflow");
  const nasalFlow = document.getElementById("nasalFlow");
  const burst = document.getElementById("burst");
  const contactPoint = document.getElementById("contactPoint");
  const velarContact = document.getElementById("velarContact");
  const railDot = document.getElementById("railDot");
  const tipMarker = document.getElementById("tipMarker");
  const tipTrail = document.getElementById("tipTrail");
  const play = document.getElementById("play");
  const scrub = document.getElementById("scrub");
  const timeReadout = document.getElementById("time");
  const phaseReadout = document.getElementById("phase");
  const caption = document.getElementById("caption");
  const status = document.getElementById("status");
  const ticks = document.getElementById("ticks");

  let target;
  let duration = 0;
  let frameRate = 60;
  let time = 0;
  let playing = false;
  let last = null;
  let trail = [];

  function showStatus(title, body) {
    status.innerHTML = `<strong>${title}</strong>${body}`;
    status.style.display = "block";
  }

  async function loadTarget() {
    if (location.protocol === "file:") {
      showStatus(
        "Open through the local server",
        'This version is data-driven and loads <code>education_american_target.json</code>. Run <code>python3 serve_viewer.py</code>, then open <code>http://127.0.0.1:8765/education_american_sample.html</code>.'
      );
      throw new Error("Cannot load JSON from file://.");
    }

    const response = await fetch(DATA_URL, { cache: "no-store" });
    if (!response.ok) {
      showStatus("Could not load target data", `Request failed with HTTP ${response.status}.`);
      throw new Error(`Failed to load ${DATA_URL}: ${response.status}`);
    }
    return response.json();
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function mix(a, b, f) {
    return a + (b - a) * f;
  }

  function pointFromFrame(frame, xIndex, yIndex) {
    return [X0 + frame[xIndex] * SX, Y0 - frame[yIndex] * SY];
  }

  function lerpPoint(a, b, f) {
    return [mix(a[0], b[0], f), mix(a[1], b[1], f)];
  }

  function frameAt(t) {
    const frames = target.frames;
    const idx = clamp(t * frameRate, 0, frames.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.min(frames.length - 1, lo + 1);
    const f = idx - lo;
    if (lo === hi) return frames[lo];
    return frames[lo].map((value, i) => mix(value, frames[hi][i], f));
  }

  function segmentAt(t) {
    return (
      target.segments.find((segment) => t >= segment.start && t < segment.end) ||
      target.segments[target.segments.length - 1]
    );
  }

  function effectAt(t, name) {
    let value = 0;
    for (const segment of target.segments) {
      const amount = segment.effects?.[name] || 0;
      if (!amount || t < segment.start || t > segment.end) continue;
      const fade = Math.min(0.12, (segment.end - segment.start) / 2);
      const inFade = clamp((t - segment.start) / fade, 0, 1);
      const outFade = clamp((segment.end - t) / fade, 0, 1);
      value = Math.max(value, amount * Math.min(inFade, outFade));
    }
    return value;
  }

  function tonguePath(shape) {
    const { tip, blade, body, dorsum, root } = shape;
    const undersideTip = [tip[0] - 18, tip[1] + 33];
    const undersideBody = [body[0] - 4, body[1] + 80];
    const undersideRoot = [root[0] + 12, root[1] + 22];
    return [
      `M ${root[0]} ${root[1]}`,
      `C ${dorsum[0] - 48} ${dorsum[1] + 18}, ${dorsum[0] - 18} ${dorsum[1] - 18}, ${dorsum[0]} ${dorsum[1]}`,
      `C ${body[0] - 22} ${body[1] - 18}, ${blade[0] - 42} ${blade[1] - 12}, ${blade[0]} ${blade[1]}`,
      `C ${blade[0] + 38} ${blade[1] + 2}, ${tip[0] - 28} ${tip[1] - 14}, ${tip[0]} ${tip[1]}`,
      `C ${tip[0] - 7} ${tip[1] + 23}, ${tip[0] - 12} ${tip[1] + 29}, ${undersideTip[0]} ${undersideTip[1]}`,
      `C ${undersideBody[0] + 80} ${undersideBody[1] + 24}, ${undersideBody[0] - 66} ${undersideBody[1] + 30}, ${undersideRoot[0]} ${undersideRoot[1]}`,
      `C ${root[0] + 8} ${root[1] + 18}, ${root[0] - 8} ${root[1] + 10}, ${root[0]} ${root[1]}`,
      "Z",
    ].join(" ");
  }

  function highlightPath(shape) {
    const { tip, blade, body, dorsum, root } = shape;
    return `M ${root[0] + 46} ${root[1] - 22} C ${dorsum[0] + 8} ${dorsum[1] - 26}, ${body[0] - 18} ${body[1] - 28}, ${blade[0] + 20} ${blade[1] - 13} C ${tip[0] - 30} ${tip[1] - 22}, ${tip[0] - 12} ${tip[1] - 17}, ${tip[0] - 2} ${tip[1] - 7}`;
  }

  function setEllipse(el, cx, cy, rx, ry) {
    el.setAttribute("cx", cx.toFixed(1));
    el.setAttribute("cy", cy.toFixed(1));
    el.setAttribute("rx", rx.toFixed(1));
    el.setAttribute("ry", ry.toFixed(1));
  }

  function drawTicks() {
    ticks.replaceChildren();
    for (const tick of target.phonemeTicks) {
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("x", ((tick.time / duration) * RAIL_WIDTH).toFixed(1));
      text.setAttribute("y", "-14");
      text.textContent = tick.label;
      ticks.appendChild(text);
    }
  }

  function frameToShape(frame) {
    const dorsum = pointFromFrame(frame, C.TD_X, C.TD_Y);
    const body = pointFromFrame(frame, C.TB_X, C.TB_Y);
    const tip = pointFromFrame(frame, C.TT_X, C.TT_Y);
    const lowerIncisor = pointFromFrame(frame, C.LI_X, C.LI_Y);
    const upperLipPoint = pointFromFrame(frame, C.UL_X, C.UL_Y);
    const lowerLipPoint = pointFromFrame(frame, C.LL_X, C.LL_Y);
    return {
      dorsum,
      body,
      tip,
      blade: lerpPoint(body, tip, 0.6),
      root: [244, 395],
      lowerIncisor,
      upperLipPoint,
      lowerLipPoint,
    };
  }

  function render(t) {
    const frame = frameAt(t);
    const shape = frameToShape(frame);
    const segment = segmentAt(t);
    const lipOpening = Math.abs(shape.lowerLipPoint[1] - shape.upperLipPoint[1]);

    tongue.setAttribute("d", tonguePath(shape));
    tongueHighlight.setAttribute("d", highlightPath(shape));

    const jaw = clamp(shape.lowerIncisor[1] - 330, 2, 18);
    jawGroup.setAttribute("transform", `translate(0 ${jaw.toFixed(2)}) rotate(${(jaw * 0.14).toFixed(2)} 620 400)`);

    setEllipse(upperLip, shape.upperLipPoint[0], shape.upperLipPoint[1], 29 + lipOpening * 0.025, 12 + lipOpening * 0.012);
    setEllipse(lowerLip, shape.lowerLipPoint[0], shape.lowerLipPoint[1], 31 + lipOpening * 0.04, 13 + lipOpening * 0.018);

    const pulse = 0.74 + Math.sin(t * Math.PI * 8) * 0.16;
    airflow.style.opacity = String(clamp(effectAt(t, "airflow") * pulse, 0, 1));
    nasalFlow.style.opacity = String(clamp(effectAt(t, "nasal") * pulse, 0, 1));
    burst.style.opacity = String(clamp(effectAt(t, "burst") * (0.8 + Math.sin(t * Math.PI * 18) * 0.2), 0, 1));
    contactPoint.style.opacity = String(clamp(effectAt(t, "theta"), 0, 1));
    velarContact.style.opacity = String(clamp(effectAt(t, "velar"), 0, 1));

    railDot.setAttribute("cx", ((t / duration) * RAIL_WIDTH).toFixed(1));
    tipMarker.setAttribute("cx", shape.tip[0].toFixed(1));
    tipMarker.setAttribute("cy", shape.tip[1].toFixed(1));

    trail.push(shape.tip);
    if (trail.length > frameRate * 1.15) trail.shift();
    tipTrail.setAttribute(
      "d",
      trail.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ")
    );

    scrub.value = String(t / duration);
    timeReadout.textContent = `${t.toFixed(2)} s`;
    phaseReadout.textContent = segment.label;
    caption.innerHTML = segment.caption;
  }

  function tick(now) {
    if (last === null) last = now;
    const dt = (now - last) / 1000;
    last = now;
    if (playing) {
      time += dt;
      if (time > duration) {
        time = 0;
        trail = [];
      }
      render(time);
    }
    requestAnimationFrame(tick);
  }

  try {
    target = await loadTarget();
    frameRate = target.frameRate;
    duration = target.duration || (target.frames.length - 1) / frameRate;
    document.querySelector("h1").textContent = target.word;
    document.querySelector(".ipa").textContent = `${target.accent} target ${target.ipa}`;
    drawTicks();
    playing = !reduceMotion;
    play.textContent = playing ? "⏸" : "▶";
    render(0);
    requestAnimationFrame(tick);
  } catch (error) {
    console.error(error);
  }

  play.addEventListener("click", () => {
    if (!target) return;
    if (time >= duration) {
      time = 0;
      trail = [];
    }
    playing = !playing;
    play.textContent = playing ? "⏸" : "▶";
    last = null;
    render(time);
  });

  scrub.addEventListener("input", () => {
    if (!target) return;
    playing = false;
    play.textContent = "▶";
    time = Number(scrub.value) * duration;
    trail = [];
    render(time);
  });
})();
