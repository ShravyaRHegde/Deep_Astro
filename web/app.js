let DASHBOARD = null;
let SELECTED_EVENT_ID = null;
let CURRENT_DAY = 70;
let PLAY_TIMER = null;
let LIVE_SIM_EVENT = null;
let CUSTOM_CSV_ROWS = null;
let TRIAGE_TIMER = null;
let TRIAGE_ALERTS = [];
let ACTIVE_STRESS_TYPE = "cadence_dropout";
let ACTIVE_BENCH_CAT = "All";
let ACTIVE_ABLATION_CLS = "SLSN";

const PREFERRED_ORDER = [
  "Kilonova_2",
  "Kilonova_3",
  "CaRT_3",
  "CaRT_1",
  "PISN_1",
  "PISN_3",
  "uLens-BSR_1",
  "SNII_1",
  "SNIb_2",
  "SNIa_1",
];

const POINTER_STATE = {
  targetX: window.innerWidth * 0.5,
  targetY: window.innerHeight * 0.35,
  x: window.innerWidth * 0.5,
  y: window.innerHeight * 0.35,
  normX: 0,
  normY: 0,
};

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = text;
  return el;
}

function formatDay(d) {
  return d >= 0 ? `Day +${d}` : `Day ${d}`;
}

/* --------------------------------------------------------------------------
   0A. Interactive Chart Tooltip
   -------------------------------------------------------------------------- */
function showTooltip(evt, title, rows) {
  const tip = document.getElementById("chart-tooltip");
  if (!tip) return;

  tip.innerHTML = `
    <div class="chart-tooltip-title">${title}</div>
    ${rows
      .map(
        ([k, v]) => `
        <div class="chart-tooltip-row">
          <span>${k}</span>
          <strong>${v}</strong>
        </div>`
      )
      .join("")}
  `;
  tip.classList.remove("hidden");

  const pad = 14;
  const rect = tip.getBoundingClientRect();
  let left = evt.clientX + pad;
  let top = evt.clientY - rect.height - pad;

  if (left + rect.width > window.innerWidth - 12) {
    left = evt.clientX - rect.width - pad;
  }
  if (top < 12) {
    top = evt.clientY + pad;
  }

  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, top)}px`;
}

function hideTooltip() {
  const tip = document.getElementById("chart-tooltip");
  if (tip) tip.classList.add("hidden");
}

function bindTooltip(el, getTitle, getRows) {
  el.classList.add("svg-interactive-point", "interactive-target");
  el.setAttribute("data-cursor", "Inspect");
  el.addEventListener("mouseenter", (e) => showTooltip(e, getTitle(), getRows()));
  el.addEventListener("mousemove", (e) => showTooltip(e, getTitle(), getRows()));
  el.addEventListener("mouseleave", hideTooltip);
}

/* --------------------------------------------------------------------------
   0B. Pointer Differentiation, Card Spotlights & Clickable Cursor Ring
   -------------------------------------------------------------------------- */
function initPointerEffects() {
  const ring = document.getElementById("cursor-ring");
  const ringLabel = ring ? ring.querySelector(".cursor-ring-label") : null;
  const root = document.documentElement;
  const isFinePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  const clickableSelector =
    "a, button, select, input[type='range'], .interactive-target, .figure-card, .step-box, .algo-mini-card, [data-clickable-row]";

  let activeSurfaces = new Set();

  document.addEventListener("pointermove", (e) => {
    POINTER_STATE.targetX = e.clientX;
    POINTER_STATE.targetY = e.clientY;
    POINTER_STATE.normX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
    POINTER_STATE.normY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;

    if (ring && isFinePointer) {
      ring.classList.add("visible");
      ring.style.transform = `translate3d(${e.clientX}px, ${e.clientY}px, 0) translate(-50%, -50%)`;

      const hitClickable = e.target && e.target.closest ? e.target.closest(clickableSelector) : null;
      if (hitClickable) {
        ring.classList.add("is-clickable");
        const labelText = hitClickable.getAttribute("data-cursor") || "";
        if (labelText && ringLabel) {
          ringLabel.textContent = labelText;
          ring.classList.add("has-label");
        } else {
          ring.classList.remove("has-label");
        }
      } else {
        ring.classList.remove("is-clickable", "has-label");
      }
    }

    // Card-level glass surface & border spotlight
    const path = e.composedPath ? e.composedPath() : [];
    const nextSurfaces = new Set();
    for (const node of path) {
      if (node instanceof Element && node.classList.contains("spotlight-surface")) {
        nextSurfaces.add(node);
        const rect = node.getBoundingClientRect();
        node.style.setProperty("--mx", `${e.clientX - rect.left}px`);
        node.style.setProperty("--my", `${e.clientY - rect.top}px`);
        node.style.setProperty("--spot-alpha", "1");
      }
    }

    for (const prev of activeSurfaces) {
      if (!nextSurfaces.has(prev)) {
        prev.style.setProperty("--spot-alpha", "0");
      }
    }
    activeSurfaces = nextSurfaces;
  });

  document.addEventListener("pointerdown", () => {
    if (ring) ring.classList.add("is-pressed");
  });

  document.addEventListener("pointerup", () => {
    if (ring) ring.classList.remove("is-pressed");
  });

  document.addEventListener("pointerleave", () => {
    if (ring) ring.classList.remove("visible", "is-clickable", "has-label");
    for (const prev of activeSurfaces) {
      prev.style.setProperty("--spot-alpha", "0");
    }
    activeSurfaces.clear();
  });

  function animateAmbient() {
    POINTER_STATE.x += (POINTER_STATE.targetX - POINTER_STATE.x) * 0.14;
    POINTER_STATE.y += (POINTER_STATE.targetY - POINTER_STATE.y) * 0.14;
    root.style.setProperty("--cursor-x", `${POINTER_STATE.x.toFixed(1)}px`);
    root.style.setProperty("--cursor-y", `${POINTER_STATE.y.toFixed(1)}px`);
    requestAnimationFrame(animateAmbient);
  }
  requestAnimationFrame(animateAmbient);
}

/* --------------------------------------------------------------------------
   0C. Full-Viewport Living Cosmos Canvas (Nebula + Spiral Galaxy + Parallax)
   -------------------------------------------------------------------------- */
function initCosmosCanvas() {
  const canvas = document.getElementById("cosmos-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let seed = 4219;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  // Pre-render the grand spiral galaxy onto an offscreen canvas
  const galaxyBuffer = document.createElement("canvas");
  const gSize = 1150;
  galaxyBuffer.width = gSize;
  galaxyBuffer.height = gSize;
  const gctx = galaxyBuffer.getContext("2d");
  const half = gSize / 2;

  const coreGlow = gctx.createRadialGradient(half, half, 4, half, half, half * 0.88);
  coreGlow.addColorStop(0.0, "rgba(255, 240, 224, 0.94)");
  coreGlow.addColorStop(0.08, "rgba(226, 174, 132, 0.62)");
  coreGlow.addColorStop(0.24, "rgba(176, 44, 62, 0.36)");
  coreGlow.addColorStop(0.50, "rgba(104, 18, 32, 0.18)");
  coreGlow.addColorStop(1.0, "rgba(6, 2, 3, 0)");
  gctx.fillStyle = coreGlow;
  gctx.fillRect(0, 0, gSize, gSize);

  const numArmParticles = 5600;
  const arms = 2;
  for (let i = 0; i < numArmParticles; i++) {
    const t = Math.pow(rand(), 0.72);
    const radius = 14 + t * (half * 0.90);
    const armIndex = i % arms;
    const armBaseAngle = (armIndex * Math.PI * 2) / arms;
    const windAngle = 3.15 * Math.log(1 + radius * 0.032);
    const spread = (rand() - 0.5) * (0.42 + t * 0.78) + (rand() - 0.5) * 0.28;
    const angle = armBaseAngle + windAngle + spread;

    const x = half + Math.cos(angle) * radius;
    const y = half + Math.sin(angle) * radius * 0.76;

    const roll = rand();
    if (roll < 0.26 && radius > 38) {
      const nr = 4 + rand() * 16;
      const neb = gctx.createRadialGradient(x, y, 0, x, y, nr);
      neb.addColorStop(0, `rgba(198, 46, 68, ${0.26 + rand() * 0.24})`);
      neb.addColorStop(0.55, `rgba(132, 22, 38, ${0.12 + rand() * 0.09})`);
      neb.addColorStop(1, "rgba(132, 22, 38, 0)");
      gctx.fillStyle = neb;
      gctx.beginPath();
      gctx.arc(x, y, nr, 0, Math.PI * 2);
      gctx.fill();
    } else if (roll < 0.55) {
      const alpha = (1 - t * 0.58) * (0.22 + rand() * 0.55);
      const sz = 0.65 + rand() * 1.6;
      gctx.fillStyle = radius < 140
        ? `rgba(248, 224, 198, ${alpha})`
        : `rgba(226, 210, 216, ${alpha * 0.88})`;
      gctx.beginPath();
      gctx.arc(x, y, sz, 0, Math.PI * 2);
      gctx.fill();
    } else {
      const alpha = (1 - t * 0.42) * (0.14 + rand() * 0.42);
      const sz = 0.55 + rand() * 1.3;
      gctx.fillStyle = `rgba(192, 208, 232, ${alpha})`;
      gctx.beginPath();
      gctx.arc(x, y, sz, 0, Math.PI * 2);
      gctx.fill();
    }
  }

  // Deep field stars across 3 parallax layers
  const fieldStars = Array.from({ length: 240 }, () => ({
    x: rand(),
    y: rand(),
    r: 0.5 + rand() * 1.6,
    a: 0.22 + rand() * 0.68,
    depth: 0.15 + rand() * 0.85,
    twinkleSpeed: 0.8 + rand() * 2.1,
    phase: rand() * Math.PI * 2,
    tint: rand() < 0.28 ? "234, 146, 158" : rand() < 0.5 ? "238, 204, 174" : "247, 239, 236",
  }));

  // Floating crimson-gold nebula wisps visible behind glass cards throughout scroll
  const nebulaOrbs = Array.from({ length: 7 }, (_, i) => ({
    x: 0.15 + rand() * 0.72,
    y: (i / 6) * 0.9 + rand() * 0.1,
    rx: 260 + rand() * 220,
    depth: 0.22 + rand() * 0.25,
    hue: i % 2 === 0 ? "172, 34, 54" : "126, 22, 38",
    alpha: 0.18 + rand() * 0.12,
  }));

  let width = 0;
  let height = 0;
  let dpr = 1;

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = Math.max(320, window.innerWidth);
    height = Math.max(320, window.innerHeight);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
  }

  resize();
  window.addEventListener("resize", resize);

  let rot = -0.22;
  let px = 0;
  let py = 0;

  function render(now) {
    const t = now * 0.001;
    const scrollY = window.scrollY || 0;
    rot += 0.00028;
    px += (POINTER_STATE.normX * 22 - px) * 0.05;
    py += (POINTER_STATE.normY * 14 - py) * 0.05;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Volumetric crimson nebula orbs that drift with scroll so glass cards visibly refract color
    for (const orb of nebulaOrbs) {
      const oy = ((orb.y * height * 2.2 - scrollY * orb.depth) % (height * 1.6) + height * 1.6) % (height * 1.6) - height * 0.3;
      const ox = orb.x * width + px * orb.depth * 1.2;
      const g = ctx.createRadialGradient(ox, oy, 10, ox, oy, orb.rx);
      g.addColorStop(0, `rgba(${orb.hue}, ${orb.alpha})`);
      g.addColorStop(0.55, `rgba(${orb.hue}, ${(orb.alpha * 0.42).toFixed(3)})`);
      g.addColorStop(1, "rgba(6, 2, 3, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(ox, oy, orb.rx, 0, Math.PI * 2);
      ctx.fill();
    }

    // Parallax starfield
    for (const s of fieldStars) {
      const sy = ((s.y * height - scrollY * s.depth * 0.25) % height + height) % height;
      const sx = ((s.x * width + px * s.depth * 0.5) % width + width) % width;
      const alpha = s.a * (0.70 + 0.30 * Math.sin(t * s.twinkleSpeed + s.phase));
      ctx.fillStyle = `rgba(${s.tint}, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(sx, sy + py * s.depth * 0.3, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Spiral galaxy behind hero stage (smoothly rises out as user scrolls down)
    const galaxyY = height * 0.40 - scrollY * 0.36 + py;
    if (galaxyY > -height * 0.9) {
      ctx.save();
      const gx = width * 0.71 + px;
      const drawScale = Math.max(width, height) * 0.86;
      ctx.translate(gx, galaxyY);
      ctx.rotate(rot);
      ctx.globalAlpha = 0.92;
      ctx.drawImage(galaxyBuffer, -drawScale * 0.5, -drawScale * 0.5, drawScale, drawScale);
      ctx.restore();
    }

    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
}

/* --------------------------------------------------------------------------
   0D. Scroll Reveal, Active Nav & Interactive Pipeline Steps
   -------------------------------------------------------------------------- */
function initScrollAndStepUX() {
  const revealItems = document.querySelectorAll(".reveal-item");
  const revealVisible = () => {
    const vh = window.innerHeight || 900;
    revealItems.forEach((el) => {
      if (!el.classList.contains("in-view")) {
        const rect = el.getBoundingClientRect();
        if (rect.top < vh + 140) {
          el.classList.add("in-view");
        }
      }
    });
  };

  if ("IntersectionObserver" in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            obs.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.04, rootMargin: "140px 0px 140px 0px" }
    );
    revealItems.forEach((el) => obs.observe(el));
    window.addEventListener("scroll", revealVisible, { passive: true });
    window.addEventListener("hashchange", revealVisible);
    revealVisible();
  } else {
    revealItems.forEach((el) => el.classList.add("in-view"));
  }

  // Active nav highlight based on scroll position
  const sections = ["home", "light-curves", "features", "results", "figures"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  const navLinks = document.querySelectorAll(".nav-link");

  function updateActiveNav() {
    const scrollY = window.scrollY + 140;
    let current = "home";
    for (const sec of sections) {
      if (sec.offsetTop <= scrollY) current = sec.id;
    }
    navLinks.forEach((link) => {
      link.classList.toggle("active", link.dataset.section === current);
    });
  }
  window.addEventListener("scroll", updateActiveNav, { passive: true });
  updateActiveNav();

  // Interactive Pipeline steps: click highlights & scrolls smoothly to relevant section
  const stepTargets = ["#light-curves", "#features", "#results", "#light-curves"];
  document.querySelectorAll(".step-box").forEach((box) => {
    const activate = () => {
      document.querySelectorAll(".step-box").forEach((b) => b.classList.remove("step-active"));
      box.classList.add("step-active");
      const targetId = stepTargets[Number(box.dataset.step)] || "#light-curves";
      const targetEl = document.querySelector(targetId);
      if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
    };
    box.addEventListener("click", activate);
    box.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });
}

/* --------------------------------------------------------------------------
   1. Interactive Light Curve + Real-Time Anomaly Score Charts
   -------------------------------------------------------------------------- */
function renderObjectSelector() {
  const select = document.getElementById("object-select");
  const events = [...DASHBOARD.stream_events];
  events.sort((a, b) => {
    const ia = PREFERRED_ORDER.indexOf(a.event_id);
    const ib = PREFERRED_ORDER.indexOf(b.event_id);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.event_id.localeCompare(b.event_id);
  });

  select.innerHTML = "";
  for (const ev of events) {
    const opt = document.createElement("option");
    opt.value = ev.event_id;
    const role = ev.is_anomaly ? "Rare Anomaly" : "Normal Baseline";
    opt.textContent = `${ev.event_id} — ${ev.true_class} (${role})`;
    select.appendChild(opt);
  }

  SELECTED_EVENT_ID = events[0]?.event_id || null;
  select.value = SELECTED_EVENT_ID;

  select.addEventListener("change", (e) => {
    SELECTED_EVENT_ID = e.target.value;
    LIVE_SIM_EVENT = null;
    stopPlayback();
    renderStreamingCharts();
    if (document.getElementById("live-engine-pill")?.classList.contains("ready")) {
      runLiveSimulation();
    }
  });
}

function getActiveStreamEvent() {
  if (LIVE_SIM_EVENT && LIVE_SIM_EVENT.event_id === SELECTED_EVENT_ID) {
    return LIVE_SIM_EVENT;
  }
  return DASHBOARD.stream_events.find((x) => x.event_id === SELECTED_EVENT_ID);
}

function renderStreamingCharts() {
  const ev = getActiveStreamEvent();
  if (!ev) return;

  document.getElementById("current-day-label").textContent = formatDay(CURRENT_DAY);
  document.getElementById("day-slider").value = CURRENT_DAY;

  renderLightCurveSVG(ev);
  renderScoreCurveSVG(ev);
  renderStatusStrip(ev);
  renderPerClassBreakdownSVG(ev);
}

function renderLightCurveSVG(ev) {
  const wrap = document.getElementById("light-curve-svg-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const H = 264;
  const pad = { l: 50, r: 18, t: 20, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const visibleObs = ev.observations.filter((o) => o.day <= CURRENT_DAY);
  const allFluxes = ev.observations.map((o) => o.flux);
  const minF = Math.min(0, ...allFluxes) - 0.15;
  const maxF = Math.max(1.0, ...allFluxes) * 1.12;

  const xScale = (day) => pad.l + ((day + 30) / 100) * plotW;
  const yScale = (flux) => pad.t + plotH - ((flux - minF) / (maxF - minF)) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const defs = svgEl("defs");
  const areaGrad = svgEl("linearGradient", { id: "flux-area-grad", x1: "0", y1: "0", x2: "0", y2: "1" });
  areaGrad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "#b53d4e", "stop-opacity": "0.34" }));
  areaGrad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "#b53d4e", "stop-opacity": "0.0" }));
  defs.appendChild(areaGrad);
  svg.appendChild(defs);

  // Grid & axes
  for (const d of [-30, -15, 0, 15, 30, 50, 70]) {
    const x = xScale(d);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + plotH, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10.5, fill: "#9e8884" }, d >= 0 ? `+${d}d` : `${d}d`));
  }

  for (let i = 0; i <= 4; i++) {
    const val = minF + (i / 4) * (maxF - minF);
    const y = yScale(val);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#9e8884" }, val.toFixed(1)));
  }

  // Trigger (Day 0) & Peak markers
  const xZero = xScale(0);
  svg.appendChild(svgEl("line", { x1: xZero, y1: pad.t, x2: xZero, y2: pad.t + plotH, stroke: "rgba(244,236,232,0.42)", "stroke-dasharray": "4,3", "stroke-width": 1.2 }));
  svg.appendChild(svgEl("text", { x: xZero - 5, y: pad.t + 12, "text-anchor": "end", "font-size": 10, fill: "#cbbab5", "font-weight": 600 }, "Trigger"));

  const xPeak = xScale(ev.peak_day);
  const peakAnchorRight = xPeak > W - 85;
  svg.appendChild(svgEl("line", { x1: xPeak, y1: pad.t, x2: xPeak, y2: pad.t + plotH, stroke: "#cfa06c", "stroke-dasharray": "3,3", "stroke-width": 1.3 }));
  svg.appendChild(svgEl("text", { x: peakAnchorRight ? xPeak - 5 : xPeak + 5, y: pad.t + 12, "text-anchor": peakAnchorRight ? "end" : "start", "font-size": 10, fill: "#e4bc8f", "font-weight": 600 }, `Peak (${ev.peak_day.toFixed(1)}d)`));

  // Unobserved future curve hint
  if (ev.observations.length > 1) {
    const ghostD = ev.observations
      .map((o, i) => `${i === 0 ? "M" : "L"}${xScale(o.day).toFixed(1)},${yScale(o.flux).toFixed(1)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: ghostD, fill: "none", stroke: "rgba(226,172,178,0.22)", "stroke-width": 1.3, "stroke-dasharray": "3,3" }));
  }

  // Observed area + trajectory so far
  if (visibleObs.length > 1) {
    const lineSegs = visibleObs
      .map((o, i) => `${i === 0 ? "M" : "L"}${xScale(o.day).toFixed(1)},${yScale(o.flux).toFixed(1)}`)
      .join(" ");
    const firstX = xScale(visibleObs[0].day).toFixed(1);
    const lastX = xScale(visibleObs[visibleObs.length - 1].day).toFixed(1);
    const baseY = (pad.t + plotH).toFixed(1);
    const areaD = `${lineSegs} L${lastX},${baseY} L${firstX},${baseY} Z`;

    svg.appendChild(svgEl("path", { d: areaD, fill: "url(#flux-area-grad)" }));
    svg.appendChild(svgEl("path", { d: lineSegs, fill: "none", stroke: "#c94b5b", "stroke-width": 2.3 }));
  }

  for (const o of visibleObs) {
    const dot = svgEl("circle", {
      cx: xScale(o.day),
      cy: yScale(o.flux),
      r: 3.8,
      fill: "#c94b5b",
      stroke: "#f4ece8",
      "stroke-width": 1.1,
    });
    bindTooltip(
      dot,
      () => `${ev.event_id} • ${formatDay(o.day)}`,
      () => [
        ["Scaled Flux", o.flux.toFixed(3)],
        ["Epochs So Far", `${o.n_obs}`],
        ["Peak Epoch", `${ev.peak_day.toFixed(1)}d`],
      ]
    );
    svg.appendChild(dot);
  }

  // Current day cursor
  const xCur = xScale(CURRENT_DAY);
  svg.appendChild(svgEl("line", { x1: xCur, y1: pad.t, x2: xCur, y2: pad.t + plotH, stroke: "#f4ece8", "stroke-width": 1.2, opacity: 0.42 }));

  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#cbbab5", "font-weight": 600 }, "Scaled Flux (f)"));
  wrap.appendChild(svg);
}

function renderScoreCurveSVG(ev) {
  const wrap = document.getElementById("score-curve-svg-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const H = 264;
  const pad = { l: 50, r: 18, t: 20, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const thresholdZ = ev.threshold_z ?? DASHBOARD.model_accuracy.streaming_threshold_z;
  const visiblePts = ev.points.filter((p) => p.day <= CURRENT_DAY);
  const allZ = ev.points.map((p) => p.adaptive_z);
  const minZ = Math.min(-1.2, ...allZ) - 0.3;
  const maxZ = Math.max(thresholdZ + 0.8, ...allZ) + 0.3;

  const xScale = (day) => pad.l + ((day + 30) / 100) * plotW;
  const yScale = (z) => pad.t + plotH - ((z - minZ) / (maxZ - minZ)) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  for (const d of [-30, -15, 0, 15, 30, 50, 70]) {
    const x = xScale(d);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + plotH, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10.5, fill: "#9e8884" }, d >= 0 ? `+${d}d` : `${d}d`));
  }

  for (let i = 0; i <= 4; i++) {
    const val = minZ + (i / 4) * (maxZ - minZ);
    const y = yScale(val);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#9e8884" }, val.toFixed(1)));
  }

  // Danger zone above threshold
  const yThresh = yScale(thresholdZ);
  svg.appendChild(svgEl("rect", { x: pad.l, y: pad.t, width: plotW, height: Math.max(0, yThresh - pad.t), fill: "rgba(155, 39, 57, 0.19)" }));
  svg.appendChild(svgEl("line", { x1: pad.l, y1: yThresh, x2: pad.l + plotW, y2: yThresh, stroke: "#c94b5b", "stroke-dasharray": "5,4", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: pad.l + 6, y: yThresh - 6, "font-size": 10, fill: "#edb9bf", "font-weight": 700 }, `Threshold z = +${thresholdZ.toFixed(2)}`));

  const xZero = xScale(0);
  svg.appendChild(svgEl("line", { x1: xZero, y1: pad.t, x2: xZero, y2: pad.t + plotH, stroke: "rgba(244,236,232,0.42)", "stroke-dasharray": "4,3", "stroke-width": 1.2 }));

  if (visiblePts.length > 1) {
    const pathD = visiblePts
      .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.day).toFixed(1)},${yScale(p.adaptive_z).toFixed(1)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#f0e3df", "stroke-width": 2.3 }));
  }

  // Sample interactive nodes along visible trajectory for hover inspection
  visiblePts.forEach((p, idx) => {
    const isLast = idx === visiblePts.length - 1;
    if (isLast || idx % 5 === 0) {
      const dot = svgEl("circle", {
        cx: xScale(p.day),
        cy: yScale(p.adaptive_z),
        r: isLast ? 5.2 : 2.8,
        fill: p.is_flagged ? "#d14d5f" : "#6ea88c",
        stroke: "#f4ece8",
        "stroke-width": isLast ? 1.5 : 0.7,
        opacity: isLast ? 1 : 0.85,
      });
      bindTooltip(
        dot,
        () => `${ev.event_id} • ${formatDay(p.day)}`,
        () => [
          ["Adaptive z-Score", `${p.adaptive_z >= 0 ? "+" : ""}${p.adaptive_z.toFixed(3)}`],
          ["MCIF Raw", p.mcif_score.toFixed(3)],
          ["Status", p.is_flagged ? "FLAGGED ANOMALY" : "Normal"],
        ]
      );
      svg.appendChild(dot);
    }
  });

  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#cbbab5", "font-weight": 600 }, "Adaptive z-Score"));
  wrap.appendChild(svg);
}

function renderStatusStrip(ev) {
  const pt = ev.points.find((p) => p.day === CURRENT_DAY) || ev.points[ev.points.length - 1];
  const decisionBadge = pt.is_flagged
    ? `<span class="badge-flag badge-anomaly">FLAGGED ANOMALY</span>`
    : `<span class="badge-flag badge-normal">Normal In-Distribution</span>`;

  const leadText =
    ev.first_flag_day !== null
      ? `Day +${ev.first_flag_day} (${ev.lead_days >= 0 ? "+" : ""}${ev.lead_days}d vs peak)`
      : "Never flagged post-trigger";

  document.getElementById("stream-status-bar").innerHTML = `
    <div>
      <div class="status-item-label">True Object Class</div>
      <div class="status-item-val">${ev.true_class} (${ev.is_anomaly ? "Rare Anomaly" : "Normal"})</div>
    </div>
    <div>
      <div class="status-item-label">Observations Received</div>
      <div class="status-item-val">${pt.n_obs} epochs</div>
    </div>
    <div>
      <div class="status-item-label">Current Adaptive z-Score</div>
      <div class="status-item-val">${pt.adaptive_z >= 0 ? "+" : ""}${pt.adaptive_z.toFixed(2)}</div>
    </div>
    <div>
      <div class="status-item-label">Decision at ${formatDay(CURRENT_DAY)}</div>
      <div class="status-item-val">${decisionBadge}</div>
    </div>
    <div>
      <div class="status-item-label">Post-Trigger 1st Detection</div>
      <div class="status-item-val">${leadText}</div>
    </div>
  `;
}

function stopPlayback() {
  if (PLAY_TIMER) {
    clearInterval(PLAY_TIMER);
    PLAY_TIMER = null;
    document.getElementById("play-btn").textContent = "Play Stream";
  }
}

function setupStreamControls() {
  const slider = document.getElementById("day-slider");
  const playBtn = document.getElementById("play-btn");
  const resetBtn = document.getElementById("reset-btn");

  slider.addEventListener("input", (e) => {
    stopPlayback();
    CURRENT_DAY = Number(e.target.value);
    renderStreamingCharts();
  });

  playBtn.addEventListener("click", () => {
    if (PLAY_TIMER) {
      stopPlayback();
      return;
    }
    if (CURRENT_DAY >= 70) CURRENT_DAY = -30;
    playBtn.textContent = "Pause";
    PLAY_TIMER = setInterval(() => {
      CURRENT_DAY += 1;
      renderStreamingCharts();
      if (CURRENT_DAY >= 70) stopPlayback();
    }, 85);
  });

  resetBtn.addEventListener("click", () => {
    stopPlayback();
    CURRENT_DAY = 70;
    renderStreamingCharts();
  });
}

/* --------------------------------------------------------------------------
   1B. Live What-If Sandbox, Per-Class Breakdown, Custom Scorer & Triage Feed
-------------------------------------------------------------------------- */
function renderPerClassBreakdownSVG(ev) {
  const wrap = document.getElementById("per-class-svg-wrap");
  const dayTag = document.getElementById("per-class-day-tag");
  const summary = document.getElementById("per-class-summary");
  if (!wrap) return;

  const pt = ev.points.find((p) => p.day === CURRENT_DAY) || ev.points[ev.points.length - 1];
  if (dayTag) dayTag.textContent = `(${formatDay(CURRENT_DAY)})`;

  if (!pt || !pt.per_class_z) {
    wrap.innerHTML = `<p class="muted-small" style="margin:6px 0;">Waiting for live GRU + MCIF engine to populate per-class distances...</p>`;
    return;
  }

  const entries = Object.entries(pt.per_class_z).sort((a, b) => a[1] - b[1]);
  const thresholdZ = ev.threshold_z ?? DASHBOARD.model_accuracy.streaming_threshold_z;
  if (summary) {
    summary.textContent = `Closest cluster: ${pt.closest_class} (z = ${entries[0][1] >= 0 ? "+" : ""}${entries[0][1].toFixed(2)}) • Threshold = +${thresholdZ.toFixed(2)}`;
  }

  wrap.innerHTML = "";
  const W = 820;
  const rowH = 26;
  const pad = { l: 90, r: 70, t: 18, b: 24 };
  const H = pad.t + pad.b + entries.length * rowH;
  const plotW = W - pad.l - pad.r;
  const minVal = Math.min(-2.0, ...entries.map(([, v]) => v)) - 0.3;
  const maxVal = Math.max(thresholdZ + 1.0, ...entries.map(([, v]) => v)) + 0.3;
  const xScale = (v) => pad.l + ((v - minVal) / (maxVal - minVal)) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const xZero = xScale(0);
  const xThresh = xScale(thresholdZ);

  svg.appendChild(svgEl("line", { x1: xZero, y1: pad.t, x2: xZero, y2: H - pad.b, stroke: "rgba(244,236,232,0.25)", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: xThresh, y1: pad.t, x2: xThresh, y2: H - pad.b, stroke: "#c94b5b", "stroke-dasharray": "4,3", "stroke-width": 1.4 }));
  svg.appendChild(svgEl("text", { x: xThresh + 4, y: pad.t + 10, "font-size": 9.5, fill: "#edb9bf", "font-weight": 700 }, `Threshold (+${thresholdZ.toFixed(2)})`));

  entries.forEach(([cname, zVal], i) => {
    const y = pad.t + i * rowH;
    const isClosest = i === 0;
    const isOver = zVal > thresholdZ;
    const barColor = isOver ? "#c94b5b" : isClosest ? "#6ea88c" : "#8b636b";
    const xStart = Math.min(xZero, xScale(zVal));
    const barW = Math.max(3, Math.abs(xScale(zVal) - xZero));

    svg.appendChild(svgEl("text", { x: pad.l - 10, y: y + 16, "text-anchor": "end", "font-size": 10.5, fill: isClosest ? "#ffffff" : "#d5c4c0", "font-weight": isClosest ? 700 : 500 }, cname));
    const rect = svgEl("rect", { x: xStart, y: y + 6, width: barW, height: 12, rx: 4, fill: barColor });
    bindTooltip(rect, () => `${cname} Cluster Distance`, () => [
      ["Standardized z", `${zVal >= 0 ? "+" : ""}${zVal.toFixed(3)}`],
      ["Status", isOver ? "Outside Class Boundary" : "Inside Class Boundary"],
    ]);
    svg.appendChild(rect);
    svg.appendChild(svgEl("text", { x: xScale(zVal) + (zVal >= 0 ? 6 : -6), y: y + 15.5, "text-anchor": zVal >= 0 ? "start" : "end", "font-size": 9.8, fill: "#f7efec", "font-weight": 700 }, `${zVal >= 0 ? "+" : ""}${zVal.toFixed(2)}`));
  });

  wrap.appendChild(svg);
}

async function runLiveSimulation() {
  const pill = document.getElementById("live-engine-pill");
  const btn = document.getElementById("run-sim-btn");
  if (!SELECTED_EVENT_ID) return;

  const payload = {
    event_id: SELECTED_EVENT_ID,
    cadence_dropout: Number(document.getElementById("sim-dropout").value) / 100.0,
    noise_multiplier: Number(document.getElementById("sim-noise").value),
    redshift_mode: document.getElementById("sim-redshift").value,
    model_variant: document.getElementById("sim-model").value,
    threshold_percentile: Number(document.getElementById("sim-thresh").value),
  };

  if (btn) btn.disabled = true;
  if (pill) pill.textContent = "Running GRU + MCIF...";

  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Simulation failed");
    LIVE_SIM_EVENT = data;
    renderStreamingCharts();
    if (pill) {
      pill.textContent = `Live ML Ready (${data.model_variant})`;
      pill.classList.remove("warming");
      pill.classList.add("ready");
    }
  } catch (err) {
    if (pill) pill.textContent = err.message;
  } finally {
    if (btn) btn.disabled = false;
  }
}

function setupWhatIfSandbox() {
  const dropEl = document.getElementById("sim-dropout");
  const noiseEl = document.getElementById("sim-noise");
  const threshEl = document.getElementById("sim-thresh");

  dropEl.addEventListener("input", () => {
    document.getElementById("sim-dropout-val").textContent = `${dropEl.value}%`;
  });
  noiseEl.addEventListener("input", () => {
    document.getElementById("sim-noise-val").textContent = `${Number(noiseEl.value).toFixed(2)}×`;
  });
  threshEl.addEventListener("input", () => {
    document.getElementById("sim-thresh-val").textContent = `${threshEl.value}%`;
  });

  document.getElementById("run-sim-btn").addEventListener("click", runLiveSimulation);
  document.getElementById("sim-redshift").addEventListener("change", runLiveSimulation);
  document.getElementById("sim-model").addEventListener("change", runLiveSimulation);
  document.getElementById("reset-sim-btn").addEventListener("click", () => {
    dropEl.value = 0;
    noiseEl.value = 1.0;
    threshEl.value = 95;
    document.getElementById("sim-dropout-val").textContent = "0%";
    document.getElementById("sim-noise-val").textContent = "1.0×";
    document.getElementById("sim-thresh-val").textContent = "95%";
    document.getElementById("sim-redshift").value = "exact";
    document.getElementById("sim-model").value = "clean";
    runLiveSimulation();
  });
}

function setupCustomTransientPanel() {
  const peakEl = document.getElementById("custom-peak-flux");
  if (!peakEl) return;
  const bindSlider = (id, fmt) => {
    const el = document.getElementById(id);
    const lbl = document.getElementById(`${id}-val`);
    el.addEventListener("input", () => {
      lbl.textContent = fmt(Number(el.value));
    });
  };

  bindSlider("custom-peak-flux", (v) => v.toFixed(1));
  bindSlider("custom-peak-day", (v) => `${v >= 0 ? "+" : ""}${v.toFixed(0)}d`);
  bindSlider("custom-rise", (v) => `${v.toFixed(1)}d`);
  bindSlider("custom-fade", (v) => `${v.toFixed(1)}d`);
  bindSlider("custom-z", (v) => v.toFixed(2));

  const csvInput = document.getElementById("custom-csv-input");
  csvInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const rows = [];
    for (const line of lines) {
      const parts = line.split(",").map((p) => p.trim());
      if (parts.length < 2 || isNaN(Number(parts[0])) || isNaN(Number(parts[1]))) continue;
      rows.push({
        day: Number(parts[0]),
        flux: Number(parts[1]),
        err: parts[2] && !isNaN(Number(parts[2])) ? Number(parts[2]) : 0.06,
        band: parts[3] || "g",
      });
    }
    CUSTOM_CSV_ROWS = rows.length ? rows : null;
    document.getElementById("custom-result-box").innerHTML = CUSTOM_CSV_ROWS
      ? `Loaded <strong>${CUSTOM_CSV_ROWS.length} CSV points</strong> from <code>${file.name}</code>. Click <strong>Score with Live GRU</strong>.`
      : `<span class="lift-neg">No valid numeric rows found in CSV (expected: day,flux,err,band).</span>`;
  });

  document.getElementById("clear-csv-btn").addEventListener("click", () => {
    CUSTOM_CSV_ROWS = null;
    csvInput.value = "";
    document.getElementById("custom-result-box").innerHTML = `<span class="muted-small">Using parametric sliders. Click <strong>Score with Live GRU</strong>.</span>`;
  });

  document.getElementById("score-custom-btn").addEventListener("click", async () => {
    const btn = document.getElementById("score-custom-btn");
    const box = document.getElementById("custom-result-box");
    btn.disabled = true;
    box.innerHTML = `<span class="muted-small">Running live GRU + MCIF inference...</span>`;

    const payload = {
      peak_flux: Number(document.getElementById("custom-peak-flux").value),
      peak_day: Number(document.getElementById("custom-peak-day").value),
      rise_width: Number(document.getElementById("custom-rise").value),
      fade_width: Number(document.getElementById("custom-fade").value),
      redshift: Number(document.getElementById("custom-z").value),
      model_variant: document.getElementById("sim-model").value,
      threshold_percentile: Number(document.getElementById("sim-thresh").value),
      csv_rows: CUSTOM_CSV_ROWS,
    };

    try {
      const res = await fetch("/api/custom_transient", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Scoring failed");

      const badge = data.final_flagged
        ? `<span class="badge-flag badge-anomaly">FLAGGED ANOMALY</span>`
        : `<span class="badge-flag badge-normal">Normal In-Distribution</span>`;
      const topPred = data.top_predictions
        .map((p) => `${p.class_name} (${(p.probability * 100).toFixed(0)}%)`)
        .join(" • ");

      box.innerHTML = `
        <div class="custom-result-grid">
          <div><div class="status-item-label">Decision</div><div class="status-item-val">${badge}</div></div>
          <div><div class="status-item-label">Adaptive z / Closest</div><div class="status-item-val">${data.final_adaptive_z >= 0 ? "+" : ""}${data.final_adaptive_z.toFixed(2)} (${data.closest_class})</div></div>
          <div><div class="status-item-label">1st Flag Day</div><div class="status-item-val">${data.first_flag_day !== null ? `Day +${data.first_flag_day}` : "Never"}</div></div>
        </div>
        <div class="muted-small" style="margin-top:8px;">GRU Softmax Top-3: <strong>${topPred}</strong></div>
      `;

      renderCustomMiniLightCurveSVG(data);
    } catch (err) {
      box.innerHTML = `<span class="lift-neg">${err.message}</span>`;
    } finally {
      btn.disabled = false;
    }
  });
}

function renderCustomMiniLightCurveSVG(data) {
  const wrap = document.getElementById("custom-lc-svg-wrap");
  wrap.innerHTML = "";
  const obs = data.observations || [];
  if (!obs.length) return;

  const W = 520;
  const H = 170;
  const pad = { l: 44, r: 16, t: 16, b: 28 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const minF = Math.min(0, ...obs.map((o) => o.flux)) - 0.1;
  const maxF = Math.max(1.0, ...obs.map((o) => o.flux)) * 1.12;
  const xScale = (d) => pad.l + ((d + 30) / 100) * plotW;
  const yScale = (f) => pad.t + plotH - ((f - minF) / (maxF - minF)) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  for (const d of [-30, 0, 30, 70]) {
    const x = xScale(d);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + plotH, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 8, "text-anchor": "middle", "font-size": 9.5, fill: "#9e8884" }, d >= 0 ? `+${d}d` : `${d}d`));
  }

  if (obs.length > 1) {
    const pathD = obs.map((o, i) => `${i === 0 ? "M" : "L"}${xScale(o.day).toFixed(1)},${yScale(o.flux).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#cfa06c", "stroke-width": 2.1 }));
  }
  obs.forEach((o) => {
    svg.appendChild(svgEl("circle", { cx: xScale(o.day), cy: yScale(o.flux), r: 3.1, fill: "#c94b5b", stroke: "#f7efec", "stroke-width": 0.9 }));
  });
  wrap.appendChild(svg);
}

function renderTriageQueue() {
  const tbody = document.getElementById("triage-table-body");
  const sorted = [...TRIAGE_ALERTS].sort((a, b) => b.adaptive_z - a.adaptive_z);

  const total = sorted.length;
  const flagged = sorted.filter((a) => a.is_flagged).length;
  const trueAnoms = sorted.filter((a) => a.is_anomaly);
  const recalledAnoms = trueAnoms.filter((a) => a.is_flagged).length;

  document.getElementById("triage-total").textContent = String(total);
  document.getElementById("triage-flagged").textContent = String(flagged);
  document.getElementById("triage-true-recall").textContent = trueAnoms.length
    ? `${Math.round((recalledAnoms / trueAnoms.length) * 100)}% (${recalledAnoms}/${trueAnoms.length})`
    : "--";

  if (!sorted.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted-small">Press <strong>Start Live Stream</strong> to ingest and score alerts in real time.</td></tr>`;
    return;
  }

  tbody.innerHTML = sorted
    .slice(0, 25)
    .map(
      (a, idx) => `
      <tr class="${a.is_flagged ? "triage-row-flagged" : ""}">
        <td><strong>#${idx + 1}</strong></td>
        <td><code>${a.alert_id}</code></td>
        <td>+${a.phase_day}d (${a.n_obs} obs)</td>
        <td>${a.closest_cluster}</td>
        <td><strong>${a.adaptive_z >= 0 ? "+" : ""}${a.adaptive_z.toFixed(2)}</strong></td>
        <td>${a.is_flagged ? `<span class="badge-flag badge-anomaly">FOLLOW-UP</span>` : `<span class="badge-flag badge-normal">Normal</span>`}</td>
        <td>${a.true_class}</td>
      </tr>
    `
    )
    .join("");
}

async function fetchTriageTick() {
  const variant = document.getElementById("triage-variant-select").value;
  try {
    const res = await fetch(`/api/triage_batch?batch_size=3&variant=${encodeURIComponent(variant)}`);
    const data = await res.json();
    if (!res.ok) return;
    TRIAGE_ALERTS.push(...data.alerts);
    renderTriageQueue();
  } catch (_) {
    // Ignore transient polling errors
  }
}

function setupTriageFeed() {
  const startBtn = document.getElementById("triage-start-btn");
  const clearBtn = document.getElementById("triage-clear-btn");
  if (!startBtn || !clearBtn) return;

  startBtn.addEventListener("click", () => {
    if (TRIAGE_TIMER) {
      clearInterval(TRIAGE_TIMER);
      TRIAGE_TIMER = null;
      startBtn.textContent = "Start Live Stream";
      return;
    }
    startBtn.textContent = "Pause Stream";
    fetchTriageTick();
    TRIAGE_TIMER = setInterval(fetchTriageTick, 1500);
  });

  clearBtn.addEventListener("click", () => {
    if (TRIAGE_TIMER) {
      clearInterval(TRIAGE_TIMER);
      TRIAGE_TIMER = null;
      startBtn.textContent = "Start Live Stream";
    }
    TRIAGE_ALERTS = [];
    renderTriageQueue();
  });
}

async function pollLiveEngineStatus() {
  const pill = document.getElementById("live-engine-pill");
  const check = async () => {
    try {
      const res = await fetch("/api/live_status");
      const st = await res.json();
      if (st.ready) {
        if (pill) {
          pill.textContent = "Live ML Ready";
          pill.classList.remove("warming");
          pill.classList.add("ready");
        }
        runLiveSimulation();
        return;
      }
    } catch (_) {}
    setTimeout(check, 2000);
  };
  check();
}

/* --------------------------------------------------------------------------
   2. Imbalanced Table & Stress-Test Chart
   -------------------------------------------------------------------------- */
function renderImbalancedTable() {
  const tbody = document.getElementById("imbalanced-table-body");
  tbody.innerHTML = DASHBOARD.model_accuracy.imbalanced_benchmark
    .map(
      (r) => `
      <tr>
        <td><strong>${r.model}</strong></td>
        <td>${r.auroc.toFixed(4)}</td>
        <td>${r.aucpr.toFixed(4)}</td>
        <td>${r.recall_top2000.toFixed(1)}%</td>
        <td>${r.cart_recall.toFixed(1)}%</td>
      </tr>
    `
    )
    .join("");
}

function renderStressChart() {
  const wrap = document.getElementById("stress-chart-wrap");
  wrap.innerHTML = "";

  const baseRows = DASHBOARD.stress_tests.filter((r) => r.degradation_type === "baseline");
  const degRows = DASHBOARD.stress_tests.filter((r) => r.degradation_type === ACTIVE_STRESS_TYPE);

  const levels = ["clean", ...Array.from(new Set(degRows.map((r) => r.level)))];
  const rowsByClass = { SLSN: [], Kilonova: [] };

  for (const cls of ["SLSN", "Kilonova"]) {
    const base = baseRows.find((r) => r.anomaly_class === cls);
    rowsByClass[cls].push(base ? base.best_auroc : 0);
    for (const lvl of levels.slice(1)) {
      const match = degRows.find((r) => r.anomaly_class === cls && r.level === lvl);
      rowsByClass[cls].push(match ? match.best_auroc : 0);
    }
  }

  const W = 520;
  const H = 236;
  const pad = { l: 48, r: 22, t: 24, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const xScale = (i) => pad.l + (i / Math.max(1, levels.length - 1)) * plotW;
  const yScale = (v) => pad.t + plotH - ((v - 0.2) / 0.85) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  for (const v of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = yScale(v);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#9e8884" }, v.toFixed(1)));
  }

  levels.forEach((lvl, i) => {
    const x = xScale(i);
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10, fill: "#cbbab5" }, lvl.replace("_missing", "")));
  });

  const seriesMeta = [
    { cls: "SLSN", color: "#e5d3ce" },
    { cls: "Kilonova", color: "#c94b5b" },
  ];

  for (const { cls, color } of seriesMeta) {
    const vals = rowsByClass[cls];
    const pathD = vals.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i).toFixed(1)},${yScale(v).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: color, "stroke-width": 2.4 }));
    vals.forEach((v, i) => {
      const dot = svgEl("circle", { cx: xScale(i), cy: yScale(v), r: 4.5, fill: color, stroke: "#140a0c", "stroke-width": 1.5 });
      bindTooltip(
        dot,
        () => `${cls} • ${levels[i]}`,
        () => [
          ["Best AUROC", v.toFixed(4)],
          ["Degradation", ACTIVE_STRESS_TYPE.replace("_", " ")],
        ]
      );
      svg.appendChild(dot);
    });
  }

  svg.appendChild(svgEl("circle", { cx: pad.l + 12, cy: 14, r: 4, fill: "#e5d3ce" }));
  svg.appendChild(svgEl("text", { x: pad.l + 20, y: 17.5, "font-size": 10.5, fill: "#f4ece8", "font-weight": 600 }, "SLSN (Best AUROC)"));
  svg.appendChild(svgEl("circle", { cx: pad.l + 152, cy: 14, r: 4, fill: "#c94b5b" }));
  svg.appendChild(svgEl("text", { x: pad.l + 160, y: 17.5, "font-size": 10.5, fill: "#f4ece8", "font-weight": 600 }, "Kilonova (Best AUROC)"));

  wrap.appendChild(svg);

  const takeaways = {
    cadence_dropout: "Heavy cadence loss (>=40%) drops SLSN AUROC from 0.992 to 0.347, whereas MCIF+Adaptive preserves 0.717 Kilonova AUROC through 60% dropout.",
    photometric_noise: "Even at 3x detector noise, SLSN retains 0.847 AUROC (MCLOF) and Kilonova retains 0.753 AUROC (MCIF+Adaptive).",
    redshift_removal: "Even with 100% missing host redshift, sequential light curves keep 0.989 SLSN AUROC and 0.854 Kilonova AUROC.",
  };
  document.getElementById("stress-takeaway").textContent = takeaways[ACTIVE_STRESS_TYPE] || "";
}

/* --------------------------------------------------------------------------
   3. Algorithm Comparison (Objective 2) & Before/After Ablation (Objective 3)
   -------------------------------------------------------------------------- */
function renderAlgorithmComparison() {
  const rows = DASHBOARD.benchmark;
  if (!rows.length) return;

  const avg = (key) => rows.reduce((s, r) => s + r[key], 0) / rows.length;
  const wins = (label) => rows.filter((r) => r.best_model === label).length;

  const algos = [
    {
      name: "MCIF (Base Paper)",
      mean14: avg("mcif"),
      survey223: 0.9539,
      wins: wins("MCIF"),
      winner: true,
      note: "Top 14-class mean AUROC; excels on multi-cluster periodic stars (CEP, DSCT, E, RRL).",
    },
    {
      name: "MCIF + Adaptive",
      mean14: avg("mcif_adaptive"),
      survey223: 0.9180,
      wins: wins("MCIF+Adapt"),
      winner: false,
      note: "Normalizes scores per class variance; wins Blazar & LPV (0.9840) and lifts subtle CaRTs.",
    },
    {
      name: "Global IF",
      mean14: avg("global_if"),
      survey223: 0.8972,
      wins: wins("Global IF"),
      winner: false,
      note: "Strong on bright/distinct outliers like CV/Nova (0.9521) and YSO (0.8627).",
    },
    {
      name: "Global LOF",
      mean14: avg("global_lof"),
      survey223: 0.9594,
      wins: wins("Global LOF"),
      winner: false,
      note: "Density-based reachability wins diffuse SLSN (0.6960) & AGN (0.6013) + 223:1 survey.",
    },
    {
      name: "MCLOF (Extension)",
      mean14: avg("mclof"),
      survey223: 0.9594,
      wins: wins("MCLOF"),
      winner: false,
      note: "Matches top 0.9594 AUROC & 92.6% Recall on 223:1 latent space; sensitive to sparse tabular ZTF.",
    },
  ];

  const wrap = document.getElementById("algo-compare-svg-wrap");
  wrap.innerHTML = "";
  const W = 540;
  const H = 256;
  const pad = { l: 124, r: 48, t: 32, b: 30 };
  const plotW = W - pad.l - pad.r;
  const rowH = (H - pad.t - pad.b) / algos.length;
  const xScale = (v) => pad.l + ((Math.max(0.4, v) - 0.4) / 0.62) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("text", { x: pad.l, y: 15, "font-size": 10.5, fill: "#df8691", "font-weight": 700 }, "Crimson: 14-Class Real ZTF Mean AUROC"));
  svg.appendChild(svgEl("text", { x: pad.l + 232, y: 15, "font-size": 10.5, fill: "#cfa06c", "font-weight": 700 }, "Gold: 223:1 Survey AUROC"));

  for (const tick of [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
    const x = xScale(tick);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10, fill: "#9e8884" }, tick.toFixed(1)));
  }

  algos.forEach((a, i) => {
    const y = pad.t + i * rowH;
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 20, "text-anchor": "end", "font-size": 10.5, fill: "#f4ece8", "font-weight": 600 }, a.name));

    const w14 = Math.max(4, xScale(a.mean14) - pad.l);
    const bar14 = svgEl("rect", { x: pad.l, y: y + 6, width: w14, height: 10, rx: 3, fill: "#b53d4e", class: "svg-interactive-bar" });
    bindTooltip(bar14, () => a.name, () => [["14-Class Mean AUROC", a.mean14.toFixed(4)], ["223:1 Survey AUROC", a.survey223.toFixed(4)], ["ZTF Class Wins", `${a.wins}`]]);
    svg.appendChild(bar14);
    svg.appendChild(svgEl("text", { x: pad.l + w14 + 6, y: y + 14.5, "font-size": 9.5, fill: "#f0d3d7", "font-weight": 700 }, a.mean14.toFixed(4)));

    const w223 = Math.max(4, xScale(a.survey223) - pad.l);
    const bar223 = svgEl("rect", { x: pad.l, y: y + 19, width: w223, height: 10, rx: 3, fill: "#cfa06c", class: "svg-interactive-bar" });
    bindTooltip(bar223, () => a.name, () => [["223:1 Survey AUROC", a.survey223.toFixed(4)], ["14-Class Mean AUROC", a.mean14.toFixed(4)], ["ZTF Class Wins", `${a.wins}`]]);
    svg.appendChild(bar223);
    svg.appendChild(svgEl("text", { x: pad.l + w223 + 6, y: y + 27.5, "font-size": 9.5, fill: "#e6c399", "font-weight": 700 }, a.survey223.toFixed(4)));
  });

  wrap.appendChild(svg);

  document.getElementById("algo-cards-grid").innerHTML = algos
    .map(
      (a) => `
      <div class="algo-mini-card spotlight-surface interactive-target ${a.winner ? "winner-card" : ""}" data-cursor="Compare">
        <div class="algo-mini-top">
          <strong>${a.name}</strong>
          <span class="algo-win-pill">${a.wins} ZTF Wins</span>
        </div>
        <div class="algo-mini-metrics">14-Class Mean: ${a.mean14.toFixed(4)} &bull; Survey: ${a.survey223.toFixed(4)}</div>
        <p>${a.note}</p>
      </div>
    `
    )
    .join("");
}

function renderNoiseAblation() {
  const rows = (DASHBOARD.noise_ablation || []).filter((r) => r.anomaly_class === ACTIVE_ABLATION_CLS);
  const tbody = document.getElementById("ablation-table-body");
  const wrap = document.getElementById("ablation-chart-wrap");
  if (!rows.length) {
    tbody.innerHTML = "";
    wrap.innerHTML = "";
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
      const liftCls = r.delta_mcif_adaptive >= 0 ? "lift-pos" : "lift-neg";
      const liftStr = `${r.delta_mcif_adaptive >= 0 ? "+" : ""}${r.delta_mcif_adaptive.toFixed(4)}`;
      return `
        <tr>
          <td><strong>${r.condition}</strong></td>
          <td>${r.before_mcif_adaptive.toFixed(4)}</td>
          <td><strong>${r.after_mcif_adaptive.toFixed(4)}</strong></td>
          <td class="${liftCls}">${liftStr}</td>
          <td>${r.before_best.toFixed(4)}</td>
          <td><strong>${r.after_best.toFixed(4)}</strong></td>
        </tr>
      `;
    })
    .join("");

  wrap.innerHTML = "";
  const W = 540;
  const H = 264;
  const pad = { l: 48, r: 20, t: 32, b: 56 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const yScale = (v) => pad.t + plotH - ((v - 0.15) / 0.9) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("rect", { x: pad.l, y: 8, width: 10, height: 10, rx: 2, fill: "#6a5856" }));
  svg.appendChild(svgEl("text", { x: pad.l + 15, y: 17, "font-size": 10.5, fill: "#cbbab5", "font-weight": 600 }, "Before (Clean-Only GRU)"));
  svg.appendChild(svgEl("rect", { x: pad.l + 175, y: 8, width: 10, height: 10, rx: 2, fill: "#b53d4e" }));
  svg.appendChild(svgEl("text", { x: pad.l + 190, y: 17, "font-size": 10.5, fill: "#f4ece8", "font-weight": 700 }, "After (Noise & Dropout-Augmented GRU)"));

  for (const tick of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = yScale(tick);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10, fill: "#9e8884" }, tick.toFixed(1)));
  }

  const slotW = plotW / rows.length;
  const barW = Math.min(24, slotW * 0.34);
  const shortLabels = {
    "Clean Baseline": "Clean",
    "40% Cadence Dropout": "40% Drop",
    "60% Cadence Dropout": "60% Drop",
    "2.0x Photometric Noise": "2x Noise",
    "3.0x Photometric Noise": "3x Noise",
    "100% Missing Redshift": "No z",
  };

  rows.forEach((r, i) => {
    const cx = pad.l + slotW * (i + 0.5);
    const yBefore = yScale(r.before_mcif_adaptive);
    const yAfter = yScale(r.after_mcif_adaptive);
    const yBase = yScale(0.15);

    const b1 = svgEl("rect", { x: cx - barW - 2, y: yBefore, width: barW, height: Math.max(2, yBase - yBefore), rx: 3, fill: "#6a5856", class: "svg-interactive-bar" });
    const b2 = svgEl("rect", { x: cx + 2, y: yAfter, width: barW, height: Math.max(2, yBase - yAfter), rx: 3, fill: "#b53d4e", class: "svg-interactive-bar" });
    const liftStr = `${r.delta_mcif_adaptive >= 0 ? "+" : ""}${r.delta_mcif_adaptive.toFixed(4)}`;

    bindTooltip(b1, () => `${ACTIVE_ABLATION_CLS} • ${r.condition}`, () => [["Before (MCIF+Adapt)", r.before_mcif_adaptive.toFixed(4)], ["After (MCIF+Adapt)", r.after_mcif_adaptive.toFixed(4)], ["Lift", liftStr]]);
    bindTooltip(b2, () => `${ACTIVE_ABLATION_CLS} • ${r.condition}`, () => [["After (MCIF+Adapt)", r.after_mcif_adaptive.toFixed(4)], ["Before (MCIF+Adapt)", r.before_mcif_adaptive.toFixed(4)], ["Lift", liftStr]]);

    svg.appendChild(b1);
    svg.appendChild(b2);

    svg.appendChild(svgEl("text", { x: cx - barW / 2 - 2, y: yBefore - 4, "text-anchor": "middle", "font-size": 8.8, fill: "#9e8884", "font-weight": 600 }, r.before_mcif_adaptive.toFixed(2)));
    svg.appendChild(svgEl("text", { x: cx + barW / 2 + 2, y: yAfter - 4, "text-anchor": "middle", "font-size": 8.8, fill: "#f0cdd1", "font-weight": 700 }, r.after_mcif_adaptive.toFixed(2)));

    svg.appendChild(svgEl("text", { x: cx, y: H - 24, "text-anchor": "middle", "font-size": 9.5, fill: "#cbbab5", "font-weight": 600 }, shortLabels[r.condition] || r.condition));
  });

  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#cbbab5", "font-weight": 600 }, "MCIF + Adaptive AUROC"));
  wrap.appendChild(svg);
}

/* --------------------------------------------------------------------------
   4. 14-Class Real ZTF Benchmark Chart & Table (With Cross-Highlight)
   -------------------------------------------------------------------------- */
function renderBenchmarkSection() {
  const rows =
    ACTIVE_BENCH_CAT === "All"
      ? DASHBOARD.benchmark
      : DASHBOARD.benchmark.filter((r) => r.category === ACTIVE_BENCH_CAT);

  const tbody = document.getElementById("benchmark-table-body");
  tbody.innerHTML = rows
    .map((r) => {
      const top = Math.max(r.global_if, r.global_lof, r.mcif, r.mclof, r.mcif_adaptive);
      const fmt = (val) => (Math.abs(val - top) < 1e-6 ? `<td class="cell-win">${val.toFixed(4)}</td>` : `<td>${val.toFixed(4)}</td>`);
      return `
        <tr data-bench-cls="${r.anomaly_class}" data-clickable-row="true" data-cursor="Highlight">
          <td><strong>${r.anomaly_class}</strong></td>
          <td>${r.category}</td>
          ${fmt(r.global_if)}
          ${fmt(r.global_lof)}
          ${fmt(r.mcif)}
          ${fmt(r.mclof)}
          ${fmt(r.mcif_adaptive)}
          <td><strong>${r.best_model}</strong></td>
        </tr>
      `;
    })
    .join("");

  const wrap = document.getElementById("benchmark-chart-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const rowH = 26;
  const pad = { l: 84, r: 44, t: 28, b: 28 };
  const H = pad.t + pad.b + rows.length * rowH;
  const plotW = W - pad.l - pad.r;
  const xScale = (v) => pad.l + ((Math.max(0.3, v) - 0.3) / 0.72) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("text", { x: pad.l, y: 15, "font-size": 10.5, fill: "#df8691", "font-weight": 700 }, "Crimson: Best Overall Model AUROC"));
  svg.appendChild(svgEl("text", { x: pad.l + 218, y: 15, "font-size": 10.5, fill: "#9e8884", "font-weight": 600 }, "Ash: Global IF Baseline"));

  for (const tick of [0.4, 0.6, 0.8, 1.0]) {
    const x = xScale(tick);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "rgba(226,172,178,0.10)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10, fill: "#9e8884" }, tick.toFixed(1)));
  }

  const barMap = new Map();

  rows.forEach((r, idx) => {
    const y = pad.t + idx * rowH;
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 16, "text-anchor": "end", "font-size": 10.5, fill: "#f4ece8", "font-weight": 600 }, r.anomaly_class));

    const wGif = Math.max(2, xScale(r.global_if) - pad.l);
    const barGif = svgEl("rect", { x: pad.l, y: y + 13, width: wGif, height: 8, rx: 3, fill: "#625250", class: "svg-interactive-bar" });

    const wBest = Math.max(2, xScale(r.best_auroc) - pad.l);
    const barBest = svgEl("rect", { x: pad.l, y: y + 4, width: wBest, height: 8, rx: 3, fill: "#b53d4e", class: "svg-interactive-bar" });

    const tipRows = () => [
      ["Winner", `${r.best_model} (${r.best_auroc.toFixed(4)})`],
      ["Global IF", r.global_if.toFixed(4)],
      ["Category", r.category],
    ];
    bindTooltip(barBest, () => `${r.anomaly_class} Benchmark`, tipRows);
    bindTooltip(barGif, () => `${r.anomaly_class} Benchmark`, tipRows);

    svg.appendChild(barGif);
    svg.appendChild(barBest);
    svg.appendChild(svgEl("text", { x: pad.l + wBest + 6, y: y + 14, "font-size": 9.8, fill: "#f0d3d7", "font-weight": 700 }, r.best_auroc.toFixed(3)));

    barMap.set(r.anomaly_class, barBest);
  });

  tbody.querySelectorAll("tr[data-bench-cls]").forEach((tr) => {
    const cls = tr.dataset.benchCls;
    tr.addEventListener("mouseenter", () => {
      tr.classList.add("row-highlighted");
      const bar = barMap.get(cls);
      if (bar) bar.setAttribute("fill", "#cfa06c");
    });
    tr.addEventListener("mouseleave", () => {
      tr.classList.remove("row-highlighted");
      const bar = barMap.get(cls);
      if (bar) bar.setAttribute("fill", "#b53d4e");
    });
  });

  wrap.appendChild(svg);
}

/* --------------------------------------------------------------------------
   5. Figures Gallery & Lightbox
   -------------------------------------------------------------------------- */
function renderFigures() {
  const grid = document.getElementById("figures-grid");
  grid.innerHTML = DASHBOARD.figures
    .map(
      (fig, idx) => `
      <article class="figure-card glass-plate spotlight-surface interactive-target" data-idx="${idx}" data-cursor="Zoom" tabindex="0">
        <div class="figure-thumb-wrap">
          <div class="figure-thumb-frame">
            <img src="/figures/${fig.filename}" alt="${fig.title}" loading="lazy" />
            <span class="figure-inspect-pill">Inspect 300 DPI &#8599;</span>
          </div>
        </div>
        <div class="figure-card-body">
          <h3>${fig.title}</h3>
          <p>${fig.caption}</p>
        </div>
      </article>
    `
    )
    .join("");

  const modal = document.getElementById("lightbox");
  const openModal = (idx) => {
    const fig = DASHBOARD.figures[idx];
    if (!fig) return;
    document.getElementById("lightbox-title").textContent = fig.title;
    document.getElementById("lightbox-img").src = `/figures/${fig.filename}`;
    document.getElementById("lightbox-img").alt = fig.title;
    document.getElementById("lightbox-caption").textContent = fig.caption;
    modal.classList.remove("hidden");
  };

  grid.querySelectorAll(".figure-card").forEach((card) => {
    card.addEventListener("click", () => openModal(Number(card.dataset.idx)));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openModal(Number(card.dataset.idx));
      }
    });
  });

  const closeModal = () => {
    modal.classList.add("hidden");
    const ring = document.getElementById("cursor-ring");
    if (ring) ring.classList.remove("is-clickable", "has-label");
  };

  document.getElementById("lightbox-close").addEventListener("click", closeModal);
  modal.querySelector(".lightbox-backdrop").addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });
}

function setupTabs() {
  document.querySelectorAll("#stress-tabs .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#stress-tabs .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_STRESS_TYPE = btn.dataset.type;
      renderStressChart();
    });
  });

  document.querySelectorAll("#ablation-class-tabs .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#ablation-class-tabs .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_ABLATION_CLS = btn.dataset.cls;
      renderNoiseAblation();
    });
  });

  document.querySelectorAll("#category-tabs .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#category-tabs .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_BENCH_CAT = btn.dataset.cat;
      renderBenchmarkSection();
    });
  });
}

async function init() {
  initPointerEffects();
  initCosmosCanvas();
  initScrollAndStepUX();

  const res = await fetch("/api/dashboard");
  DASHBOARD = await res.json();

  renderObjectSelector();
  setupStreamControls();
  setupWhatIfSandbox();
  setupCustomTransientPanel();
  setupTriageFeed();
  renderStreamingCharts();
  renderImbalancedTable();
  setupTabs();
  renderStressChart();
  renderAlgorithmComparison();
  renderNoiseAblation();
  renderBenchmarkSection();
  renderFigures();
  pollLiveEngineStatus();
}

init();
