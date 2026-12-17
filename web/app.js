let DASHBOARD = null;
let SELECTED_EVENT_ID = null;
let CURRENT_DAY = 70;
let PLAY_TIMER = null;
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
    stopPlayback();
    renderStreamingCharts();
  });
}

function renderStreamingCharts() {
  const ev = DASHBOARD.stream_events.find((x) => x.event_id === SELECTED_EVENT_ID);
  if (!ev) return;

  document.getElementById("current-day-label").textContent = formatDay(CURRENT_DAY);
  document.getElementById("day-slider").value = CURRENT_DAY;

  renderLightCurveSVG(ev);
  renderScoreCurveSVG(ev);
  renderStatusStrip(ev);
}

function renderLightCurveSVG(ev) {
  const wrap = document.getElementById("light-curve-svg-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const H = 260;
  const pad = { l: 50, r: 18, t: 18, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const visibleObs = ev.observations.filter((o) => o.day <= CURRENT_DAY);
  const allFluxes = ev.observations.map((o) => o.flux);
  const minF = Math.min(0, ...allFluxes) - 0.15;
  const maxF = Math.max(1.0, ...allFluxes) * 1.12;

  const xScale = (day) => pad.l + ((day + 30) / 100) * plotW;
  const yScale = (flux) => pad.t + plotH - ((flux - minF) / (maxF - minF)) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  // Grid & axes
  for (const d of [-30, -15, 0, 15, 30, 50, 70]) {
    const x = xScale(d);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + plotH, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10.5, fill: "#5a6e91" }, d >= 0 ? `+${d}d` : `${d}d`));
  }

  for (let i = 0; i <= 4; i++) {
    const val = minF + (i / 4) * (maxF - minF);
    const y = yScale(val);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#5a6e91" }, val.toFixed(1)));
  }

  // Trigger (Day 0) & Peak markers (place labels on opposite sides so fast peaks never overlap Trigger)
  const xZero = xScale(0);
  svg.appendChild(svgEl("line", { x1: xZero, y1: pad.t, x2: xZero, y2: pad.t + plotH, stroke: "#64748b", "stroke-dasharray": "4,3", "stroke-width": 1.3 }));
  svg.appendChild(svgEl("text", { x: xZero - 5, y: pad.t + 12, "text-anchor": "end", "font-size": 10, fill: "#475569", "font-weight": 600 }, "Trigger"));

  const xPeak = xScale(ev.peak_day);
  const peakAnchorRight = xPeak > W - 85;
  svg.appendChild(svgEl("line", { x1: xPeak, y1: pad.t, x2: xPeak, y2: pad.t + plotH, stroke: "#d97706", "stroke-dasharray": "3,3", "stroke-width": 1.3 }));
  svg.appendChild(svgEl("text", { x: peakAnchorRight ? xPeak - 5 : xPeak + 5, y: pad.t + 12, "text-anchor": peakAnchorRight ? "end" : "start", "font-size": 10, fill: "#b45309", "font-weight": 600 }, `Peak (${ev.peak_day.toFixed(1)}d)`));

  // Unobserved future curve hint
  if (ev.observations.length > 1) {
    const ghostD = ev.observations
      .map((o, i) => `${i === 0 ? "M" : "L"}${xScale(o.day).toFixed(1)},${yScale(o.flux).toFixed(1)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: ghostD, fill: "none", stroke: "#cbd5e1", "stroke-width": 1.4, "stroke-dasharray": "3,3" }));
  }

  // Observed trajectory so far
  if (visibleObs.length > 1) {
    const pathD = visibleObs
      .map((o, i) => `${i === 0 ? "M" : "L"}${xScale(o.day).toFixed(1)},${yScale(o.flux).toFixed(1)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#1d4ed8", "stroke-width": 2.3 }));
  }

  for (const o of visibleObs) {
    svg.appendChild(svgEl("circle", { cx: xScale(o.day), cy: yScale(o.flux), r: 3.4, fill: "#1d4ed8", stroke: "#ffffff", "stroke-width": 1 }));
  }

  // Current day cursor
  const xCur = xScale(CURRENT_DAY);
  svg.appendChild(svgEl("line", { x1: xCur, y1: pad.t, x2: xCur, y2: pad.t + plotH, stroke: "#0a1f44", "stroke-width": 1.4, opacity: 0.45 }));

  // Axis label
  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#334155", "font-weight": 600 }, "Scaled Flux (f)"));
  wrap.appendChild(svg);
}

function renderScoreCurveSVG(ev) {
  const wrap = document.getElementById("score-curve-svg-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const H = 260;
  const pad = { l: 50, r: 18, t: 18, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const thresholdZ = DASHBOARD.model_accuracy.streaming_threshold_z;
  const visiblePts = ev.points.filter((p) => p.day <= CURRENT_DAY);
  const allZ = ev.points.map((p) => p.adaptive_z);
  const minZ = Math.min(-1.2, ...allZ) - 0.3;
  const maxZ = Math.max(thresholdZ + 0.8, ...allZ) + 0.3;

  const xScale = (day) => pad.l + ((day + 30) / 100) * plotW;
  const yScale = (z) => pad.t + plotH - ((z - minZ) / (maxZ - minZ)) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  for (const d of [-30, -15, 0, 15, 30, 50, 70]) {
    const x = xScale(d);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + plotH, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10.5, fill: "#5a6e91" }, d >= 0 ? `+${d}d` : `${d}d`));
  }

  for (let i = 0; i <= 4; i++) {
    const val = minZ + (i / 4) * (maxZ - minZ);
    const y = yScale(val);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#5a6e91" }, val.toFixed(1)));
  }

  // Danger zone above threshold
  const yThresh = yScale(thresholdZ);
  svg.appendChild(svgEl("rect", { x: pad.l, y: pad.t, width: plotW, height: Math.max(0, yThresh - pad.t), fill: "#fee2e2", opacity: 0.35 }));
  svg.appendChild(svgEl("line", { x1: pad.l, y1: yThresh, x2: pad.l + plotW, y2: yThresh, stroke: "#dc2626", "stroke-dasharray": "5,4", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: pad.l + 6, y: yThresh - 5, "font-size": 10, fill: "#b91c1c", "font-weight": 700 }, `Threshold z = +${thresholdZ.toFixed(2)}`));

  const xZero = xScale(0);
  svg.appendChild(svgEl("line", { x1: xZero, y1: pad.t, x2: xZero, y2: pad.t + plotH, stroke: "#64748b", "stroke-dasharray": "4,3", "stroke-width": 1.3 }));

  if (visiblePts.length > 1) {
    const pathD = visiblePts
      .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.day).toFixed(1)},${yScale(p.adaptive_z).toFixed(1)}`)
      .join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#0a1f44", "stroke-width": 2.3 }));
  }

  const lastPt = visiblePts[visiblePts.length - 1];
  if (lastPt) {
    svg.appendChild(
      svgEl("circle", {
        cx: xScale(lastPt.day),
        cy: yScale(lastPt.adaptive_z),
        r: 4.5,
        fill: lastPt.is_flagged ? "#dc2626" : "#0f766e",
        stroke: "#ffffff",
        "stroke-width": 1.5,
      })
    );
  }

  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#334155", "font-weight": 600 }, "Adaptive z-Score"));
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
  const H = 230;
  const pad = { l: 48, r: 22, t: 22, b: 36 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const xScale = (i) => pad.l + (i / Math.max(1, levels.length - 1)) * plotW;
  const yScale = (v) => pad.t + plotH - ((v - 0.2) / 0.85) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

  for (const v of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = yScale(v);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#5a6e91" }, v.toFixed(1)));
  }

  levels.forEach((lvl, i) => {
    const x = xScale(i);
    svg.appendChild(svgEl("text", { x, y: H - 12, "text-anchor": "middle", "font-size": 10, fill: "#475569" }, lvl.replace("_missing", "")));
  });

  const seriesMeta = [
    { cls: "SLSN", color: "#1d4ed8" },
    { cls: "Kilonova", color: "#dc2626" },
  ];

  for (const { cls, color } of seriesMeta) {
    const vals = rowsByClass[cls];
    const pathD = vals.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i).toFixed(1)},${yScale(v).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: color, "stroke-width": 2.4 }));
    vals.forEach((v, i) => {
      svg.appendChild(svgEl("circle", { cx: xScale(i), cy: yScale(v), r: 4, fill: color, stroke: "#ffffff", "stroke-width": 1.3 }));
    });
  }

  // Inline legend
  svg.appendChild(svgEl("circle", { cx: pad.l + 12, cy: 14, r: 4, fill: "#1d4ed8" }));
  svg.appendChild(svgEl("text", { x: pad.l + 20, y: 17.5, "font-size": 10.5, fill: "#0f1f3d", "font-weight": 600 }, "SLSN (Best AUROC)"));
  svg.appendChild(svgEl("circle", { cx: pad.l + 150, cy: 14, r: 4, fill: "#dc2626" }));
  svg.appendChild(svgEl("text", { x: pad.l + 158, y: 17.5, "font-size": 10.5, fill: "#0f1f3d", "font-weight": 600 }, "Kilonova (Best AUROC)"));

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
      color: "#0f766e",
      winner: true,
      note: "Top 14-class mean AUROC; excels on multi-cluster periodic stars (CEP, DSCT, E, RRL).",
    },
    {
      name: "MCIF + Adaptive",
      mean14: avg("mcif_adaptive"),
      survey223: 0.9180,
      wins: wins("MCIF+Adapt"),
      color: "#1d4ed8",
      winner: false,
      note: "Normalizes scores per class variance; wins Blazar & LPV (0.9840) and lifts subtle CaRTs.",
    },
    {
      name: "Global IF",
      mean14: avg("global_if"),
      survey223: 0.8972,
      wins: wins("Global IF"),
      color: "#0284c7",
      winner: false,
      note: "Strong on bright/distinct outliers like CV/Nova (0.9521) and YSO (0.8627).",
    },
    {
      name: "Global LOF",
      mean14: avg("global_lof"),
      survey223: 0.9594,
      wins: wins("Global LOF"),
      color: "#d97706",
      winner: false,
      note: "Density-based reachability wins diffuse SLSN (0.6960) & AGN (0.6013) + 223:1 survey.",
    },
    {
      name: "MCLOF (Extension)",
      mean14: avg("mclof"),
      survey223: 0.9594,
      wins: wins("MCLOF"),
      color: "#6366f1",
      winner: false,
      note: "Matches top 0.9594 AUROC & 92.6% Recall on 223:1 latent space; sensitive to sparse tabular ZTF.",
    },
  ];

  // SVG grouped horizontal bar chart: 14-Class Real Mean AUROC vs 223:1 Survey AUROC
  const wrap = document.getElementById("algo-compare-svg-wrap");
  wrap.innerHTML = "";
  const W = 540;
  const H = 250;
  const pad = { l: 122, r: 46, t: 32, b: 30 };
  const plotW = W - pad.l - pad.r;
  const rowH = (H - pad.t - pad.b) / algos.length;
  const xScale = (v) => pad.l + (Math.max(0.4, v) - 0.4) / 0.62 * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("text", { x: pad.l, y: 15, "font-size": 10.5, fill: "#0a1f44", "font-weight": 700 }, "Dark Blue: 14-Class Real ZTF Mean AUROC"));
  svg.appendChild(svgEl("text", { x: pad.l + 225, y: 15, "font-size": 10.5, fill: "#0284c7", "font-weight": 700 }, "Sky Blue: 223:1 Survey AUROC"));

  for (const tick of [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
    const x = xScale(tick);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10, fill: "#5a6e91" }, tick.toFixed(1)));
  }

  algos.forEach((a, i) => {
    const y = pad.t + i * rowH;
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 20, "text-anchor": "end", "font-size": 10.5, fill: "#0f1f3d", "font-weight": 600 }, a.name));

    const w14 = Math.max(4, xScale(a.mean14) - pad.l);
    svg.appendChild(svgEl("rect", { x: pad.l, y: y + 6, width: w14, height: 10, rx: 3, fill: "#0a1f44" }));
    svg.appendChild(svgEl("text", { x: pad.l + w14 + 5, y: y + 14.5, "font-size": 9.5, fill: "#0a1f44", "font-weight": 700 }, a.mean14.toFixed(4)));

    const w223 = Math.max(4, xScale(a.survey223) - pad.l);
    svg.appendChild(svgEl("rect", { x: pad.l, y: y + 19, width: w223, height: 10, rx: 3, fill: "#0284c7" }));
    svg.appendChild(svgEl("text", { x: pad.l + w223 + 5, y: y + 27.5, "font-size": 9.5, fill: "#0369a1", "font-weight": 700 }, a.survey223.toFixed(4)));
  });

  wrap.appendChild(svg);

  // Summary mini cards
  document.getElementById("algo-cards-grid").innerHTML = algos
    .map(
      (a) => `
      <div class="algo-mini-card ${a.winner ? "winner-card" : ""}">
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
  const H = 260;
  const pad = { l: 48, r: 20, t: 32, b: 56 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const yScale = (v) => pad.t + plotH - ((v - 0.15) / 0.90) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("rect", { x: pad.l, y: 8, width: 10, height: 10, rx: 2, fill: "#94a3b8" }));
  svg.appendChild(svgEl("text", { x: pad.l + 15, y: 17, "font-size": 10.5, fill: "#475569", "font-weight": 600 }, "Before (Clean-Only GRU)"));
  svg.appendChild(svgEl("rect", { x: pad.l + 175, y: 8, width: 10, height: 10, rx: 2, fill: "#1d4ed8" }));
  svg.appendChild(svgEl("text", { x: pad.l + 190, y: 17, "font-size": 10.5, fill: "#0a1f44", "font-weight": 700 }, "After (Noise & Dropout-Augmented GRU)"));

  for (const tick of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const y = yScale(tick);
    svg.appendChild(svgEl("line", { x1: pad.l, y1: y, x2: pad.l + plotW, y2: y, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10, fill: "#5a6e91" }, tick.toFixed(1)));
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

    svg.appendChild(svgEl("rect", { x: cx - barW - 2, y: yBefore, width: barW, height: Math.max(2, yBase - yBefore), rx: 3, fill: "#94a3b8" }));
    svg.appendChild(svgEl("rect", { x: cx + 2, y: yAfter, width: barW, height: Math.max(2, yBase - yAfter), rx: 3, fill: "#1d4ed8" }));

    svg.appendChild(svgEl("text", { x: cx - barW / 2 - 2, y: yBefore - 4, "text-anchor": "middle", "font-size": 8.8, fill: "#475569", "font-weight": 600 }, r.before_mcif_adaptive.toFixed(2)));
    svg.appendChild(svgEl("text", { x: cx + barW / 2 + 2, y: yAfter - 4, "text-anchor": "middle", "font-size": 8.8, fill: "#1d4ed8", "font-weight": 700 }, r.after_mcif_adaptive.toFixed(2)));

    svg.appendChild(svgEl("text", { x: cx, y: H - 24, "text-anchor": "middle", "font-size": 9.5, fill: "#334155", "font-weight": 600 }, shortLabels[r.condition] || r.condition));
  });

  svg.appendChild(svgEl("text", { x: 14, y: pad.t + plotH / 2, transform: `rotate(-90 14 ${pad.t + plotH / 2})`, "text-anchor": "middle", "font-size": 10.5, fill: "#334155", "font-weight": 600 }, "MCIF + Adaptive AUROC"));
  wrap.appendChild(svg);
}

/* --------------------------------------------------------------------------
   4. 14-Class Real ZTF Benchmark Chart & Table
-------------------------------------------------------------------------- */
function renderBenchmarkSection() {
  const rows =
    ACTIVE_BENCH_CAT === "All"
      ? DASHBOARD.benchmark
      : DASHBOARD.benchmark.filter((r) => r.category === ACTIVE_BENCH_CAT);

  // Render Table
  const tbody = document.getElementById("benchmark-table-body");
  tbody.innerHTML = rows
    .map((r) => {
      const top = Math.max(r.global_if, r.global_lof, r.mcif, r.mclof, r.mcif_adaptive);
      const fmt = (val) => (Math.abs(val - top) < 1e-6 ? `<td class="cell-win">${val.toFixed(4)}</td>` : `<td>${val.toFixed(4)}</td>`);
      return `
        <tr>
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

  // Render Horizontal Bar Chart (MCIF vs Best Global)
  const wrap = document.getElementById("benchmark-chart-wrap");
  wrap.innerHTML = "";

  const W = 540;
  const rowH = 26;
  const pad = { l: 82, r: 44, t: 28, b: 28 };
  const H = pad.t + pad.b + rows.length * rowH;
  const plotW = W - pad.l - pad.r;
  const xScale = (v) => pad.l + (Math.max(0.3, v) - 0.3) / 0.72 * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  svg.appendChild(svgEl("text", { x: pad.l, y: 15, "font-size": 10.5, fill: "#1d4ed8", "font-weight": 700 }, "Blue: Best Overall Model AUROC"));
  svg.appendChild(svgEl("text", { x: pad.l + 210, y: 15, "font-size": 10.5, fill: "#64748b", "font-weight": 600 }, "Gray: Global IF Baseline"));

  for (const tick of [0.4, 0.6, 0.8, 1.0]) {
    const x = xScale(tick);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "#e5edf9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10, fill: "#5a6e91" }, tick.toFixed(1)));
  }

  rows.forEach((r, idx) => {
    const y = pad.t + idx * rowH;
    svg.appendChild(svgEl("text", { x: pad.l - 8, y: y + 16, "text-anchor": "end", "font-size": 10.5, fill: "#0f1f3d", "font-weight": 600 }, r.anomaly_class));

    // Global IF bar
    const wGif = Math.max(2, xScale(r.global_if) - pad.l);
    svg.appendChild(svgEl("rect", { x: pad.l, y: y + 13, width: wGif, height: 8, rx: 3, fill: "#94a3b8" }));

    // Best AUROC bar
    const wBest = Math.max(2, xScale(r.best_auroc) - pad.l);
    svg.appendChild(svgEl("rect", { x: pad.l, y: y + 4, width: wBest, height: 8, rx: 3, fill: "#1d4ed8" }));

    svg.appendChild(svgEl("text", { x: pad.l + wBest + 6, y: y + 14, "font-size": 9.8, fill: "#0a1f44", "font-weight": 700 }, r.best_auroc.toFixed(3)));
  });

  wrap.appendChild(svg);
}

/* --------------------------------------------------------------------------
   4. Figures Gallery & Lightbox
-------------------------------------------------------------------------- */
function renderFigures() {
  const grid = document.getElementById("figures-grid");
  grid.innerHTML = DASHBOARD.figures
    .map(
      (fig, idx) => `
      <article class="figure-card" data-idx="${idx}" tabindex="0">
        <img src="/figures/${fig.filename}" alt="${fig.title}" loading="lazy" />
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

  document.getElementById("lightbox-close").addEventListener("click", () => modal.classList.add("hidden"));
  modal.querySelector(".lightbox-backdrop").addEventListener("click", () => modal.classList.add("hidden"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") modal.classList.add("hidden");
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
  const res = await fetch("/api/dashboard");
  DASHBOARD = await res.json();

  renderObjectSelector();
  setupStreamControls();
  renderStreamingCharts();
  renderImbalancedTable();
  setupTabs();
  renderStressChart();
  renderAlgorithmComparison();
  renderNoiseAblation();
  renderBenchmarkSection();
  renderFigures();
}

init();
