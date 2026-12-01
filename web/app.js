const state = {
  overview: null,
  scenarios: [],
  history: [],
  activeScenarioId: "latest",
  selectedDate: null,
  selectedModel: "svm",
  chartLimit: 120,
  chartPoints: [],
  predictTimer: null,
};

const SLIDER_KEYS = [
  "rsi_14",
  "macd",
  "macd_signal",
  "close",
  "ma_20",
  "volatility_10",
  "bb_position",
  "roc_5",
  "volume_spike",
  "threshold",
];

const API_BASE =
  window.location.protocol === "file:" || window.location.port !== "8000"
    ? "http://127.0.0.1:8000"
    : "";

async function apiGet(url) {
  const res = await fetch(`${API_BASE}${url}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(`${API_BASE}${url}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function setStatus(ok, text) {
  const pill = document.getElementById("apiStatusPill");
  const label = document.getElementById("apiStatusText");
  pill.classList.toggle("error", !ok);
  label.textContent = text;
}

function syncFieldValue(key, val) {
  const rangeEl = document.getElementById(`inp_${key}`);
  const numEl = document.getElementById(`num_${key}`);
  if (!rangeEl || !numEl || val === undefined || val === null) return;
  rangeEl.value = val;
  numEl.value = val;
}

function getInputPayload() {
  const features = {};
  for (const key of SLIDER_KEYS) {
    if (key === "threshold") continue;
    const numEl = document.getElementById(`num_${key}`);
    if (numEl && numEl.value !== "") {
      const parsed = parseFloat(numEl.value);
      if (Number.isFinite(parsed)) {
        features[key] = parsed;
      }
    }
  }
  const rawThreshold = parseFloat(document.getElementById("num_threshold").value || "0.50");
  const threshold = Number.isFinite(rawThreshold) ? rawThreshold : 0.50;
  return {
    model: document.getElementById("modelSelect").value,
    threshold,
    date: state.selectedDate,
    features,
  };
}

function applyFeatureSet(featMap, sourceDate = null) {
  state.selectedDate = sourceDate;
  for (const key of SLIDER_KEYS) {
    if (key === "threshold") continue;
    if (featMap[key] !== undefined) {
      syncFieldValue(key, featMap[key]);
    }
  }
  if (sourceDate) {
    document.getElementById("dateSelect").value = sourceDate;
  } else {
    document.getElementById("dateSelect").value = "";
  }
}

async function runPrediction() {
  const btn = document.getElementById("predictBtn");
  try {
    if (btn) btn.disabled = true;
    const payload = getInputPayload();
    const res = await apiPost("/api/predict", payload);
    setStatus(true, "Connected • 6 Tuned Models");
    renderPredictionResult(res);
  } catch (err) {
    setStatus(false, `Prediction Error: ${err.message} (ensure server.py is running on port 8000)`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function schedulePredict() {
  clearTimeout(state.predictTimer);
  state.predictTimer = setTimeout(runPrediction, 120);
}

function renderPredictionResult(res) {
  const isUp = res.direction === "UP";
  const card = document.getElementById("verdictCard");
  card.classList.toggle("bearish", !isUp);

  document.getElementById("verdictModelName").textContent = res.selected_model_name;
  document.getElementById("verdictSourceBadge").textContent = res.source_date
    ? `Session: ${res.source_date}`
    : "Custom Market Simulation";

  const dirEl = document.getElementById("verdictDirection");
  dirEl.textContent = isUp ? "BULLISH • UP ↗" : "BEARISH • DOWN ↘";
  dirEl.className = `verdict-direction ${isUp ? "text-up" : "text-down"}`;

  const probPct = (res.prob_up * 100).toFixed(1);
  document.getElementById("verdictProb").textContent = `${probPct}%`;
  document.getElementById("confidenceLabel").textContent = `Confidence: ${res.confidence_pct}%`;
  document.getElementById("probMeterFill").style.width = `${probPct}%`;
  document.getElementById("probThresholdPin").style.left = `${(res.threshold * 100).toFixed(1)}%`;

  const actualRow = document.getElementById("actualOutcomeRow");
  if (res.actual_next_direction) {
    const hit = res.actual_next_direction === res.direction;
    actualRow.hidden = false;
    actualRow.innerHTML = `
      <span>Actual Next-Day Market Outcome: <strong class="${res.actual_next_direction === "UP" ? "text-up" : "text-down"}">${res.actual_next_direction}</strong></span>
      <span class="vote-badge ${hit ? "up" : "down"}">${hit ? "Model Hit ✓" : "Model Miss ✗"}</span>
    `;
  } else {
    actualRow.hidden = true;
  }

  document.getElementById("consensusPill").textContent =
    `${res.consensus.up_votes}/6 UP • Mean ${(res.consensus.mean_prob_up * 100).toFixed(1)}%`;

  const votesGrid = document.getElementById("modelVotesGrid");
  votesGrid.innerHTML = res.model_votes
    .map((v) => {
      const cls = v.direction === "UP" ? "up" : "down";
      const selectedCls = v.key === res.selected_model ? "selected" : "";
      return `
        <div class="vote-card ${selectedCls}">
          <div>
            <span class="vote-name">${v.name.replace(" (Tuned)", "")}</span>
            <span class="vote-meta">${v.family} • Prec ${(v.precision_benchmark * 100).toFixed(1)}%</span>
          </div>
          <span class="vote-badge ${cls}">${v.direction} ${(v.prob_up * 100).toFixed(0)}%</span>
        </div>
      `;
    })
    .join("");

  const driversList = document.getElementById("signalDriversList");
  driversList.innerHTML = res.signals
    .map(
      (d) => `
      <div class="driver-item">
        <div>
          <strong>${d.indicator}:</strong>
          <span style="color: var(--text-muted)">${d.detail}</span>
        </div>
        <span class="driver-tag ${d.signal}">${d.signal}</span>
      </div>
    `
    )
    .join("");
}

function renderOverview(data) {
  state.overview = data;
  const best = data.leaderboard[0];

  document.getElementById("kpiBestModel").textContent = best.name.replace(" (Tuned)", "");
  document.getElementById("kpiBestPrecision").textContent =
    `Precision ${(best.precision * 100).toFixed(1)}% • Acc ${(best.accuracy * 100).toFixed(1)}%`;

  document.getElementById("kpiTestSize").textContent = `${data.split.test_size} days`;
  document.getElementById("kpiTestRange").textContent = `${data.split.test_start} → ${data.split.test_end}`;
  document.getElementById("kpiFeatureCount").textContent = data.eda.feature_count;

  // Date selector
  const dateSelect = document.getElementById("dateSelect");
  dateSelect.innerHTML = `<option value="">-- Custom / Manual Sliders --</option>` +
    data.recent_dates.map((d) => `<option value="${d}">${d}</option>`).join("");

  // Leaderboard table
  const tbody = document.querySelector("#leaderboardTable tbody");
  tbody.innerHTML = data.leaderboard
    .map(
      (m, idx) => `
      <tr data-key="${m.key}" class="${idx === 0 ? "selected-row" : ""}">
        <td><strong>${m.name}</strong></td>
        <td style="color: var(--text-muted)">${m.family}</td>
        <td class="mono">${(m.accuracy * 100).toFixed(2)}%</td>
        <td class="mono"><strong style="color: var(--accent)">${(m.precision * 100).toFixed(2)}%</strong></td>
        <td class="mono">${(m.recall * 100).toFixed(2)}%</td>
        <td class="mono">${(m.f1 * 100).toFixed(2)}%</td>
        <td class="mono">${m.roc_auc.toFixed(3)}</td>
        <td class="params-cell">${Object.entries(m.best_params).map(([k, v]) => `${k}=${v}`).join(", ")}</td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((row) => {
    row.addEventListener("click", () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected-row"));
      row.classList.add("selected-row");
      const m = data.leaderboard.find((item) => item.key === row.dataset.key);
      if (m) renderConfusionMatrix(m);
    });
  });

  renderConfusionMatrix(best);

  // Precision ranking mini bars
  const maxPrec = Math.max(...data.leaderboard.map((m) => m.precision), 0.7);
  document.getElementById("precisionBarChart").innerHTML =
    `<span class="field-label" style="margin-top:4px">Precision Ranking (Best → Worst)</span>` +
    data.leaderboard
      .map(
        (m) => `
        <div class="hbar-row">
          <span>${m.name.replace(" (Tuned)", "")}</span>
          <div class="hbar-track"><div class="hbar-fill" style="width:${(m.precision / maxPrec) * 100}%"></div></div>
          <span class="mono">${(m.precision * 100).toFixed(1)}%</span>
        </div>
      `
      )
      .join("");

  // EDA RSI Zones
  const zones = data.eda.rsi_zones;
  document.getElementById("rsiZonesGrid").innerHTML = [
    { label: "Oversold (RSI ≤ 30)", data: zones.oversold, cls: "text-up" },
    { label: "Neutral (RSI 40–60)", data: zones.neutral, cls: "" },
    { label: "Overbought (RSI ≥ 70)", data: zones.overbought, cls: "text-down" },
  ]
    .map(
      (z) => `
      <div class="rsi-zone-card">
        <div>
          <div style="font-weight:600; font-size:0.86rem">${z.label}</div>
          <div style="font-size:0.75rem; color:var(--text-dim)">${z.data.count} historical sessions</div>
        </div>
        <strong class="${z.cls}">${z.data.up_rate}% UP</strong>
      </div>
    `
    )
    .join("");

  // Importance bars
  const maxImp = Math.max(...data.feature_importances.map((f) => f.importance), 0.05);
  document.getElementById("importanceBars").innerHTML = data.feature_importances
    .slice(0, 8)
    .map(
      (f) => `
      <div class="hbar-row">
        <span class="mono" style="font-size:0.73rem">${f.feature}</span>
        <div class="hbar-track"><div class="hbar-fill" style="width:${(f.importance / maxImp) * 100}%"></div></div>
        <span class="mono">${(f.importance * 100).toFixed(1)}%</span>
      </div>
    `
    )
    .join("");

  // Correlation bars
  const maxCorr = Math.max(...data.eda.top_correlations.map((c) => c.abs_corr), 0.1);
  document.getElementById("correlationBars").innerHTML = data.eda.top_correlations
    .slice(0, 8)
    .map(
      (c) => `
      <div class="hbar-row">
        <span class="mono" style="font-size:0.73rem">${c.feature}</span>
        <div class="hbar-track"><div class="hbar-fill" style="width:${(c.abs_corr / maxCorr) * 100}%"></div></div>
        <span class="mono">${c.abs_corr.toFixed(3)}</span>
      </div>
    `
    )
    .join("");

  // Team
  document.getElementById("projectInstitution").textContent =
    `${data.project.institution} • Dept. of ${data.project.department}`;
  document.getElementById("projectCourse").textContent =
    `Course: ${data.project.course} • ${data.project.period}`;

  document.getElementById("teamGrid").innerHTML = data.team
    .map(
      (m) => `
      <div class="member-card">
        <div class="member-avatar">${m.name.slice(0, 2).toUpperCase()}</div>
        <h3 class="member-name">${m.name}</h3>
        <span class="member-roll">${m.roll_number}</span>
        <p class="member-role">${m.role}</p>
      </div>
    `
    )
    .join("");
}

function renderConfusionMatrix(model) {
  document.getElementById("cmTitle").textContent = `${model.name} — Test Diagnostics`;
  const cm = model.confusion_matrix;
  document.getElementById("confusionMatrixGrid").innerHTML = `
    <div class="cm-cell"><strong class="text-up">${cm.tp}</strong><span>True Positives (Hit UP)</span></div>
    <div class="cm-cell"><strong class="text-down">${cm.fp}</strong><span>False Positives (False UP)</span></div>
    <div class="cm-cell"><strong style="color:var(--warn)">${cm.fn}</strong><span>False Negatives (Missed UP)</span></div>
    <div class="cm-cell"><strong style="color:var(--accent)">${cm.tn}</strong><span>True Negatives (Hit DOWN)</span></div>
  `;
}

function renderScenarios(scenarios) {
  state.scenarios = scenarios;
  const wrap = document.getElementById("scenarioPills");
  wrap.innerHTML = scenarios
    .map(
      (s, i) => `
      <button type="button" class="preset-pill ${i === 0 ? "active" : ""}" data-id="${s.id}" title="${s.description}">
        ${s.label}
      </button>
    `
    )
    .join("");

  wrap.querySelectorAll(".preset-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      wrap.querySelectorAll(".preset-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const found = state.scenarios.find((s) => s.id === btn.dataset.id);
      if (found) {
        applyFeatureSet(found.features, found.date || null);
        runPrediction();
      }
    });
  });

  if (scenarios.length > 0) {
    applyFeatureSet(scenarios[0].features, scenarios[0].date || null);
  }
}

function drawPriceChart() {
  const canvas = document.getElementById("priceChart");
  const rows = state.history;
  if (!canvas || !rows.length) return;

  const dpr = window.devicePixelRatio || 1;
  const width = canvas.parentElement.clientWidth;
  const height = 340;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.height = `${height}px`;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 20, right: 20, bottom: 32, left: 64 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const showMa = document.getElementById("toggleMa20").checked;
  const showSignals = document.getElementById("toggleSignals").checked;

  const values = rows.flatMap((r) => (showMa ? [r.close, r.ma_20] : [r.close]));
  const minVal = Math.min(...values) * 0.994;
  const maxVal = Math.max(...values) * 1.006;

  const xAt = (i) => pad.left + (i / Math.max(rows.length - 1, 1)) * plotW;
  const yAt = (v) => pad.top + ((maxVal - v) / Math.max(maxVal - minVal, 1)) * plotH;

  // Grid lines & Y-axis labels
  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px JetBrains Mono, monospace";
  ctx.lineWidth = 1;

  for (let g = 0; g <= 4; g++) {
    const val = minVal + ((maxVal - minVal) * g) / 4;
    const y = yAt(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(Math.round(val).toLocaleString(), 8, y + 4);
  }

  // X-axis date ticks
  const step = Math.max(1, Math.floor(rows.length / 6));
  for (let i = 0; i < rows.length; i += step) {
    ctx.fillText(rows[i].date.slice(2), xAt(i) - 24, height - 10);
  }

  // Area fill under Close
  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  grad.addColorStop(0, "rgba(56, 189, 248, 0.24)");
  grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
  ctx.beginPath();
  rows.forEach((r, i) => {
    const x = xAt(i);
    const y = yAt(r.close);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(xAt(rows.length - 1), pad.top + plotH);
  ctx.lineTo(xAt(0), pad.top + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // MA20 line
  if (showMa) {
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = xAt(i);
      const y = yAt(r.ma_20);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.7;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Close Price line
  ctx.beginPath();
  rows.forEach((r, i) => {
    const x = xAt(i);
    const y = yAt(r.close);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Signal dots
  state.chartPoints = rows.map((r, i) => {
    const x = xAt(i);
    const y = yAt(r.close);
    if (showSignals && r.svm_prob > 0.5) {
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = r.actual_direction === 1 ? "#10b981" : "#f43f5e";
      ctx.fill();
    }
    return { x, y, row: r };
  });
}

async function loadHistory(limit) {
  state.chartLimit = limit;
  const data = await apiGet(`/api/history?limit=${limit}`);
  state.history = data.rows;
  drawPriceChart();
}

function wireEvents() {
  for (const key of SLIDER_KEYS) {
    const rangeEl = document.getElementById(`inp_${key}`);
    const numEl = document.getElementById(`num_${key}`);
    if (!rangeEl || !numEl) continue;

    rangeEl.addEventListener("input", () => {
      numEl.value = rangeEl.value;
      if (key !== "threshold") {
        state.selectedDate = null;
        document.getElementById("dateSelect").value = "";
      }
      schedulePredict();
    });

    numEl.addEventListener("input", () => {
      rangeEl.value = numEl.value;
      if (key !== "threshold") {
        state.selectedDate = null;
        document.getElementById("dateSelect").value = "";
      }
      schedulePredict();
    });
  }

  document.getElementById("modelSelect").addEventListener("change", runPrediction);
  document.getElementById("predictBtn").addEventListener("click", runPrediction);

  document.getElementById("dateSelect").addEventListener("change", async (e) => {
    const dateVal = e.target.value;
    if (!dateVal) {
      state.selectedDate = null;
      return;
    }
    state.selectedDate = dateVal;
    const res = await apiPost("/api/predict", {
      date: dateVal,
      model: document.getElementById("modelSelect").value,
      threshold: parseFloat(document.getElementById("num_threshold").value || "0.50"),
    });
    applyFeatureSet(res.used_features, dateVal);
    renderPredictionResult(res);
  });

  document.querySelectorAll("#rangeButtons .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#rangeButtons .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadHistory(parseInt(btn.dataset.limit, 10));
    });
  });

  document.getElementById("toggleMa20").addEventListener("change", drawPriceChart);
  document.getElementById("toggleSignals").addEventListener("change", drawPriceChart);

  const canvas = document.getElementById("priceChart");
  const tooltip = document.getElementById("chartTooltip");
  canvas.addEventListener("mousemove", (e) => {
    if (!state.chartPoints.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let nearest = state.chartPoints[0];
    let minDist = Math.abs(mx - nearest.x);
    for (const pt of state.chartPoints) {
      const d = Math.abs(mx - pt.x);
      if (d < minDist) {
        minDist = d;
        nearest = pt;
      }
    }
    const r = nearest.row;
    const svmDir = r.svm_prob > 0.5 ? "UP" : "DOWN";
    const actualDir = r.actual_direction === 1 ? "UP" : "DOWN";
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(nearest.x + 14, rect.width - 205)}px`;
    tooltip.style.top = `${Math.max(nearest.y - 75, 8)}px`;
    tooltip.innerHTML = `
      <div><strong>${r.date}</strong></div>
      <div>Close: ${r.close.toLocaleString()}</div>
      <div>MA20: ${r.ma_20.toLocaleString()}</div>
      <div>RSI: ${r.rsi_14} • MACD: ${r.macd}</div>
      <div>SVM: <span class="${svmDir === "UP" ? "text-up" : "text-down"}">${svmDir} (${(r.svm_prob * 100).toFixed(1)}%)</span></div>
      <div>Actual: <span class="${actualDir === "UP" ? "text-up" : "text-down"}">${actualDir}</span></div>
    `;
  });

  canvas.addEventListener("mouseleave", () => {
    tooltip.hidden = true;
  });

  canvas.addEventListener("click", async (e) => {
    if (!state.chartPoints.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let nearest = state.chartPoints[0];
    let minDist = Math.abs(mx - nearest.x);
    for (const pt of state.chartPoints) {
      const d = Math.abs(mx - pt.x);
      if (d < minDist) {
        minDist = d;
        nearest = pt;
      }
    }
    const dateOpt = document.querySelector(`#dateSelect option[value="${nearest.row.date}"]`);
    if (dateOpt) {
      document.getElementById("dateSelect").value = nearest.row.date;
      document.getElementById("dateSelect").dispatchEvent(new Event("change"));
      document.getElementById("predictor").scrollIntoView({ behavior: "smooth" });
    }
  });

  document.getElementById("retrainBtn").addEventListener("click", async () => {
    const btn = document.getElementById("retrainBtn");
    btn.disabled = true;
    btn.textContent = "Training Models...";
    setStatus(true, "Retraining via GridSearchCV...");
    try {
      await apiPost("/api/retrain", {});
      const [overview, scenarios] = await Promise.all([apiGet("/api/overview"), apiGet("/api/scenarios")]);
      renderOverview(overview);
      renderScenarios(scenarios.scenarios);
      await loadHistory(state.chartLimit);
      await runPrediction();
      setStatus(true, "Connected • 6 Tuned Models");
    } catch (err) {
      setStatus(false, `Retrain Failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Retrain Models";
    }
  });

  window.addEventListener("resize", drawPriceChart);
}

async function init() {
  wireEvents();
  try {
    const [health, overview, scenarios] = await Promise.all([
      apiGet("/api/health"),
      apiGet("/api/overview"),
      apiGet("/api/scenarios"),
    ]);
    setStatus(true, `Connected • ${health.models_loaded} Tuned Models`);
    renderOverview(overview);
    renderScenarios(scenarios.scenarios);
    await loadHistory(state.chartLimit);
    await runPrediction();
  } catch (err) {
    setStatus(false, `Offline (${err.message})`);
  }
}

init();
