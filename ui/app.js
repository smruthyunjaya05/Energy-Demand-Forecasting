/* ══════════════════════════════════════════════════════════════════
   app.js  —  Edge AI Dashboard frontend logic
   ══════════════════════════════════════════════════════════════════ */

const API = "";   // same origin — Flask serves both API and frontend

// ── Mini chart instance ───────────────────────────────────────────
let miniChartInst = null;

// =============================================================================
// UTILITIES
// =============================================================================

function fmt(n) {
  if (n === null || n === undefined) return "—";
  return Number(n).toLocaleString("en-US", { maximumFractionDigits: 2 });
}

function fmtWh(n) {
  return fmt(n) + " Wh";
}

function toast(msg, type = "info", ms = 3000) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className   = `toast ${type}`;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), ms);
}

function setLoading(btnId, on) {
  const b = document.getElementById(btnId);
  if (!b) return;
  if (on) b.classList.add("loading");
  else    b.classList.remove("loading");
}

async function apiFetch(path, opts = {}) {
  try {
    const res  = await fetch(API + path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  } catch (err) {
    toast("API error: " + err.message, "error");
    throw err;
  }
}

// =============================================================================
// BOOT — CHECK STATUS
// =============================================================================

async function boot() {
  try {
    const data = await apiFetch("/api/status");

    // Navbar status
    const dot  = document.getElementById("statusDot");
    const txt  = document.getElementById("statusText");
    dot.classList.add("online");
    txt.textContent = `Online — TFLite v2  •  ${data.n_test_samples.toLocaleString()} test samples`;

    // Max index label
    document.getElementById("maxIdx").textContent = (data.n_test_samples - 1).toLocaleString();
    document.getElementById("sampleIdx").max = data.n_test_samples - 1;
    document.getElementById("kpiSamples").textContent = data.n_test_samples.toLocaleString();

    // Load metrics and history in parallel
    await Promise.all([refreshMetrics(), loadHistory()]);

  } catch {
    const dot = document.getElementById("statusDot");
    dot.classList.add("error");
    document.getElementById("statusText").textContent = "Server offline";
    toast("Cannot reach Flask backend. Run: python app.py", "error", 6000);
  }
}

// =============================================================================
// EDGE AI METRICS  →  KPI cards + Scorecard
// =============================================================================

async function refreshMetrics() {
  try {
    const d = await apiFetch("/api/metrics");

    // KPI cards
    document.getElementById("kpiSize").textContent    = d.model_size_mb.toFixed(4) + " MB";
    document.getElementById("kpiLatency").textContent = d.inference_time_ms.toFixed(3) + " ms";

    const sizeBadge = document.getElementById("kpiSizeBadge");
    sizeBadge.textContent = d.constraints.size_pass ? "PASS ✓" : "FAIL ✗";
    sizeBadge.className   = "kpi-badge " + (d.constraints.size_pass ? "pass" : "fail");

    const latBadge = document.getElementById("kpiLatencyBadge");
    latBadge.textContent = d.constraints.latency_pass ? "PASS ✓" : "FAIL ✗";
    latBadge.className   = "kpi-badge " + (d.constraints.latency_pass ? "pass" : "fail");

    const allOk = d.constraints.size_pass && d.constraints.latency_pass;
    document.getElementById("kpiStatus").textContent = allOk ? "ALL PASS" : "ISSUES";
    const stBadge = document.getElementById("kpiStatusBadge");
    stBadge.textContent = allOk ? "Edge Ready" : "Review";
    stBadge.className   = "kpi-badge " + (allOk ? "pass" : "fail");

    // Scorecard
    renderScorecard(d);

  } catch { /* toast already shown */ }
}

function renderScorecard(d) {
  const sc = document.getElementById("scorecard");
  const items = [
    {
      icon:  "💾",
      name:  "Model Size",
      desc:  `Must be < ${d.constraints.size_limit_mb} MB  (ideal < 5 MB)`,
      val:   d.model_size_mb.toFixed(4) + " MB",
      pass:  d.constraints.size_pass,
    },
    {
      icon:  "⚡",
      name:  "Inference Latency",
      desc:  `Must be < ${d.constraints.latency_limit_ms} ms  (median of 50 runs)`,
      val:   d.inference_time_ms.toFixed(3) + " ms",
      pass:  d.constraints.latency_pass,
    },
    {
      icon:  "🌐",
      name:  "Offline Operation",
      desc:  "No cloud APIs — fully on-device inference",
      val:   "100 % offline",
      pass:  true,
    },
    {
      icon:  "📦",
      name:  "Deployment Format",
      desc:  "TensorFlow Lite (.tflite) with dynamic-range quantization",
      val:   ".tflite",
      pass:  true,
    },
  ];

  sc.innerHTML = items.map(item => `
    <div class="sc-item ${item.pass ? 'pass' : 'fail'}">
      <div class="sc-icon">${item.icon}</div>
      <div class="sc-body">
        <div class="sc-name">${item.name}</div>
        <div class="sc-desc">${item.desc}</div>
      </div>
      <div class="sc-value">${item.val}</div>
      <div class="sc-badge ${item.pass ? 'pass' : 'fail'}">${item.pass ? '✓ PASS' : '✗ FAIL'}</div>
    </div>
  `).join("");
}

// =============================================================================
// MANUAL PREDICTION
// =============================================================================

async function runManualPredict() {
  const btn = document.getElementById("btnPredict");
  btn.classList.add("loading");
  btn.textContent = "⏳ Running…";

  try {
    const body = {
      temperature: parseFloat(document.getElementById("inTemp").value),
      humidity:    parseFloat(document.getElementById("inHumid").value),
      wind_speed:  parseFloat(document.getElementById("inWind").value),
      zone1:       parseFloat(document.getElementById("inZ1").value),
      zone2:       parseFloat(document.getElementById("inZ2").value),
      zone3:       parseFloat(document.getElementById("inZ3").value),
    };

    const data = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    const p = data.predicted;
    const total = p.zone1 + p.zone2 + p.zone3;
    const maxVal = Math.max(p.zone1, p.zone2, p.zone3);

    document.getElementById("predZ1").textContent = fmtWh(p.zone1);
    document.getElementById("predZ2").textContent = fmtWh(p.zone2);
    document.getElementById("predZ3").textContent = fmtWh(p.zone3);
    document.getElementById("predTotal").textContent = fmtWh(total);
    document.getElementById("manualLatency").textContent = data.latency_ms.toFixed(3) + " ms";

    // Animate bars
    setTimeout(() => {
      document.getElementById("barZ1").style.width = (p.zone1 / maxVal * 100) + "%";
      document.getElementById("barZ2").style.width = (p.zone2 / maxVal * 100) + "%";
      document.getElementById("barZ3").style.width = (p.zone3 / maxVal * 100) + "%";
    }, 50);

    document.getElementById("manualResult").classList.remove("hidden");
    toast("Inference complete in " + data.latency_ms.toFixed(3) + " ms", "success");

  } catch { /* already handled */ }
  finally {
    btn.classList.remove("loading");
    btn.innerHTML = '<span class="btn-icon">▶</span> Run Inference';
  }
}

// =============================================================================
// TEST SAMPLE PREDICT
// =============================================================================

async function runTestPredict() {
  const idx = parseInt(document.getElementById("sampleIdx").value, 10);
  try {
    const data = await apiFetch(`/api/test-predict?idx=${idx}`);
    renderTestResult(data);
    toast(`Sample #${idx} predicted in ${data.latency_ms.toFixed(3)} ms`, "success");
  } catch { /* handled */ }
}

function randomSample() {
  const max = parseInt(document.getElementById("sampleIdx").max, 10) || 1742;
  document.getElementById("sampleIdx").value = Math.floor(Math.random() * max);
  runTestPredict();
}

function renderTestResult(data) {
  document.getElementById("testIdx").textContent = data.sample_index;
  document.getElementById("testLatency").textContent = data.latency_ms.toFixed(3) + " ms";

  const zones = [
    { label: "Zone 1", actual: data.actual.zone1, pred: data.predicted.zone1, err: data.error.zone1 },
    { label: "Zone 2", actual: data.actual.zone2, pred: data.predicted.zone2, err: data.error.zone2 },
    { label: "Zone 3", actual: data.actual.zone3, pred: data.predicted.zone3, err: data.error.zone3 },
  ];

  document.getElementById("compareBody").innerHTML = zones.map(z => {
    const errClass = z.err >= 0 ? "err-pos" : "err-neg";
    const errSign  = z.err >= 0 ? "+" : "";
    return `
      <tr>
        <td>${z.label}</td>
        <td>${fmtWh(z.actual)}</td>
        <td>${fmtWh(z.pred)}</td>
        <td class="${errClass}">${errSign}${fmtWh(z.err)}</td>
      </tr>
    `;
  }).join("");

  document.getElementById("testResult").classList.remove("hidden");

  // Mini bar chart
  const labels = zones.map(z => z.label);
  const actuals = zones.map(z => z.actual);
  const preds   = zones.map(z => z.pred);

  const canvas = document.getElementById("miniChart");
  if (miniChartInst) miniChartInst.destroy();

  miniChartInst = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Actual",
          data: actuals,
          backgroundColor: "rgba(96,165,250,0.6)",
          borderColor: "#60a5fa",
          borderWidth: 1.5,
          borderRadius: 6,
        },
        {
          label: "Predicted",
          data: preds,
          backgroundColor: "rgba(251,146,60,0.6)",
          borderColor: "#fb923c",
          borderWidth: 1.5,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#94a3b8", font: { size: 11 } } },
        tooltip: { callbacks: { label: ctx => ` ${ctx.dataset.label}: ${fmtWh(ctx.parsed.y)}` } },
      },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
      },
    },
  });

  document.getElementById("miniChartWrap").classList.remove("hidden");
}

// =============================================================================
// HISTORY CHART
// =============================================================================

async function loadHistory() {
  const n = document.getElementById("histN").value;
  const wrap = document.getElementById("chartImgWrap");
  wrap.innerHTML = '<div class="skeleton-chart">Loading chart…</div>';
  document.getElementById("metricsRow").innerHTML = "";

  try {
    const data = await apiFetch(`/api/history?n=${n}`);
    renderMetricsRow(data.zones);
    renderHistoryChart(data.chart_png);
  } catch { /* handled */ }
}

function renderMetricsRow(zones) {
  const row = document.getElementById("metricsRow");
  const zoneColors = { zone1: "#60a5fa", zone2: "#34d399", zone3: "#a78bfa" };
  const zoneLabels = { zone1: "Zone 1", zone2: "Zone 2", zone3: "Zone 3" };

  row.innerHTML = Object.keys(zones).map(tag => {
    const z = zones[tag];
    const c = zoneColors[tag];
    return `
      <div class="metric-chip" style="border-top: 2px solid ${c}40;">
        <div class="metric-chip-zone">${zoneLabels[tag]}</div>
        <div class="metric-chip-vals">
          <div class="mc-item">
            <span class="mc-label">MAE</span>
            <span class="mc-val" style="color:${c}">${fmtWh(z.mae)}</span>
          </div>
          <div class="mc-item">
            <span class="mc-label">RMSE</span>
            <span class="mc-val">${fmtWh(z.rmse)}</span>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function renderHistoryChart(b64png) {
  const wrap = document.getElementById("chartImgWrap");
  const img  = document.createElement("img");
  img.src    = "data:image/png;base64," + b64png;
  img.alt    = "Actual vs Predicted Power Consumption";
  img.style.borderRadius = "14px";
  wrap.innerHTML = "";
  wrap.appendChild(img);
}

// =============================================================================
// KEYBOARD SHORTCUT — press Enter in sample index to run
// =============================================================================

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("sampleIdx").addEventListener("keydown", e => {
    if (e.key === "Enter") runTestPredict();
  });

  // Allow Enter in any manual input to trigger predict
  document.querySelectorAll(".inp").forEach(el => {
    if (el.id !== "sampleIdx" && el.id !== "histN") {
      el.addEventListener("keydown", e => { if (e.key === "Enter") runManualPredict(); });
    }
  });

  // Boot
  boot();
});
