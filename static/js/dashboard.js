/* =========================================================
   EduVision — Dashboard JavaScript
   Handles: Socket.IO, Chart.js, mode toggle, UI updates
   ========================================================= */

"use strict";

// ─────────────────────────────────────────────────────────
// Global state
// ─────────────────────────────────────────────────────────
let currentMode = "exam";
let attentionChart = null;
let chartLabels   = [];
let chartData     = [];
let minuteCounter = 0;

// ─────────────────────────────────────────────────────────
// Socket.IO connection
// ─────────────────────────────────────────────────────────
const socket = io();

socket.on("connect", () => {
  console.log("[EduVision] Socket connected:", socket.id);
});

socket.on("disconnect", () => {
  console.warn("[EduVision] Socket disconnected — attempting reconnect…");
});

socket.on("stats", (data) => {
  updateDashboard(data);
});

socket.on("alert", (data) => {
  if (currentMode === "exam") {
    addAlertToLog(data);
  }
});

// Real-time single-seat update (emitted immediately on each detection)
socket.on("seat_update", (data) => {
  updateSeatCell(data.seat_id, data.violations);
});

// ─────────────────────────────────────────────────────────
// Mode switching
// ─────────────────────────────────────────────────────────
function switchMode(mode) {
  currentMode = mode;

  fetch("/set_mode", {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ mode }),
  }).catch((err) => console.error("[EduVision] set_mode error:", err));

  if (mode === "exam") {
    showExamUI();
  } else {
    showClassUI();
  }
}

function showExamUI() {
  document.getElementById("exam-section").style.display  = "block";
  document.getElementById("class-section").style.display = "none";
  document.getElementById("exam-btn").classList.add("active");
  document.getElementById("class-btn").classList.remove("active");
}

function showClassUI() {
  document.getElementById("exam-section").style.display  = "none";
  document.getElementById("class-section").style.display = "block";
  document.getElementById("class-btn").classList.add("active");
  document.getElementById("exam-btn").classList.remove("active");
  // Ensure chart is rendered after section becomes visible
  setTimeout(() => { if (attentionChart) attentionChart.resize(); }, 100);
}

// ─────────────────────────────────────────────────────────
// Dashboard updater (called on every "stats" socket event)
// ─────────────────────────────────────────────────────────
function updateDashboard(data) {
  const summary = data.summary || {};

  if (currentMode === "exam") {
    updateExamDashboard(data, summary);
    // Refresh full seat map from stats (keeps UI in sync with server truth)
    if (data.seat_map) renderSeatMap(data.seat_map);
  } else {
    updateClassDashboard(data, summary);
  }

  // Session timer — boot if not yet started
  if (data.session_start) startSessionTimer(data.session_start);
}

// ── Exam mode update ──────────────────────────────────────
function updateExamDashboard(data, summary) {
  // Metric cards
  setInner("alerts-count",  summary.total_alerts ?? 0);
  setInner("flagged-count", (summary.flagged_seats ?? []).length);
  setInner("exam-duration", (summary.duration_min ?? 0) + " min");

  // Violation bars
  const phoneCount = summary.phone_count     ?? 0;
  const headCount  = summary.head_turn_count ?? 0;
  const handCount  = summary.hand_count      ?? 0;
  const chitCount  = summary.chit_count      ?? 0;
  const maxCount   = Math.max(phoneCount, headCount, handCount, chitCount, 1);

  setInner("v-phone", phoneCount);
  setInner("v-head",  headCount);
  setInner("v-hand",  handCount);
  setInner("v-chit",  chitCount);

  setBarWidth("bar-phone", phoneCount / maxCount * 100);
  setBarWidth("bar-head",  headCount  / maxCount * 100);
  setBarWidth("bar-hand",  handCount  / maxCount * 100);
  setBarWidth("bar-chit",  chitCount  / maxCount * 100);

  // Update confidence display when we have real detections
  if (phoneCount > 0)  setInner("conf-yolo",  "Active");
  if (headCount  > 0)  setInner("conf-pose",  "Active");
  if (data.summary?.gaze_count > 0) setInner("conf-gaze", "Active");

  // Flagged students — always re-render (clears old if now empty)
  const flagged  = summary.flagged_seats ?? [];
  const listEl   = document.getElementById("flagged-list");
  const emptyMsg = document.getElementById("flagged-empty-msg");
  if (!listEl) return;

  if (flagged.length === 0) {
    // Show empty state
    listEl.innerHTML = `<div class="alert-empty" id="flagged-empty-msg">No violations detected yet</div>`;
  } else {
    listEl.innerHTML = "";
    flagged.forEach((s) => {
      const risk = s.score >= 70 ? "High risk" : "Medium";
      const cls  = s.score >= 70 ? "high-risk"  : "medium-risk";
      listEl.innerHTML += `
        <div class="flagged-row">
          <span class="seat-name">Seat ${s.seat}</span>
          <span class="risk-badge ${cls}">${risk}</span>
        </div>`;
    });
  }
}

// ── Class mode update ─────────────────────────────────────
function updateClassDashboard(data, summary) {
  const score    = data.attention_score ?? null;
  const students = data.student_states  ?? [];

  // Metric cards
  setInner("attention-pct",    score !== null ? score + "%" : "—");
  setInner("disengaged-count", students.filter((s) => ["drowsy","distracted","drifting"].includes(s.state)).length);
  setInner("on-phone-count",   students.filter((s) => s.state === "on_phone").length);
  minuteCounter++;
  setInner("lecture-min", minuteCounter);

  // Attention chart: push new point only when we have real data
  if (attentionChart && score !== null) {
    const label = minuteCounter + "m";
    chartLabels.push(label);
    chartData.push(score);

    if (chartLabels.length > 50) {
      chartLabels.shift();
      chartData.shift();
    }

    attentionChart.data.labels          = chartLabels;
    attentionChart.data.datasets[0].data = chartData;
    attentionChart.update("none");

    // Update insight text dynamically
    if (chartData.length >= 5) {
      const minScore = Math.min(...chartData);
      const minIdx   = chartData.indexOf(minScore);
      const insightEl = document.getElementById("insight-text");
      if (insightEl) {
        insightEl.innerHTML = `Lowest attention at minute <strong style="color:#ffffff">${chartLabels[minIdx]}</strong> — score ${minScore}%. Consider a break or re-engagement here.`;
      }
    }
  }

  // Student state cards — only render when detections exist
  const grid = document.getElementById("student-grid");
  if (grid) {
    if (students.length > 0) {
      updateStudentGrid(students);
      updateSessionSummary(students);
    } else {
      grid.innerHTML = `<div class="alert-empty">Waiting for face detections…</div>`;
    }
  }
}

// ─────────────────────────────────────────────────────────
// Student grid renderer
// ─────────────────────────────────────────────────────────
const STATE_EMOJI = {
  focused:    "🙂",
  drowsy:     "😴",
  on_phone:   "📱",
  drifting:   "😐",
  distracted: "😐",
  confused:   "😕",
  unknown:    "🤔",
};

const STATE_BADGE = {
  focused:    "focused-badge",
  drowsy:     "drowsy-badge",
  on_phone:   "phone-badge",
  drifting:   "drifting-badge",
  distracted: "drifting-badge",
  confused:   "confused-badge",
  unknown:    "drifting-badge",
};

function updateStudentGrid(students) {
  const grid = document.getElementById("student-grid");
  if (!grid) return;
  grid.innerHTML = "";
  students.forEach((s) => {
    const scoreColor =
      s.score > 70 ? "var(--green)" :
      s.score < 40 ? "var(--red)"   :
                     "var(--orange)";
    const emoji = STATE_EMOJI[s.state] ?? "🤔";
    const badge = STATE_BADGE[s.state] ?? "drifting-badge";
    const stateLabel = s.state.replace("_", " ");

    grid.innerHTML += `
      <div class="student-card">
        <div class="student-emoji">${emoji}</div>
        <div class="student-seat">${s.seat}</div>
        <div class="student-score" style="color:${scoreColor}">${s.score}</div>
        <div class="state-badge ${badge}">${stateLabel}</div>
      </div>`;
  });
}

// Session summary — built from real live student_states
function updateSessionSummary(students) {
  const el = document.getElementById("session-summary-list");
  if (!el || students.length === 0) return;

  const total     = students.length;
  const focused   = students.filter((s) => s.state === "focused").length;
  const drowsy    = students.filter((s) => s.state === "drowsy").length;
  const distracted= students.filter((s) => ["distracted","drifting"].includes(s.state)).length;
  const onPhone   = students.filter((s) => s.state === "on_phone").length;
  const avgScore  = Math.round(students.reduce((a, b) => a + b.score, 0) / total);

  el.innerHTML = `
    <div class="topic-row">
      <div class="topic-header"><span class="topic-label">Focused</span><span class="topic-pct">${focused}/${total}</span></div>
      <div class="bar-track thick-track"><div class="bar-fill green-bar" style="width:${Math.round(focused/total*100)}%"></div></div>
    </div>
    <div class="topic-row">
      <div class="topic-header"><span class="topic-label">Distracted</span><span class="topic-pct">${distracted}/${total}</span></div>
      <div class="bar-track thick-track"><div class="bar-fill orange-bar" style="width:${Math.round(distracted/total*100)}%"></div></div>
    </div>
    <div class="topic-row">
      <div class="topic-header"><span class="topic-label">Drowsy</span><span class="topic-pct">${drowsy}/${total}</span></div>
      <div class="bar-track thick-track"><div class="bar-fill red-bar" style="width:${Math.round(drowsy/total*100)}%"></div></div>
    </div>
    <div class="topic-row" style="margin-bottom:0">
      <div class="topic-header"><span class="topic-label">On phone</span><span class="topic-pct">${onPhone}/${total}</span></div>
      <div class="bar-track thick-track"><div class="bar-fill red-bar" style="width:${Math.round(onPhone/total*100)}%"></div></div>
    </div>
    <div style="margin-top:10px;color:#9ca3af;font-size:12px;">Avg engagement score: <strong style="color:#fff">${avgScore}</strong></div>`;
}


// ─────────────────────────────────────────────────────────
// Alert log appender
// ─────────────────────────────────────────────────────────
function addAlertToLog(ev) {
  const log = document.getElementById("alert-log");
  if (!log) return;

  // Remove empty-state placeholder on first real alert
  const emptyMsg = document.getElementById("alert-empty-msg");
  if (emptyMsg) emptyMsg.remove();

  const dotClass = ev.severity === "high"   ? "red-dot-sm" :
                   ev.severity === "medium" ? "orange-dot-sm" : "green-dot-sm";

  const label = formatEventType(ev.event_type);
  const seat  = ev.seat_id ? ` — ${ev.seat_id}` : "";
  const ts    = ev.timestamp_str ?? new Date().toLocaleTimeString();

  const row = document.createElement("div");
  row.className = "alert-row";
  row.innerHTML = `
    <span class="dot ${dotClass}"></span>
    <span class="alert-text">${label}${seat}</span>
    <span class="alert-time">${ts}</span>`;

  log.prepend(row);

  // Trim to 30 rows
  while (log.children.length > 30) {
    log.removeChild(log.lastChild);
  }
}

function formatEventType(type) {
  const map = {
    phone:          "Phone detected",
    chit:           "Chit detected",
    head_turn:      "Head turned 45°",
    gaze_deviation: "Gaze deviation",
    hand_gesture:   "Suspicious hand movement",
  };
  return map[type] ?? type;
}

// ─────────────────────────────────────────────────────────
// Chart.js — Attention over time
// ─────────────────────────────────────────────────────────
function initAttentionChart() {
  const ctx = document.getElementById("attention-chart");
  if (!ctx) return;

  // Start with empty data — real scores fill in from webcam detections
  chartLabels   = [];
  chartData     = [];
  minuteCounter = 0;

  const gradient = ctx.getContext("2d").createLinearGradient(0, 0, 0, 260);
  gradient.addColorStop(0, "rgba(59, 130, 246, 0.18)");
  gradient.addColorStop(1, "rgba(59, 130, 246, 0.00)");

  attentionChart = new Chart(ctx, {
    type: "line",
    data: {
      labels:   chartLabels,
      datasets: [
        {
          label:            "Attention %",
          data:             chartData,
          borderColor:      "#3b82f6",
          borderWidth:      3,
          tension:          0.4,
          pointRadius:      0,
          pointHoverRadius: 5,
          fill:             true,
          backgroundColor:  gradient,
        },
      ],
    },
    options: {
      responsive:          true,
      maintainAspectRatio: false,
      animation:           false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => " " + ctx.parsed.y + "% attention",
          },
        },
        annotation: {
          annotations: {
            ref50: {
              type:        "line",
              yMin:        50,
              yMax:        50,
              borderColor: "rgba(239, 68, 68, 0.4)",
              borderWidth: 1,
              borderDash:  [4, 4],
            },
            ref75: {
              type:        "line",
              yMin:        75,
              yMax:        75,
              borderColor: "rgba(42, 45, 58, 0.8)",
              borderWidth: 1,
              borderDash:  [4, 4],
            },
          },
        },
      },
      scales: {
        x: {
          grid:  { color: "rgba(42, 45, 58, 0.5)", borderDash: [4, 4] },
          ticks: { color: "#9ca3af", font: { size: 11 }, maxTicksLimit: 10 },
          title: { display: true, text: "Minutes", color: "#9ca3af", font: { size: 11 } },
        },
        y: {
          min:  0,
          max:  100,
          grid:  { color: "rgba(42, 45, 58, 0.5)", borderDash: [4, 4] },
          ticks: { color: "#9ca3af", font: { size: 11 }, callback: (v) => v + "%" },
          title: { display: true, text: "Attention %", color: "#9ca3af", font: { size: 11 } },
        },
      },
    },
  });
}

// ─────────────────────────────────────────────────────────
// Report generation
// ─────────────────────────────────────────────────────────
function generateReport() {
  const btn = document.getElementById("gen-report-btn");
  if (btn) { btn.textContent = "⏳ Generating…"; btn.disabled = true; }

  fetch("/generate_report", { method: "POST" })
    .then((r) => r.json())
    .then((data) => {
      if (data.status === "ok") {
        const linkDiv  = document.getElementById("report-link");
        const linkEl   = document.getElementById("report-download-link");
        linkEl.href    = "/download/" + data.path;
        linkEl.textContent = "⬇ Download Report — " + data.path;
        linkDiv.style.display = "block";
      } else {
        alert("Report generation failed: " + (data.error ?? "unknown error"));
      }
    })
    .catch((err) => alert("Request failed: " + err))
    .finally(() => {
      if (btn) { btn.textContent = "📄 Generate Report"; btn.disabled = false; }
    });
}

// ─────────────────────────────────────────────────────────
// Live clock for cam overlay
// ─────────────────────────────────────────────────────────
function startCamClock() {
  const el = document.getElementById("cam-timestamp");
  if (!el) return;
  function tick() {
    el.textContent = "CAM 01 — " + new Date().toLocaleTimeString();
  }
  tick();
  setInterval(tick, 1000);
}

// ─────────────────────────────────────────────────────────
// Utility helpers
// ─────────────────────────────────────────────────────────
function setInner(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function setBarWidth(id, pct) {
  const el = document.getElementById(id);
  if (el) el.style.width = Math.min(Math.max(pct, 2), 100) + "%";
}

// ─────────────────────────────────────────────────────────
// ① Session Timer
// ─────────────────────────────────────────────────────────
let _sessionStart = null;  // unix timestamp (seconds) from backend

function startSessionTimer(startTimestamp) {
  // Only set once (don't reset on every stats event)
  if (_sessionStart === null && startTimestamp) {
    _sessionStart = startTimestamp;
  }
  // Start ticking if not already
  if (!startSessionTimer._started) {
    startSessionTimer._started = true;
    setInterval(() => {
      if (!_sessionStart) return;
      const elapsed = Math.floor(Date.now() / 1000 - _sessionStart);
      const h = String(Math.floor(elapsed / 3600)).padStart(2, "0");
      const m = String(Math.floor((elapsed % 3600) / 60)).padStart(2, "0");
      const s = String(elapsed % 60).padStart(2, "0");
      setInner("session-timer", `${h}:${m}:${s}`);
    }, 1000);
  }
}

// ─────────────────────────────────────────────────────────
// ② Snapshot
// ─────────────────────────────────────────────────────────
function takeSnapshot() {
  const btn    = document.getElementById("snapshot-btn");
  const status = document.getElementById("snapshot-status");
  if (btn) { btn.disabled = true; btn.textContent = "⏳ Saving…"; }

  fetch("/snapshot", { method: "POST" })
    .then((r) => r.json())
    .then((data) => {
      if (data.status === "ok") {
        if (status) { status.textContent = `✅ Saved: ${data.filename}`; }
      } else {
        if (status) { status.textContent = "❌ " + (data.error ?? "Failed"); }
      }
    })
    .catch(() => { if (status) status.textContent = "❌ Request failed"; })
    .finally(() => {
      if (btn) { btn.disabled = false; btn.textContent = "📸 Snapshot"; }
      // Clear message after 2 s
      setTimeout(() => { if (status) status.textContent = ""; }, 2000);
    });
}

// ─────────────────────────────────────────────────────────
// ③ Seat Map
// ─────────────────────────────────────────────────────────
function _seatClass(violations) {
  if (violations >= 3) return "seat-danger";
  if (violations >= 1) return "seat-warn";
  return "seat-clear";
}

function renderSeatMap(seats) {
  if (!seats || seats.length === 0) return;
  const grid = document.getElementById("seat-map");
  if (!grid) return;

  // Build row-by-row (each row: label + 6 cells)
  const rows = "ABCDE";
  let html = "";
  for (let r = 0; r < 5; r++) {
    html += `<div class="seat-row-label">${rows[r]}</div>`;
    for (let c = 0; c < 6; c++) {
      const seat = seats[r * 6 + c];
      if (!seat) continue;
      const cls = _seatClass(seat.violations);
      const badge = seat.violations > 0 ? `<span class="seat-viol-badge">${seat.violations}×</span>` : "";
      html += `<div class="seat-cell ${cls}" id="seat-${seat.id}" title="${seat.id}: ${seat.violations} violation(s)">${seat.id}${badge}</div>`;
    }
  }
  grid.innerHTML = html;
}

function updateSeatCell(seatId, violations) {
  const el = document.getElementById(`seat-${seatId}`);
  if (!el) return;
  el.className = `seat-cell ${_seatClass(violations)}`;
  const badge = violations > 0 ? `<span class="seat-viol-badge">${violations}×</span>` : "";
  el.innerHTML = seatId + badge;
  // Flash animation
  el.style.transform = "scale(1.15)";
  setTimeout(() => { el.style.transform = ""; }, 300);
}

// ─────────────────────────────────────────────────────────
// ④ Confidence Slider
// ─────────────────────────────────────────────────────────
let _sliderTimeout = null;

function onSliderInput(val) {
  const num = parseFloat(val).toFixed(2);
  setInner("conf-slider-val", num);

  // Debounce — only send after 300 ms of no movement
  clearTimeout(_sliderTimeout);
  _sliderTimeout = setTimeout(() => {
    fetch("/set_confidence", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ confidence: parseFloat(num) }),
    }).catch((e) => console.warn("[EduVision] set_confidence error:", e));
  }, 300);
}

// Sync slider position from backend data (so refreshing page restores value)
function syncSlider(conf) {
  const slider = document.getElementById("conf-slider");
  if (slider && conf !== undefined) {
    slider.value = conf;
    setInner("conf-slider-val", parseFloat(conf).toFixed(2));
  }
}

// ─────────────────────────────────────────────────────────
// Initialization
// ─────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  startCamClock();
  initAttentionChart();

  // Fetch initial stats once on load
  fetch("/get_stats")
    .then((r) => r.json())
    .then((data) => {
      updateDashboard(data);
      // Boot the session timer from backend start time
      startSessionTimer(data.session_start);
      // Sync slider to backend value
      syncSlider(data.yolo_confidence);
      // Render seat map
      renderSeatMap(data.seat_map);
    })
    .catch(() => {});
});
