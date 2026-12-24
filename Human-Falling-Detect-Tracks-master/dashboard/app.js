const ACTION_CLASSES = [
  "Fall Down",
  "Lying Down",
  "Sitting",
  "Standing",
  "Walking",
  "Stand up",
  "Sit down",
];

const state = {
  camActive: false,
  paused: false,
  selectedTrackId: null,
  riskHistory: Array(60).fill(null),
  activeIncidentId: null,
  lastIncidentKey: "",
  espIpDirty: false,
  incidentFilter: "all",
  latestIncidents: [],
  phoneUrls: [],
  phoneSelectedUrl: "",
  ntfyDirty: false,
};

const el = (id) => document.getElementById(id);

function showToast(msg, type = "info") {
  const container = el("toastContainer");
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.textContent = msg;
  container.appendChild(node);
  setTimeout(() => node.remove(), 3000);
}

async function postJSON(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function switchView(viewName) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  const map = {
    live: "viewLive",
    analytics: "viewAnalytics",
    incidents: "viewIncidents",
    settings: "viewSettings",
  };
  Object.entries(map).forEach(([key, id]) => {
    el(id).classList.toggle("active", key === viewName);
  });
}

function renderProbRows(containerId) {
  const container = el(containerId);
  container.innerHTML = ACTION_CLASSES.map(
    (name) => `
      <div class="prob-row" data-action="${name}">
        <span class="prob-label">${name}</span>
        <div class="prob-track"><div class="prob-fill"></div></div>
        <span class="prob-pct mono">—</span>
      </div>
    `
  ).join("");
}

function updateProbabilityPanels(tracks, phase) {
  const tabsEl = el("trackTabs");
  const activeTracks = tracks || [];

  if (activeTracks.length === 0) {
    tabsEl.innerHTML = "";
    state.selectedTrackId = null;
    el("trackCountLabel").textContent = phase === "awaiting_tracking" ? "Buffering pose frames" : "—";
    el("analyticsActiveActivity").textContent = "No active tracks";
    document.querySelectorAll(".prob-row").forEach((row) => {
      row.classList.remove("is-top", "is-warn", "is-emerg");
      row.querySelector(".prob-fill").style.width = "0%";
      row.querySelector(".prob-pct").textContent = "—";
    });
    return null;
  }

  if (!activeTracks.some((t) => t.id === state.selectedTrackId)) {
    state.selectedTrackId = activeTracks[0].id;
  }

  if (activeTracks.length > 1) {
    tabsEl.innerHTML = activeTracks
      .map(
        (t) =>
          `<button class="track-tab ${t.id === state.selectedTrackId ? "active" : ""}" data-tid="${t.id}">#${t.id}</button>`
      )
      .join("");
    tabsEl.querySelectorAll(".track-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedTrackId = Number(btn.dataset.tid);
        updateProbabilityPanels(activeTracks, phase);
      });
    });
  } else {
    tabsEl.innerHTML = "";
  }

  const activeTrack = activeTracks.find((t) => t.id === state.selectedTrackId) || activeTracks[0];
  el("trackCountLabel").textContent = `Track #${activeTrack.id}`;

  const probs = activeTrack.probs;
  if (!probs) {
    el("analyticsActiveActivity").textContent = `Awaiting tracking (${activeTrack.buffer_frames}/30)`;
    document.querySelectorAll(".prob-row").forEach((row) => {
      row.classList.remove("is-top", "is-warn", "is-emerg");
      row.querySelector(".prob-fill").style.width = "0%";
      row.querySelector(".prob-pct").textContent = "—";
    });
    return activeTrack;
  }

  el("analyticsActiveActivity").textContent = `${activeTrack.action} (${Number(activeTrack.confidence).toFixed(1)}%)`;

  document.querySelectorAll(".prob-row").forEach((row) => {
    const name = row.dataset.action;
    const val = Number(probs[name] ?? 0);
    const isTop = name === activeTrack.action;
    row.classList.toggle("is-top", isTop);
    row.classList.toggle("is-warn", isTop && (name === "Lying Down" || activeTrack.fall_elapsed > 0));
    row.classList.toggle("is-emerg", isTop && (name === "Fall Down" || activeTrack.alarm_triggered));
    row.querySelector(".prob-fill").style.width = `${Math.min(100, Math.max(0, val))}%`;
    row.querySelector(".prob-pct").textContent = `${val.toFixed(1)}%`;
  });

  return activeTrack;
}

function drawSparklineCanvas(canvasId, riskVal, heightPx) {
  const canvas = el(canvasId);
  if (!canvas || canvas.clientWidth === 0) return;

  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = heightPx;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // Subtle 50% threshold reference line
  ctx.strokeStyle = "#E2E5E9";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5);
  ctx.lineTo(w, h * 0.5);
  ctx.stroke();

  const pts = state.riskHistory;
  const stepX = w / (pts.length - 1);
  const strokeColor = riskVal !== null && riskVal >= 50 ? "#C83232" : "#243D53";

  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  let started = false;
  pts.forEach((v, idx) => {
    if (v === null || v === undefined) {
      started = false;
      return;
    }
    const x = idx * stepX;
    const y = h - 4 - (Math.min(100, Math.max(0, v)) / 100) * (h - 8);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function updateDetectionStatusBox(data, activeTrack) {
  const box = el("detectionStatusBox");
  const dot = el("detectionDot");
  const titleEl = el("detectionTitle");
  const subEl = el("detectionSub");
  const confEl = el("detectionConf");

  box.className = "status-box";
  dot.className = "status-indicator";

  const phase = data.detection_phase;
  if (phase === "monitoring_stopped") {
    box.classList.add("neutral");
    titleEl.textContent = "Monitoring Stopped";
    subEl.textContent = data.cam_active ? "AI detection is paused" : "No video source connected";
    confEl.textContent = "—";
    return;
  }

  if (phase === "no_tracks") {
    box.classList.add("neutral");
    titleEl.textContent = "No Active Tracking";
    subEl.textContent = "Awaiting tracking in camera view";
    confEl.textContent = "—";
    return;
  }

  if (phase === "awaiting_tracking") {
    box.classList.add("awaiting");
    dot.classList.add("awaiting");
    titleEl.textContent = "Person Detected";
    const buf = activeTrack ? `${activeTrack.buffer_frames}/30 frames` : "confirming track";
    subEl.textContent = `Awaiting activity recognition (${buf})`;
    confEl.textContent = "—";
    return;
  }

  if (phase === "verifying") {
    box.classList.add("verifying");
    dot.classList.add("verifying");
    titleEl.textContent = "Possible Fall";
    subEl.textContent = `Verifying potential fall (${Number(data.verify_elapsed).toFixed(1)}s / ${Number(data.verify_total).toFixed(1)}s)`;
    confEl.textContent = activeTrack?.confidence != null ? `${Number(activeTrack.confidence).toFixed(1)}%` : "—";
    return;
  }

  if (phase === "confirmed") {
    box.classList.add("confirmed");
    dot.classList.add("confirmed");
    titleEl.textContent = "Fall Detected";
    const ts = data.confirmed_at ? `At ${data.confirmed_at}` : "Immediate attention required";
    const hw = data.esp32?.connected ? "ESP32 alarm triggered" : "ESP32 offline";
    subEl.textContent = `${ts} · ${hw}`;
    confEl.textContent = activeTrack?.confidence != null ? `${Number(activeTrack.confidence).toFixed(1)}%` : "—";
    return;
  }

  // Normal Activity
  box.classList.add("normal");
  dot.classList.add("normal");
  titleEl.textContent = activeTrack?.action || "Normal Activity";
  subEl.textContent = activeTrack ? `Tracking active · Track #${activeTrack.id}` : "Tracking active";
  confEl.textContent = activeTrack?.confidence != null ? `${Number(activeTrack.confidence).toFixed(1)}%` : "—";
}

function alarmDeliveryLabel(inc) {
  if (inc.alarm_delivered === true) return "ESP32 Sent";
  if (inc.alarm_delivered === false) return "ESP32 Offline";
  return "N/A";
}

function openIncidentModal(inc) {
  state.activeIncidentId = inc.id;
  el("modalSnapTitle").textContent = inc.incident_type || "Incident Snapshot";
  const confPart = inc.confidence != null ? ` · ${inc.confidence}%` : "";
  el("modalSnapSub").textContent = `${inc.timestamp}${confPart} · Alarm: ${alarmDeliveryLabel(inc)}`;
  el("modalSnapImg").src = inc.image_url;
  el("snapshotModal").classList.remove("hidden");
}

function renderIncidents(incidents) {
  state.latestIncidents = incidents || [];
  const key = JSON.stringify(state.latestIncidents.map((i) => `${i.id}:${i.status}`)) + `|${state.incidentFilter}`;
  if (key === state.lastIncidentKey) return;
  state.lastIncidentKey = key;

  // 1. Compact Recent Incidents list (top 5)
  const recentEl = el("recentIncidentsList");
  const recent = state.latestIncidents.slice(0, 5);
  if (recent.length === 0) {
    recentEl.innerHTML = `<div class="empty-state">No fall incidents recorded.</div>`;
  } else {
    recentEl.innerHTML = recent
      .map((inc) => {
        const confTxt = inc.confidence != null ? `${inc.confidence}%` : "—";
        const typeTxt = inc.incident_type || "Fall Detected";
        return `
          <div class="incident-row" data-id="${inc.id}">
            <img class="incident-thumb" src="${inc.image_url}" alt="Incident snapshot" />
            <div class="incident-info">
              <div class="incident-title">
                <span>${typeTxt}</span>
                <span class="mono">${confTxt}</span>
              </div>
              <div class="incident-sub mono">${inc.timestamp} · ${alarmDeliveryLabel(inc)}</div>
            </div>
          </div>
        `;
      })
      .join("");
    recentEl.querySelectorAll(".incident-row").forEach((row) => {
      row.addEventListener("click", () => {
        const found = state.latestIncidents.find((i) => i.id === row.dataset.id);
        if (found) openIncidentModal(found);
      });
    });
  }

  // 2. Full Incident History View
  const filtered = state.latestIncidents.filter(
    (i) => state.incidentFilter === "all" || i.status === state.incidentFilter
  );
  el("incidentsSummary").textContent =
    state.latestIncidents.length === 0
      ? "No fall incidents recorded."
      : `${state.latestIncidents.length} recorded event${state.latestIncidents.length === 1 ? "" : "s"}`;

  const fullEl = el("fullIncidentsList");
  if (filtered.length === 0) {
    fullEl.innerHTML = `<div class="empty-state">No fall incidents recorded.</div>`;
  } else {
    fullEl.innerHTML = filtered
      .map((inc) => {
        const confTxt = inc.confidence != null ? `${inc.confidence}%` : "—";
        const typeTxt = inc.incident_type || "Fall Detected";
        const statusCls = inc.status === "acknowledged" ? "online" : inc.status === "new" ? "offline" : "scanning";
        return `
          <div class="incident-table-row" data-id="${inc.id}">
            <img class="incident-thumb" src="${inc.image_url}" alt="Incident snapshot" />
            <div><strong>${typeTxt}</strong></div>
            <div class="mono">${inc.timestamp}</div>
            <div class="mono">Conf: ${confTxt}</div>
            <div>${alarmDeliveryLabel(inc)}</div>
            <div><span class="state-tag ${statusCls}">${inc.status.replace("_", " ")}</span></div>
          </div>
        `;
      })
      .join("");
    fullEl.querySelectorAll(".incident-table-row").forEach((row) => {
      row.addEventListener("click", () => {
        const found = state.latestIncidents.find((i) => i.id === row.dataset.id);
        if (found) openIncidentModal(found);
      });
    });
  }
}

function updateSourceSelect(data) {
  const sel = el("sourceSelect");
  if (document.activeElement === sel) return;
  if (!data.cam_active) {
    sel.value = "";
    return;
  }
  if (data.source_type === "webcam") sel.value = "webcam";
  else if (data.source_type === "sample") sel.value = "sample";
  else if (data.source_type === "file") sel.value = "browse";
  else if (data.source_type === "url") sel.value = "url";
}

function applyTelemetry(data) {
  // Header model status subtitle
  if (data.models_loading) {
    el("modelStatusText").textContent = "Loading TinyYOLO, AlphaPose & TSSTG...";
  } else if (data.models_error) {
    el("modelStatusText").textContent = `Model Error: ${data.models_error}`;
  } else {
    el("modelStatusText").textContent = data.cam_active
      ? `Active source: ${data.source_name}`
      : "Real-time fall detection and activity recognition";
  }

  // Video stream & aspect ratio
  const wasActive = state.camActive;
  state.camActive = Boolean(data.cam_active);
  state.paused = Boolean(data.paused);

  const img = el("videoStream");
  const standby = el("standbyOverlay");
  const stage = el("videoStage");
  const liveBadge = el("liveBadge");

  if (state.camActive) {
    if (data.frame_width > 0 && data.frame_height > 0) {
      stage.style.aspectRatio = `${data.frame_width} / ${data.frame_height}`;
    }
    if (!wasActive || !img.getAttribute("src")) {
      img.src = `/video_feed?t=${Date.now()}`;
    }
    img.classList.remove("hidden");
    standby.classList.add("hidden");
    liveBadge.classList.remove("hidden");
    const badgeDot = el("liveBadgeDot");
    badgeDot.className = "status-dot";
    if (data.paused) {
      el("liveBadgeText").textContent = "PAUSED";
      badgeDot.classList.add("warning");
    } else if (data.detection_enabled) {
      el("liveBadgeText").textContent = "LIVE";
      badgeDot.classList.add("active");
    } else {
      el("liveBadgeText").textContent = "PREVIEW";
      badgeDot.classList.add("detected");
    }
  } else {
    stage.style.aspectRatio = "16 / 9";
    img.classList.add("hidden");
    img.removeAttribute("src");
    standby.classList.remove("hidden");
    liveBadge.classList.add("hidden");
    el("standbySub").textContent = data.source_error
      ? `Source error: ${data.source_error}`
      : "Select Webcam 0, open a local video file, run the sample demo, or drop a video file onto this viewport.";
  }

  updateSourceSelect(data);

  // Header controls
  el("btnStop").disabled = !state.camActive;
  el("btnPausePlay").disabled = !state.camActive;
  el("btnSnapshotNow").disabled = !state.camActive;
  el("btnIncidentsSnapshot").disabled = !state.camActive;
  el("pausePlayLabel").textContent = state.paused ? "Resume" : "Pause";

  const aiBtn = el("btnToggleAI");
  aiBtn.classList.toggle("is-on", Boolean(data.detection_enabled));
  el("aiHeaderDot").className = `status-dot ${data.detection_enabled ? "active" : ""}`;
  el("btnToggleAIText").textContent = data.detection_enabled ? "AI Detection: ON" : "AI Detection: OFF";

  // Context-aware playback controls
  const isFile = Boolean(data.cam_is_file);
  el("recordedControls").classList.toggle("hidden", !(state.camActive && isFile));
  el("livePauseNote").classList.toggle("hidden", !(state.camActive && !isFile && state.paused));

  if (data.video_progress) {
    el("videoProgressText").textContent =
      `Frame ${data.video_progress.current_frame} / ${data.video_progress.total_frames}`;
  } else {
    el("videoProgressText").textContent = "—";
  }

  // ESP32 disconnected banner above video workspace
  const esp = data.esp32 || {};
  const espBanner = el("espWarningBanner");
  if (!esp.connected) {
    espBanner.classList.remove("hidden");
    el("espWarningText").textContent = data.detection_enabled
      ? "Hardware alarm disconnected. Fall detection is active, but the ESP32 siren is not available."
      : "Hardware alarm disconnected. Connect the ESP32 to enable physical siren alerts.";
  } else {
    espBanner.classList.add("hidden");
  }

  // Fall verification / confirmed banner
  const vp = el("viewportFrame");
  const alertStrip = el("alertStrip");
  vp.classList.remove("state-verifying", "state-confirmed");
  alertStrip.classList.remove("confirmed");

  if (data.fall_status === "confirmed") {
    vp.classList.add("state-confirmed");
    alertStrip.classList.remove("hidden");
    alertStrip.classList.add("confirmed");
    el("alertStripTitle").textContent = "Fall Detected — Immediate Attention Required";
    const ts = data.confirmed_at ? `Detected at ${data.confirmed_at}` : "Confirmed";
    const hw = esp.connected ? `Delivered to ESP32 (${esp.label})` : "Hardware alarm unavailable";
    el("alertStripSub").textContent = `${ts} · ${hw}`;
    el("verifyFill").style.width = "100%";
  } else if (data.fall_status === "verifying") {
    vp.classList.add("state-verifying");
    alertStrip.classList.remove("hidden");
    const elapsed = Number(data.verify_elapsed || 0);
    const total = Math.max(0.5, Number(data.verify_total || 2.5));
    el("alertStripTitle").textContent = `Possible Fall — Verifying (${elapsed.toFixed(1)}s / ${total.toFixed(1)}s)`;
    el("alertStripSub").textContent = "System is verifying sustained fall or lying posture.";
    el("verifyFill").style.width = `${Math.min(100, (elapsed / total) * 100)}%`;
  } else {
    alertStrip.classList.add("hidden");
  }

  // Right-side analysis & Analytics view
  const activeTrack = updateProbabilityPanels(data.tracks || [], data.detection_phase);
  updateDetectionStatusBox(data, activeTrack);

  const riskVal = data.fall_risk_score;
  state.riskHistory.push(riskVal);
  if (state.riskHistory.length > 60) state.riskHistory.shift();
  const riskText = riskVal !== null && riskVal !== undefined ? `${Number(riskVal).toFixed(0)}%` : "—";
  el("fallRiskValue").textContent = riskText;
  el("analyticsRiskVal").textContent = riskText;
  drawSparklineCanvas("riskSparkline", riskVal, 44);
  drawSparklineCanvas("analyticsSparkline", riskVal, 160);

  // ESP32 hardware card
  const espBadge = el("espBadge");
  espBadge.classList.remove("online", "scanning", "offline");
  if (esp.scanning) {
    espBadge.classList.add("scanning");
    espBadge.textContent = "Scanning";
  } else if (esp.connected) {
    espBadge.classList.add("online");
    espBadge.textContent = esp.mode === "wifi" ? "Connected (Wi-Fi)" : "Connected (USB)";
  } else {
    espBadge.classList.add("offline");
    espBadge.textContent = "Offline";
  }
  el("espStatusText").textContent = esp.connected
    ? `Active on ${esp.label}`
    : `${esp.status_msg || "Hardware alarm unavailable"} — physical siren unavailable`;
  el("btnEspTest").disabled = !esp.connected;
  el("btnEspReset").disabled = !esp.connected;
  if (!state.espIpDirty && esp.wifi_ip && document.activeElement !== el("espIpInput")) {
    el("espIpInput").value = esp.wifi_ip;
  }

  // Settings sync
  const s = data.settings || {};
  el("btnToggleBbox").classList.toggle("active", Boolean(s.show_bbox));
  el("btnToggleSkeleton").classList.toggle("active", Boolean(s.show_skeleton));
  el("btnToggleYolo").classList.toggle("active", Boolean(s.show_detected));
  el("btnLoopToggle").classList.toggle("active", Boolean(s.loop));
  el("btnLoopToggle").textContent = s.loop ? "Loop: ON" : "Loop: OFF";

  document.querySelectorAll("#recordedControls .seg-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.speed) === Number(s.speed));
  });

  if (document.activeElement !== el("rngConfirmSec")) {
    el("rngConfirmSec").value = s.fall_confirm_seconds ?? 2.5;
    el("valConfirmSec").textContent = `${Number(s.fall_confirm_seconds ?? 2.5).toFixed(1)}s`;
  }
  if (document.activeElement !== el("rngFallConf")) {
    const fc = Math.round((s.fall_conf_thres ?? 0.5) * 100);
    el("rngFallConf").value = fc;
    el("valFallConf").textContent = `${fc}%`;
  }
  if (document.activeElement !== el("rngDetConf")) {
    const dc = Math.round((s.det_conf_thres ?? 0.55) * 100);
    el("rngDetConf").value = dc;
    el("valDetConf").textContent = `${dc}%`;
  }
  if (document.activeElement !== el("rngCooldown")) {
    const cd = Math.round(s.alarm_cooldown ?? 6);
    el("rngCooldown").value = cd;
    el("valCooldown").textContent = `${cd}s`;
  }
  el("chkBbox").checked = Boolean(s.show_bbox);
  el("chkSkeleton").checked = Boolean(s.show_skeleton);
  el("chkBoxes").checked = Boolean(s.show_detected);
  el("chkPcBeep").checked = Boolean(s.allow_pc_beep);
  el("chkAutoSnap").checked = Boolean(s.auto_snapshot);

  // Session stats (Analytics view)
  const sess = data.session || {};
  el("sessionStartedAt").textContent = `Started ${sess.started_at || "—"}`;
  el("statFrames").textContent = String(data.frame_count ?? 0);
  el("statFalls").textContent = String(sess.falls_count ?? 0);
  el("statPeakTracks").textContent = String(sess.peak_tracks ?? 0);
  el("statResolution").textContent =
    data.frame_width > 0 && data.frame_height > 0 ? `${data.frame_width} × ${data.frame_height}` : "—";

  // Bottom System Status Bar
  const sys = data.system || {};
  el("footerCamDot").className = `status-dot ${state.camActive ? "active" : ""}`;
  el("footerCamStatus").textContent = state.camActive ? "Camera connected" : "Camera disconnected";
  el("footerGpu").textContent = sys.gpu_name ? sys.gpu_name.replace("NVIDIA GeForce ", "") : "CPU";
  el("footerFps").textContent = state.camActive ? `FPS: ${Number(data.fps || 0).toFixed(1)}` : "FPS: —";
  el("footerLatency").textContent = data.latency_ms != null ? `Latency: ${Number(data.latency_ms).toFixed(1)} ms` : "Latency: —";
  el("footerVram").textContent = sys.device === "GPU" ? `VRAM: ${sys.vram_used_mb} / ${sys.vram_total_mb} MB` : "VRAM: N/A";
  el("footerCpu").textContent = `CPU: ${sys.cpu_pct ?? "—"}%`;
  el("footerRam").textContent = `RAM: ${sys.ram_pct ?? "—"}%`;

  // Link Phone status sync
  const phone = data.phone || {};
  const phoneCount = Number(phone.connected_count || 0);
  const phoneBtn = el("btnLinkPhone");
  phoneBtn.classList.toggle("btn-phone-linked", phoneCount > 0);
  el("phoneHeaderDot").className = `status-dot ${phoneCount > 0 ? "active" : ""}`;
  el("btnLinkPhoneText").textContent = phoneCount > 0 ? `Phone Linked (${phoneCount})` : "Link Phone";

  const phoneBadge = el("phoneModalBadge");
  phoneBadge.classList.remove("online", "offline");
  if (phoneCount > 0) {
    phoneBadge.classList.add("online");
    phoneBadge.textContent = `${phoneCount} phone${phoneCount === 1 ? "" : "s"} connected`;
  } else {
    phoneBadge.classList.add("offline");
    phoneBadge.textContent = "No phone linked";
  }

  if (!state.ntfyDirty && document.activeElement !== el("ntfyTopicInput")) {
    el("ntfyTopicInput").value = phone.ntfy_topic || "";
  }

  renderIncidents(data.incidents || []);
}

function connectTelemetry() {
  let wsOk = false;
  let pollTimer = null;

  const startPollingFallback = () => {
    if (pollTimer) return;
    pollTimer = setInterval(async () => {
      if (wsOk) return;
      try {
        const res = await fetch("/api/telemetry");
        if (res.ok) applyTelemetry(await res.json());
      } catch (_) {}
    }, 250);
  };

  fetch("/api/telemetry")
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (d) applyTelemetry(d);
    })
    .catch(() => {});

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  ws.onopen = () => {
    wsOk = true;
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  };
  ws.onmessage = (evt) => {
    wsOk = true;
    try {
      applyTelemetry(JSON.parse(evt.data));
    } catch (_) {}
  };
  ws.onerror = () => {
    wsOk = false;
    startPollingFallback();
  };
  ws.onclose = () => {
    wsOk = false;
    startPollingFallback();
    setTimeout(connectTelemetry, 1500);
  };
}

async function handleVideoUpload(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  showToast(`Opening ${file.name}...`);
  const res = await fetch("/api/camera/upload", { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Upload failed");
  }
  showToast(`Loaded ${file.name}`, "success");
}

function bindEvents() {
  // Navigation rail + shortcuts
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  el("btnHeaderSettings").addEventListener("click", () => switchView("settings"));
  el("btnViewAllIncidents").addEventListener("click", () => switchView("incidents"));

  // Source actions
  const startWebcam = async () => {
    try {
      await postJSON("/api/camera/webcam", { source: 0 });
      showToast("Webcam 0 connected", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  };
  const browseVideo = async () => {
    try {
      const res = await postJSON("/api/camera/browse");
      if (res.ok) showToast("Video file loaded", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  };
  const startSample = async () => {
    try {
      await postJSON("/api/camera/sample");
      showToast("Sample demo started", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  };
  const openUrlModal = () => {
    el("urlModal").classList.remove("hidden");
    el("streamUrlInput").focus();
  };

  el("sourceSelect").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "webcam") startWebcam();
    else if (val === "browse") browseVideo();
    else if (val === "sample") startSample();
    else if (val === "url") openUrlModal();
  });

  el("btnStandbyWebcam").addEventListener("click", startWebcam);
  el("btnStandbyBrowse").addEventListener("click", browseVideo);
  el("btnStandbySample").addEventListener("click", startSample);

  el("btnStop").addEventListener("click", async () => {
    await postJSON("/api/camera/stop");
    showToast("Monitoring stopped");
  });

  el("btnToggleAI").addEventListener("click", async () => {
    const res = await postJSON("/api/detection/toggle");
    showToast(res.detection_enabled ? "AI detection enabled" : "AI detection paused", "success");
  });

  el("btnPausePlay").addEventListener("click", () =>
    postJSON("/api/playback", { paused: !state.paused })
  );

  document.querySelectorAll("#recordedControls .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () =>
      postJSON("/api/playback", { speed: Number(btn.dataset.speed) })
    );
  });

  el("btnLoopToggle").addEventListener("click", () =>
    postJSON("/api/settings", { loop: !el("btnLoopToggle").classList.contains("active") })
  );

  el("btnToggleBbox").addEventListener("click", () =>
    postJSON("/api/settings", { show_bbox: !el("btnToggleBbox").classList.contains("active") })
  );
  el("btnToggleSkeleton").addEventListener("click", () =>
    postJSON("/api/settings", { show_skeleton: !el("btnToggleSkeleton").classList.contains("active") })
  );
  el("btnToggleYolo").addEventListener("click", () =>
    postJSON("/api/settings", { show_detected: !el("btnToggleYolo").classList.contains("active") })
  );

  const captureSnapshot = async () => {
    try {
      await postJSON("/api/snapshot");
      showToast("Snapshot saved", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  };
  el("btnSnapshotNow").addEventListener("click", captureSnapshot);
  el("btnIncidentsSnapshot").addEventListener("click", captureSnapshot);

  el("btnFullscreen").addEventListener("click", () => {
    const target = el("viewportFrame");
    if (!document.fullscreenElement) {
      target.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  });

  el("btnAckReset").addEventListener("click", async () => {
    await postJSON("/api/esp32/reset");
    showToast("Alert acknowledged and reset");
  });

  // Drag & Drop video
  const stage = el("videoStage");
  ["dragenter", "dragover"].forEach((ev) =>
    stage.addEventListener(ev, (e) => {
      e.preventDefault();
      stage.classList.add("drag-over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    stage.addEventListener(ev, (e) => {
      e.preventDefault();
      stage.classList.remove("drag-over");
    })
  );
  stage.addEventListener("drop", async (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      try {
        await handleVideoUpload(file);
      } catch (err) {
        showToast(err.message, "error");
      }
    }
  });

  // ESP32 controls
  el("espIpInput").addEventListener("input", () => {
    state.espIpDirty = true;
  });
  const reconnectEsp = async () => {
    state.espIpDirty = false;
    await postJSON("/api/esp32/connect", { ip: el("espIpInput").value });
    showToast("Connecting to ESP32...");
  };
  el("btnEspConnect").addEventListener("click", reconnectEsp);
  el("btnBannerReconnect").addEventListener("click", async () => {
    await postJSON("/api/esp32/scan");
    showToast("Scanning local network for ESP32...");
  });
  el("btnEspScan").addEventListener("click", async () => {
    state.espIpDirty = false;
    await postJSON("/api/esp32/scan");
    showToast("Scanning local network for ESP32...");
  });
  el("btnEspTest").addEventListener("click", async () => {
    try {
      await postJSON("/api/esp32/test");
      showToast("ESP32 test siren triggered", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  });
  el("btnEspReset").addEventListener("click", async () => {
    await postJSON("/api/esp32/reset");
    showToast("ESP32 alarm reset");
  });

  // Settings view bindings
  el("rngConfirmSec").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    el("valConfirmSec").textContent = `${v.toFixed(1)}s`;
    postJSON("/api/settings", { fall_confirm_seconds: v });
  });
  el("rngFallConf").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    el("valFallConf").textContent = `${v}%`;
    postJSON("/api/settings", { fall_conf_thres: v / 100 });
  });
  el("rngDetConf").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    el("valDetConf").textContent = `${v}%`;
    postJSON("/api/settings", { det_conf_thres: v / 100 });
  });
  el("rngCooldown").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    el("valCooldown").textContent = `${v}s`;
    postJSON("/api/settings", { alarm_cooldown: v });
  });

  el("chkBbox").addEventListener("change", (e) =>
    postJSON("/api/settings", { show_bbox: e.target.checked })
  );
  el("chkSkeleton").addEventListener("change", (e) =>
    postJSON("/api/settings", { show_skeleton: e.target.checked })
  );
  el("chkBoxes").addEventListener("change", (e) =>
    postJSON("/api/settings", { show_detected: e.target.checked })
  );
  el("chkPcBeep").addEventListener("change", (e) =>
    postJSON("/api/settings", { allow_pc_beep: e.target.checked })
  );
  el("chkAutoSnap").addEventListener("change", (e) =>
    postJSON("/api/settings", { auto_snapshot: e.target.checked })
  );

  // Stream URL modal
  const closeUrlModal = () => el("urlModal").classList.add("hidden");
  el("btnCancelUrl").addEventListener("click", closeUrlModal);
  el("btnCloseUrl").addEventListener("click", closeUrlModal);
  el("btnConfirmUrl").addEventListener("click", async () => {
    const src = el("streamUrlInput").value.trim();
    if (!src) return;
    try {
      await postJSON("/api/camera/url", { source: src });
      closeUrlModal();
      showToast("Source connected", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  });

  // Incident filters & modal
  document.querySelectorAll("#incidentFilters .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#incidentFilters .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.incidentFilter = btn.dataset.filter;
      renderIncidents(state.latestIncidents);
    });
  });

  el("btnCloseSnapModal").addEventListener("click", () =>
    el("snapshotModal").classList.add("hidden")
  );
  el("btnMarkAck").addEventListener("click", async () => {
    if (!state.activeIncidentId) return;
    await postJSON(`/api/incidents/${state.activeIncidentId}/status`, { status: "acknowledged" });
    el("snapshotModal").classList.add("hidden");
  });
  el("btnMarkFalse").addEventListener("click", async () => {
    if (!state.activeIncidentId) return;
    await postJSON(`/api/incidents/${state.activeIncidentId}/status`, { status: "false_alarm" });
    el("snapshotModal").classList.add("hidden");
  });
  el("btnClearIncidents").addEventListener("click", async () => {
    await fetch("/api/incidents", { method: "DELETE" });
    showToast("Incident history cleared");
  });

  // Link Phone modal
  const renderQrSvg = async (url) => {
    const box = el("phoneQrBox");
    if (!url) return;
    state.phoneSelectedUrl = url;
    el("phoneUrlPreview").textContent = url;
    box.classList.remove("error");
    box.textContent = "Generating QR code...";
    try {
      const res = await fetch(`/api/phone/qr?url=${encodeURIComponent(url)}&t=${Date.now()}`);
      if (!res.ok) {
        throw new Error(res.status === 404
          ? "Server restart needed: close the old Run_Dashboard window and reopen Run_Dashboard.bat."
          : `QR error (${res.status})`);
      }
      const svgText = await res.text();
      if (!svgText.includes("<svg")) {
        throw new Error("Invalid QR response from server.");
      }
      box.innerHTML = svgText;
    } catch (err) {
      box.classList.add("error");
      box.textContent = err.message || "Unable to load QR code.";
    }
  };

  const openPhoneModal = async () => {
    const box = el("phoneQrBox");
    box.classList.remove("error");
    box.textContent = "Loading phone link...";
    el("phoneModal").classList.remove("hidden");
    try {
      const res = await fetch(`/api/phone/info?t=${Date.now()}`);
      if (!res.ok) {
        throw new Error(
          res.status === 404
            ? "Old server is still running. Close the Run_Dashboard window and relaunch Run_Dashboard.bat."
            : `Failed to fetch phone info (${res.status})`
        );
      }
      const info = await res.json();
      const urls = info.urls && info.urls.length ? info.urls : [info.primary_url];
      state.phoneUrls = urls;
      const sel = el("phoneUrlSelect");
      sel.innerHTML = urls.map((u) => `<option value="${u}">${u}</option>`).join("");
      const chosen = urls.includes(state.phoneSelectedUrl) ? state.phoneSelectedUrl : urls[0];
      sel.value = chosen;
      el("phoneUrlPreview").textContent = chosen;
      if (!state.ntfyDirty) {
        el("ntfyTopicInput").value = info.ntfy_topic || "";
      }
      if (chosen === info.primary_url && info.qr_svg && info.qr_svg.includes("<svg")) {
        state.phoneSelectedUrl = chosen;
        box.innerHTML = info.qr_svg;
      } else {
        await renderQrSvg(chosen);
      }
    } catch (err) {
      box.classList.add("error");
      box.textContent = err.message || "Could not reach server.";
    }
  };

  el("btnLinkPhone").addEventListener("click", openPhoneModal);
  el("btnClosePhoneModal").addEventListener("click", () => {
    el("phoneModal").classList.add("hidden");
  });
  el("phoneModal").addEventListener("click", (e) => {
    if (e.target === el("phoneModal")) {
      el("phoneModal").classList.add("hidden");
    }
  });
  el("phoneUrlSelect").addEventListener("change", (e) => {
    renderQrSvg(e.target.value);
  });
  el("btnCopyPhoneUrl").addEventListener("click", async () => {
    const url = el("phoneUrlSelect").value;
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      showToast("Phone link copied to clipboard", "success");
    } catch (_) {
      showToast(url);
    }
  });
  el("btnTestPhoneAlert").addEventListener("click", async () => {
    try {
      const res = await postJSON("/api/phone/test");
      const n = res.connected_count || 0;
      showToast(
        n > 0 ? `Test alert sent to ${n} linked phone${n === 1 ? "" : "s"}` : "Test alert triggered (link a phone to view)",
        "success"
      );
    } catch (e) {
      showToast(e.message, "error");
    }
  });
  el("ntfyTopicInput").addEventListener("input", () => {
    state.ntfyDirty = true;
  });
  el("btnSaveNtfy").addEventListener("click", async () => {
    state.ntfyDirty = false;
    try {
      const res = await postJSON("/api/phone/ntfy", { topic: el("ntfyTopicInput").value });
      el("ntfyTopicInput").value = res.ntfy_topic || "";
      showToast(res.ntfy_topic ? `Push topic saved: ${res.ntfy_topic}` : "Push topic cleared", "success");
    } catch (e) {
      showToast(e.message, "error");
    }
  });
}

renderProbRows("actionBars");
renderProbRows("analyticsBars");
bindEvents();
connectTelemetry();
