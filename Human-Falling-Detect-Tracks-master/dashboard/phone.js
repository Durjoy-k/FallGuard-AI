const phoneState = {
  clientId: `p-${Math.random().toString(36).slice(2, 10)}`,
  audioCtx: null,
  alertsUnlocked: false,
  lastAlertId: "",
  feedEnabled: false,
  camActive: false,
  dismissedAlertId: "",
  recentAlerts: [],
};

const el = (id) => document.getElementById(id);

function unlockAudioAndNotifications() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx && !phoneState.audioCtx) {
      phoneState.audioCtx = new AudioCtx();
    }
    if (phoneState.audioCtx && phoneState.audioCtx.state === "suspended") {
      phoneState.audioCtx.resume();
    }
    phoneState.alertsUnlocked = true;
  } catch (_) {}

  if ("Notification" in window && Notification.permission === "default") {
    Notification.requestPermission().catch(() => {});
  }

  // Play short confirmation chirp
  playAlertTone(1);
  el("soundCard").classList.add("enabled");
  el("soundTitle").textContent = "Phone Sound & Vibration Enabled";
  el("soundSub").textContent = "You will hear an alert and feel vibration when someone falls.";
  el("btnEnableAlerts").textContent = "Enabled";
}

function playAlertTone(cycles = 3) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!phoneState.audioCtx) {
      phoneState.audioCtx = new AudioCtx();
    }
    const ctx = phoneState.audioCtx;
    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }
    const now = ctx.currentTime;
    for (let i = 0; i < cycles; i++) {
      const start = now + i * 0.36;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(i % 2 === 0 ? 880 : 680, start);
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.exponentialRampToValueAtTime(0.35, start + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.30);
    }
  } catch (_) {}
}

function triggerBrowserNotification(title, body) {
  if (!("Notification" in window)) return;
  if (Notification.permission === "granted") {
    try {
      new Notification(title, {
        body,
        tag: "fallguard-emergency",
        requireInteraction: true,
      });
    } catch (_) {}
  }
}

function triggerPhoneVibration() {
  if ("vibrate" in navigator) {
    try {
      navigator.vibrate([400, 150, 400, 150, 600]);
    } catch (_) {}
  }
}

function renderRecentAlerts() {
  const list = el("phoneAlertList");
  el("phoneAlertCount").textContent = `${phoneState.recentAlerts.length} alert${phoneState.recentAlerts.length === 1 ? "" : "s"}`;

  if (phoneState.recentAlerts.length === 0) {
    list.innerHTML = `<div class="empty-note">No fall notifications yet. Keep this page open to receive instant alerts.</div>`;
    return;
  }

  list.innerHTML = phoneState.recentAlerts
    .map((a) => {
      const imgHtml = a.snapshot_url
        ? `<img class="alert-item-thumb" src="${a.snapshot_url}" alt="Snapshot" />`
        : "";
      const confTxt = a.confidence != null ? ` · ${a.confidence}%` : "";
      const testTxt = a.is_test ? " (Test)" : "";
      return `
        <div class="alert-item">
          ${imgHtml}
          <div class="alert-item-body">
            <div class="alert-item-title">${a.title}${testTxt}</div>
            <div class="alert-item-sub mono">${a.timestamp}${confTxt}</div>
          </div>
        </div>
      `;
    })
    .join("");
}

function updateFeedVisibility() {
  const wrap = el("phoneFeedWrap");
  const img = el("phoneVideoFeed");
  const empty = el("phoneFeedEmpty");

  if (!phoneState.feedEnabled) {
    wrap.classList.add("hidden");
    img.removeAttribute("src");
    return;
  }

  wrap.classList.remove("hidden");
  if (phoneState.camActive) {
    empty.classList.add("hidden");
    img.classList.remove("hidden");
    if (!img.getAttribute("src")) {
      img.src = `/video_feed?t=${Date.now()}`;
    }
  } else {
    img.classList.add("hidden");
    img.removeAttribute("src");
    empty.classList.remove("hidden");
  }
}

function applyPhoneTelemetry(data) {
  const pill = el("connPill");
  pill.classList.remove("offline");
  pill.classList.add("online");
  pill.textContent = "Connected";

  phoneState.camActive = Boolean(data.cam_active);
  updateFeedVisibility();

  // Status card
  const card = el("phoneStatusCard");
  const titleEl = el("phoneStatusTitle");
  const subEl = el("phoneStatusSub");
  const confEl = el("phoneConf");
  const vTrack = el("phoneVerifyTrack");
  const vFill = el("phoneVerifyFill");

  card.className = "card status-card";
  vTrack.classList.add("hidden");

  const tracks = data.tracks || [];
  const topTrack = tracks[0] || null;
  const phase = data.detection_phase;

  if (data.fall_status === "confirmed") {
    card.classList.add("confirmed");
    titleEl.textContent = "Someone has fallen!";
    subEl.textContent = data.confirmed_at ? `Confirmed at ${data.confirmed_at}` : "Emergency alert active";
    confEl.textContent = topTrack?.confidence != null ? `${Number(topTrack.confidence).toFixed(0)}%` : "ALERT";
  } else if (phase === "verifying") {
    card.classList.add("verifying");
    const elapsed = Number(data.verify_elapsed || 0);
    const total = Math.max(0.5, Number(data.verify_total || 2.5));
    titleEl.textContent = "Possible Fall";
    subEl.textContent = `Verifying posture (${elapsed.toFixed(1)}s / ${total.toFixed(1)}s)`;
    confEl.textContent = topTrack?.confidence != null ? `${Number(topTrack.confidence).toFixed(0)}%` : "—";
    vTrack.classList.remove("hidden");
    vFill.style.width = `${Math.min(100, (elapsed / total) * 100)}%`;
  } else if (phase === "monitoring_stopped") {
    titleEl.textContent = "Monitoring Stopped";
    subEl.textContent = data.cam_active ? "AI detection is turned off on PC" : "Waiting for camera source on PC";
    confEl.textContent = "—";
  } else if (phase === "no_tracks") {
    card.classList.add("normal");
    titleEl.textContent = "Area Clear";
    subEl.textContent = "AI monitoring active · no person in view";
    confEl.textContent = "—";
  } else if (phase === "awaiting_tracking") {
    card.classList.add("normal");
    titleEl.textContent = "Person Detected";
    subEl.textContent = topTrack ? `Buffering skeleton (${topTrack.buffer_frames}/30)` : "Confirming track";
    confEl.textContent = "—";
  } else {
    card.classList.add("normal");
    titleEl.textContent = topTrack?.action || "Normal Activity";
    subEl.textContent = topTrack ? `Tracking person #${topTrack.id}` : "Monitoring active";
    confEl.textContent = topTrack?.confidence != null ? `${Number(topTrack.confidence).toFixed(0)}%` : "—";
  }

  // Phone Notification Card
  const alert = data.phone?.alert || {};
  const notifyCard = el("fallNotifyCard");
  const isActive = Boolean(alert.active) && alert.id && alert.id !== phoneState.dismissedAlertId;

  if (isActive) {
    notifyCard.classList.remove("hidden");
    el("notifyTag").textContent = alert.is_test ? "TEST ALERT" : "EMERGENCY ALERT";
    el("notifyTime").textContent = alert.time_short || "--:--:--";
    el("notifyHeadline").textContent = alert.title || "Someone has fallen!";

    const parts = [alert.message || "Someone has fallen! Immediate attention required."];
    if (alert.track_id != null) parts.push(`Person #${alert.track_id}`);
    if (alert.confidence != null) parts.push(`${alert.confidence}% confidence`);
    el("notifyDetail").textContent = parts.join(" · ");

    const snap = el("notifySnapshot");
    if (alert.snapshot_url) {
      snap.src = alert.snapshot_url;
      snap.classList.remove("hidden");
    } else {
      snap.classList.add("hidden");
    }

    document.title = "🚨 Someone has fallen! — FallGuard AI";

    if (alert.id !== phoneState.lastAlertId) {
      phoneState.lastAlertId = alert.id;
      if (!phoneState.recentAlerts.some((x) => x.id === alert.id)) {
        phoneState.recentAlerts.unshift(alert);
        phoneState.recentAlerts = phoneState.recentAlerts.slice(0, 15);
        renderRecentAlerts();
      }
      playAlertTone(4);
      triggerPhoneVibration();
      triggerBrowserNotification("FallGuard AI", "Someone has fallen! Immediate attention required.");
    }
  } else {
    notifyCard.classList.add("hidden");
    document.title = "FallGuard AI — Phone Alerts";
  }
}

function connectPhoneTelemetry() {
  let wsOk = false;
  let pollTimer = null;

  const markOffline = () => {
    const pill = el("connPill");
    pill.classList.remove("online");
    pill.classList.add("offline");
    pill.textContent = "Reconnecting...";
  };

  const startPoll = () => {
    if (pollTimer) return;
    pollTimer = setInterval(async () => {
      if (wsOk) return;
      try {
        const res = await fetch(`/api/telemetry?client=phone&cid=${encodeURIComponent(phoneState.clientId)}`);
        if (res.ok) applyPhoneTelemetry(await res.json());
      } catch (_) {
        markOffline();
      }
    }, 350);
  };

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry?client=phone`);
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
      applyPhoneTelemetry(JSON.parse(evt.data));
    } catch (_) {}
  };
  ws.onerror = () => {
    wsOk = false;
    markOffline();
    startPoll();
  };
  ws.onclose = () => {
    wsOk = false;
    markOffline();
    startPoll();
    setTimeout(connectPhoneTelemetry, 1500);
  };
}

el("btnEnableAlerts").addEventListener("click", unlockAudioAndNotifications);

el("btnPhoneAck").addEventListener("click", async () => {
  if (phoneState.lastAlertId) {
    phoneState.dismissedAlertId = phoneState.lastAlertId;
  }
  el("fallNotifyCard").classList.add("hidden");
  document.title = "FallGuard AI — Phone Alerts";
  try {
    await fetch("/api/phone/acknowledge", { method: "POST" });
  } catch (_) {}
});

el("btnToggleFeed").addEventListener("click", () => {
  phoneState.feedEnabled = !phoneState.feedEnabled;
  el("btnToggleFeed").textContent = phoneState.feedEnabled ? "Hide Feed" : "Show Feed";
  updateFeedVisibility();
});

connectPhoneTelemetry();
