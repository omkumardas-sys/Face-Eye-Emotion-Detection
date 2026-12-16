// Technology: JavaScript (WebRTC getUserMedia + Fetch API)
// Purpose: Standalone frontend client that captures webcam frames, sends them to the
//          separate FastAPI backend, and displays database-persisted history & stats.

const $ = (id) => document.getElementById(id);

function resolveInitialApiBase() {
  const params = new URLSearchParams(window.location.search);
  const queryUrl = params.get("api");
  if (queryUrl) return queryUrl.replace(/\/+$/, "");

  const saved = window.localStorage.getItem("apiBaseUrl");
  if (saved) return saved.replace(/\/+$/, "");

  const configured = window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL;
  return (configured || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

let apiBase = resolveInitialApiBase();
const video = $("video"), overlay = $("overlay"), captureCanvas = document.createElement("canvas");

let stream = null;
let detecting = false;
let requestInFlight = false;
let timerId = null;

function setBadge(el, text, kind) {
  el.textContent = text;
  el.className = "badge badge-" + kind;
}

function showError(message) {
  const box = $("error");
  box.textContent = message || "";
  box.hidden = !message;
}

function applyApiUrl() {
  const raw = $("apiUrlInput").value.trim().replace(/\/+$/, "");
  if (!raw) return;
  apiBase = raw;
  window.localStorage.setItem("apiBaseUrl", apiBase);
  showError("");
  checkApi();
  refreshDashboardData();
}

// ---------- API & Database connection status ----------
async function checkApi() {
  try {
    const res = await fetch(apiBase + "/api/health");
    const data = await res.json();
    if (data.model_loaded) setBadge($("apiStatus"), "API: connected, model loaded", "on");
    else setBadge($("apiStatus"), "API: connected, model NOT trained yet", "bad");

    if (data.database_connected) setBadge($("dbStatus"), "DB: connected", "on");
    else setBadge($("dbStatus"), "DB: disconnected", "bad");
  } catch (e) {
    setBadge($("apiStatus"), "API: disconnected", "bad");
    setBadge($("dbStatus"), "DB: unknown", "off");
  }
}

// ---------- Camera ----------
async function startCamera() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("This browser cannot access the camera. Open the frontend over http://127.0.0.1 or localhost.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    video.srcObject = stream;
    $("placeholder").hidden = true;
    $("startCamera").disabled = true;
    $("stopCamera").disabled = false;
    $("startDetection").disabled = false;
  } catch (e) {
    if (e.name === "NotAllowedError") showError("Camera permission was denied. Allow camera access and try again.");
    else if (e.name === "NotFoundError") showError("No camera was found on this device.");
    else showError("Could not open the camera: " + e.message);
  }
}

function stopCamera() {
  stopDetection();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  $("placeholder").hidden = false;
  $("startCamera").disabled = false;
  $("stopCamera").disabled = true;
  $("startDetection").disabled = true;
}

// ---------- Detection loop ----------
function startDetection() {
  if (!stream || detecting) return;
  detecting = true;
  $("startDetection").disabled = true;
  $("stopDetection").disabled = false;
  setBadge($("detectStatus"), "Running", "on");
  scheduleNext(0);
}

function stopDetection() {
  detecting = false;
  clearTimeout(timerId);
  $("startDetection").disabled = !stream;
  $("stopDetection").disabled = true;
  setBadge($("detectStatus"), "Stopped", "off");
  clearOverlay();
}

function scheduleNext(delay) {
  clearTimeout(timerId);
  if (detecting) timerId = setTimeout(captureAndSend, delay);
}

function getInterval() {
  return parseInt($("interval").value, 10) || 500;
}

async function captureAndSend() {
  if (!detecting || requestInFlight || !video.videoWidth) {
    scheduleNext(getInterval());
    return;
  }
  requestInFlight = true;
  const started = performance.now();
  try {
    captureCanvas.width = video.videoWidth;
    captureCanvas.height = video.videoHeight;
    captureCanvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise((r) => captureCanvas.toBlob(r, "image/jpeg", 0.8));
    const form = new FormData();
    form.append("file", blob, "frame.jpg");

    const saveLog = $("saveToDb").checked ? "true" : "false";
    const res = await fetch(`${apiBase}/api/predict?save_log=${saveLog}&source=web`, {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Server error " + res.status);
    showError("");
    setBadge($("apiStatus"), "API: connected", "on");
    showResult(data);
    if ($("saveToDb").checked) {
      refreshDashboardData();
    }
  } catch (e) {
    setBadge($("apiStatus"), "API: disconnected", "bad");
    showError("Detection problem: " + e.message);
  } finally {
    requestInFlight = false;
    const elapsed = performance.now() - started;
    scheduleNext(Math.max(0, getInterval() - elapsed));
  }
}

// ---------- Show live results ----------
function showResult(data) {
  if (!data.face_detected) {
    $("emotion").textContent = "No face";
    setBadge($("faceStatus"), "Not detected", "off");
    setBadge($("eyeStatus"), "Not detected", "off");
    clearOverlay();
    return;
  }
  $("emotion").textContent = data.emotion;
  setBadge($("faceStatus"), (data.faces.length > 1 ? data.faces.length + " faces" : "Detected"), "on");
  setBadge(
    $("eyeStatus"),
    data.eyes_detected > 0 ? data.eyes_detected + " eye(s) detected" : "Not detected",
    data.eyes_detected > 0 ? "on" : "off"
  );
  drawBoxes(data.faces);
}

function clearOverlay() {
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

function drawBoxes(faces) {
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.lineWidth = 3;
  faces.forEach((face) => {
    const [x, y, w, h] = face.box;
    ctx.strokeStyle = "#22c55e";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "#22c55e";
    ctx.font = "20px sans-serif";
    ctx.fillText(face.emotion, x, Math.max(20, y - 8));
    ctx.strokeStyle = "#38bdf8";
    Object.values(face.eyes).forEach((eye) => {
      if (eye) ctx.strokeRect(eye[0], eye[1], eye[2], eye[3]);
    });
  });
}

// ---------- Database History & Stats ----------
async function fetchStats() {
  try {
    const res = await fetch(apiBase + "/api/stats");
    if (!res.ok) return;
    const data = await res.json();
    $("statTotal").textContent = data.total_predictions ?? 0;
    $("statFaces").textContent = data.faces_detected_count ?? 0;
    $("statNoFace").textContent = data.no_face_count ?? 0;

    const breakdown = $("emotionBreakdown");
    breakdown.replaceChildren();
    const entries = Object.entries(data.emotion_counts || {});
    entries.forEach(([label, count]) => {
      const pill = document.createElement("span");
      pill.className = "breakdown-pill";
      pill.textContent = `${label}: ${count}`;
      breakdown.appendChild(pill);
    });
  } catch (e) {
    // Health check already displays backend connectivity status.
  }
}

async function fetchHistory() {
  try {
    const emotion = $("historyFilter").value;
    const qs = new URLSearchParams({ limit: "15" });
    if (emotion) qs.set("emotion", emotion);

    const res = await fetch(`${apiBase}/api/history?${qs.toString()}`);
    if (!res.ok) return;
    const data = await res.json();
    renderHistory(data.items || []);
  } catch (e) {
    // Health check already displays backend connectivity status.
  }
}

function renderHistory(items) {
  const tbody = $("historyBody");
  tbody.replaceChildren();
  if (!items.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 5;
    cell.className = "empty-cell";
    cell.textContent = "No detection history yet.";
    row.appendChild(cell);
    tbody.appendChild(row);
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("tr");

    const timeCell = document.createElement("td");
    timeCell.textContent = item.created_at
      ? new Date(item.created_at).toLocaleTimeString()
      : "-";

    const emotionCell = document.createElement("td");
    emotionCell.textContent = item.face_detected ? (item.emotion || "Unknown") : "No face";

    const facesCell = document.createElement("td");
    facesCell.textContent = String(item.faces_count ?? 0);

    const eyesCell = document.createElement("td");
    eyesCell.textContent = String(item.eyes_detected ?? 0);

    const sourceCell = document.createElement("td");
    sourceCell.textContent = item.source || "web";

    row.append(timeCell, emotionCell, facesCell, eyesCell, sourceCell);
    tbody.appendChild(row);
  });
}

async function clearHistory() {
  try {
    const res = await fetch(apiBase + "/api/history", { method: "DELETE" });
    if (!res.ok) throw new Error("Failed to clear history");
    await refreshDashboardData();
  } catch (e) {
    showError("Could not clear database history: " + e.message);
  }
}

function refreshDashboardData() {
  return Promise.all([fetchStats(), fetchHistory()]);
}

// ---------- Events ----------
$("apiUrlInput").value = apiBase;
$("applyApiUrl").addEventListener("click", applyApiUrl);
$("startCamera").addEventListener("click", startCamera);
$("stopCamera").addEventListener("click", stopCamera);
$("startDetection").addEventListener("click", startDetection);
$("stopDetection").addEventListener("click", stopDetection);
$("refreshHistory").addEventListener("click", refreshDashboardData);
$("historyFilter").addEventListener("change", fetchHistory);
$("clearHistory").addEventListener("click", clearHistory);
window.addEventListener("beforeunload", stopCamera);

checkApi();
refreshDashboardData();
setInterval(checkApi, 5000);
