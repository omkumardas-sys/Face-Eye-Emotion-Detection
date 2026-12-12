// Technology: JavaScript (WebRTC getUserMedia + Fetch API)
// Purpose: open the webcam, send a frame to the FastAPI backend at a fixed interval,
//          and show the returned expression. Only one request is in flight at a time.

const API_BASE = window.location.protocol.startsWith("http")
  ? window.location.origin
  : "http://127.0.0.1:8000"; // used only if this page is opened as a local file

const $ = (id) => document.getElementById(id);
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

// ---------- API connection status ----------
async function checkApi() {
  try {
    const res = await fetch(API_BASE + "/api/health");
    const data = await res.json();
    if (data.model_loaded) setBadge($("apiStatus"), "API: connected, model loaded", "on");
    else setBadge($("apiStatus"), "API: connected, model NOT trained yet", "bad");
  } catch (e) {
    setBadge($("apiStatus"), "API: disconnected", "bad");
  }
}

// ---------- Camera ----------
async function startCamera() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("This browser cannot access the camera. Open http://127.0.0.1:8000/ in Chrome, Edge or Firefox.");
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

    const res = await fetch(API_BASE + "/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Server error " + res.status);
    showError("");
    setBadge($("apiStatus"), "API: connected", "on");
    showResult(data);
  } catch (e) {
    setBadge($("apiStatus"), "API: disconnected", "bad");
    showError("Detection problem: " + e.message);
  } finally {
    requestInFlight = false;
    // wait for the remaining time of the chosen interval, then send the next frame
    const elapsed = performance.now() - started;
    scheduleNext(Math.max(0, getInterval() - elapsed));
  }
}

// ---------- Show results ----------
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
  setBadge($("eyeStatus"), data.eyes_detected > 0 ? data.eyes_detected + " eye(s) detected" : "Not detected",
           data.eyes_detected > 0 ? "on" : "off");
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
    Object.values(face.eyes).forEach((eye) => { if (eye) ctx.strokeRect(eye[0], eye[1], eye[2], eye[3]); });
  });
}

// ---------- Events ----------
$("startCamera").addEventListener("click", startCamera);
$("stopCamera").addEventListener("click", stopCamera);
$("startDetection").addEventListener("click", startDetection);
$("stopDetection").addEventListener("click", stopDetection);
window.addEventListener("beforeunload", stopCamera);
checkApi();
setInterval(checkApi, 5000);
