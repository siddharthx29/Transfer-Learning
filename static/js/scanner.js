/**
 * =========================================================================
 *  Face Recognition Scanner — Client-Side JavaScript
 *  --------------------------------------------------
 *  Handles webcam access, frame capture, face scanning via the backend API,
 *  and all UI state transitions (idle → scanning → granted/denied).
 * =========================================================================
 */

// ── DOM Elements ──
const video = document.getElementById("webcam-video");
const canvas = document.getElementById("captureCanvas");
const ctx = canvas.getContext("2d");
const webcamContainer = document.getElementById("webcamContainer");
const faceIndicator = document.getElementById("faceIndicator");
const statusBadge = document.getElementById("statusBadge");
const statusText = document.getElementById("statusText");
const recognitionResult = document.getElementById("recognitionResult");
const resultIcon = document.getElementById("resultIcon");
const resultName = document.getElementById("resultName");
const resultConfidence = document.getElementById("resultConfidence");
const confidenceFill = document.getElementById("confidenceFill");
const btnScan = document.getElementById("btnScan");
const btnAccess = document.getElementById("btnAccess");
const btnRetry = document.getElementById("btnRetry");

// ── State ──
let stream = null;
let scanning = false;
let scanInterval = null;
let scanAttempts = 0;
const MAX_SCAN_ATTEMPTS = 30;  // ~15 seconds of scanning


// ─────────────────────────────────────────────────────────────────────────────
//  Initialization
// ─────────────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
    checkModelStatus();
    initWebcam();
});


async function checkModelStatus() {
    try {
        const res = await fetch("/status");
        const data = await res.json();

        document.getElementById("modelStatus").textContent =
            data.model_loaded ? "Ready" : "Not Found";
        document.getElementById("classCount").textContent =
            data.classes.length > 0 ? data.classes.length : "-";
        document.getElementById("thresholdValue").textContent =
            data.threshold + "%";

        if (!data.model_loaded) {
            setStatus("idle", "Model not loaded");
            btnScan.disabled = true;
        }
    } catch (err) {
        console.error("Failed to check model status:", err);
    }
}


async function initWebcam() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        });
        video.srcObject = stream;
        video.play();
        faceIndicator.textContent = "Position your face in the frame";
        faceIndicator.className = "face-indicator";
    } catch (err) {
        console.error("Webcam access denied:", err);
        faceIndicator.textContent = "Camera access denied";
        faceIndicator.className = "face-indicator not-detected";
        btnScan.disabled = true;
    }
}


// ─────────────────────────────────────────────────────────────────────────────
//  Scanning
// ─────────────────────────────────────────────────────────────────────────────

function startScanning() {
    if (scanning) return;
    scanning = true;
    scanAttempts = 0;

    // Update UI
    webcamContainer.className = "webcam-container scanning";
    setStatus("scanning", "Scanning face...");
    btnScan.innerHTML = '<div class="spinner"></div> Scanning...';
    btnScan.disabled = true;
    btnAccess.style.display = "none";
    btnRetry.style.display = "none";
    hideResult();

    // Start capturing frames and sending to backend
    scanInterval = setInterval(captureAndScan, 500);
}


function stopScanning() {
    scanning = false;
    if (scanInterval) {
        clearInterval(scanInterval);
        scanInterval = null;
    }
}


async function captureAndScan() {
    if (!scanning) return;

    scanAttempts++;

    // Timeout after MAX_SCAN_ATTEMPTS
    if (scanAttempts > MAX_SCAN_ATTEMPTS) {
        stopScanning();
        showDenied("No face recognized", 0);
        return;
    }

    // Capture current frame
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    const imageData = canvas.toDataURL("image/jpeg", 0.8);

    try {
        const res = await fetch("/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: imageData })
        });
        const data = await res.json();

        if (data.success && data.faces && data.faces.length > 0) {
            faceIndicator.textContent = "Face detected";
            faceIndicator.className = "face-indicator detected";

            if (data.authenticated) {
                stopScanning();
                showGranted(data.person, data.faces[0].confidence);
            } else {
                // Keep scanning but show intermediate status
                const face = data.faces[0];
                faceIndicator.textContent = `Analyzing: ${face.label} (${face.confidence}%)`;
            }
        } else {
            faceIndicator.textContent = data.error || "No face detected";
            faceIndicator.className = "face-indicator not-detected";
        }
    } catch (err) {
        console.error("Scan error:", err);
    }
}


// ─────────────────────────────────────────────────────────────────────────────
//  Results Display
// ─────────────────────────────────────────────────────────────────────────────

function showGranted(name, confidence) {
    webcamContainer.className = "webcam-container success";
    setStatus("granted", "Access Granted");

    // Show result
    recognitionResult.className = "recognition-result visible granted";
    resultIcon.innerHTML = "&#9989;";
    resultName.textContent = `Welcome, ${name}!`;
    resultName.style.color = "var(--success)";
    resultConfidence.textContent = `Confidence: ${confidence}%`;
    confidenceFill.className = "fill high";
    confidenceFill.style.width = `${confidence}%`;

    // Show buttons
    btnScan.style.display = "none";
    btnAccess.style.display = "flex";
    btnRetry.style.display = "flex";
    btnScan.innerHTML = "&#128247; Start Face Scan";
    btnScan.disabled = false;

    faceIndicator.textContent = `Identified: ${name}`;
    faceIndicator.className = "face-indicator detected";
}


function showDenied(reason, confidence) {
    webcamContainer.className = "webcam-container denied";
    setStatus("denied", "Access Denied");

    // Show result
    recognitionResult.className = "recognition-result visible denied";
    resultIcon.innerHTML = "&#10060;";
    resultName.textContent = reason || "Face not recognized";
    resultName.style.color = "var(--danger)";
    resultConfidence.textContent = confidence > 0
        ? `Confidence: ${confidence}% (below threshold)`
        : "Could not identify face";
    confidenceFill.className = "fill low";
    confidenceFill.style.width = `${confidence}%`;

    // Show buttons
    btnScan.style.display = "none";
    btnAccess.style.display = "none";
    btnRetry.style.display = "flex";
    btnRetry.style.flex = "1";
    btnScan.innerHTML = "&#128247; Start Face Scan";
    btnScan.disabled = false;

    faceIndicator.textContent = "Access denied";
    faceIndicator.className = "face-indicator not-detected";
}


function hideResult() {
    recognitionResult.className = "recognition-result";
}


function setStatus(type, text) {
    statusBadge.className = `status-badge ${type}`;
    statusText.textContent = text;
}


// ─────────────────────────────────────────────────────────────────────────────
//  Reset & Navigation
// ─────────────────────────────────────────────────────────────────────────────

function resetScanner() {
    stopScanning();
    webcamContainer.className = "webcam-container";
    setStatus("idle", "Ready to Scan");
    hideResult();

    btnScan.style.display = "flex";
    btnScan.innerHTML = "&#128247; Start Face Scan";
    btnScan.disabled = false;
    btnAccess.style.display = "none";
    btnRetry.style.display = "none";

    faceIndicator.textContent = "Position your face in the frame";
    faceIndicator.className = "face-indicator";

    scanAttempts = 0;
}


function goToDashboard() {
    window.location.href = "/dashboard";
}
