import {
    HandLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";

// --- Configuration & Constants ---
const COLORS = [
    { name: 'Cyan', value: '#00ffff' },
    { name: 'Magenta', value: '#ff00ff' },
    { name: 'Lime', value: '#00ff00' },
    { name: 'Indigo', value: '#6366f1' },
    { name: 'Rose', value: '#f43f5e' },
    { name: 'Amber', value: '#f59e0b' },
    { name: 'Purple', value: '#a855f7' },
    { name: 'White', value: '#ffffff' }
];

// --- State Management ---
let state = {
    color: COLORS[0].value,
    thickness: 6,
    glow: 0.6,
    isDrawing: false,
    isErasing: false,
    currentPath: [],
    paths: [], // Array of path objects: { color, thickness, glow, points }
    lastPoint: null,
    handLandmarker: null,
    webcamRunning: false,
    videoWidth: 640,
    videoHeight: 480
};

// --- DOM Elements ---
const video = document.getElementById("webcam");
const drawingCanvas = document.getElementById("drawing-canvas");
const drawingCtx = drawingCanvas.getContext("2d");
const landmarkCanvas = document.getElementById("landmark-canvas");
const landmarkCtx = landmarkCanvas.getContext("2d");
const colorGrid = document.getElementById("color-grid");
const thicknessSlider = document.getElementById("thickness-slider");
const thicknessVal = document.getElementById("thickness-val");
const glowSlider = document.getElementById("glow-slider");
const glowVal = document.getElementById("glow-val");
const statusPill = document.getElementById("status-pill");
const statusText = statusPill.querySelector(".status-text");
const statusIcon = statusPill.querySelector(".status-icon");

// --- Initialization ---
async function init() {
    setupUI();
    await setupWebcam();
    await setupHandTracking();
    resizeCanvases();
    window.addEventListener('resize', resizeCanvases);
    requestAnimationFrame(predictLoop);
}

function setupUI() {
    // Generate Color Swatches
    COLORS.forEach(c => {
        const swatch = document.createElement("div");
        swatch.className = "color-swatch";
        swatch.style.backgroundColor = c.value;
        swatch.style.setProperty('--current-color', c.value);
        if (c.value === state.color) swatch.classList.add("active");
        
        swatch.onclick = () => {
            document.querySelector(".color-swatch.active")?.classList.remove("active");
            swatch.classList.add("active");
            state.color = c.value;
        };
        colorGrid.appendChild(swatch);
    });

    // Sliders
    thicknessSlider.oninput = (e) => {
        state.thickness = parseInt(e.target.value);
        thicknessVal.textContent = `${state.thickness}px`;
    };

    glowSlider.oninput = (e) => {
        state.glow = parseInt(e.target.value) / 100;
        glowVal.textContent = `${Math.round(state.glow * 100)}%`;
    };

    // Actions
    document.getElementById("undo-btn").onclick = undo;
    document.getElementById("clear-btn").onclick = clearCanvas;
    document.getElementById("download-btn").onclick = downloadDrawing;
    document.getElementById("calibrate-btn").onclick = () => {
        // Calibration logic can be added here
        alert("Calibrating camera position...");
    };
}

async function setupWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Webcam not supported by your browser");
        return;
    }

    const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 }
    });
    video.srcObject = stream;
    
    return new Promise((resolve) => {
        video.onloadedmetadata = () => {
            state.videoWidth = video.videoWidth;
            state.videoHeight = video.videoHeight;
            video.play().catch(e => console.error("Video play failed:", e));
            console.log("Webcam ready:", state.videoWidth, "x", state.videoHeight);
            resolve();
        };
    });
}

async function setupHandTracking() {
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
    );
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 1
    });
    console.log("Hand Landmarker initialized");
}

function resizeCanvases() {
    const { innerWidth, innerHeight } = window;
    const videoRatio = state.videoWidth / state.videoHeight;
    const windowRatio = innerWidth / innerHeight;

    let width, height;
    if (windowRatio > videoRatio) {
        height = innerHeight;
        width = height * videoRatio;
    } else {
        width = innerWidth;
        height = width / videoRatio;
    }

    [drawingCanvas, landmarkCanvas].forEach(canvas => {
        canvas.width = width;
        canvas.height = height;
    });
}

// --- Tracking & Logic ---
let lastVideoTime = -1;
let smoothedPoint = null;
const SMOOTHING_FACTOR = 0.3; // Lower = smoother but more lag

async function predictLoop() {
    if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        if (state.handLandmarker) {
            const results = state.handLandmarker.detectForVideo(video, performance.now());
            processTrackingResults(results);
        }
    }
    renderDrawing();
    requestAnimationFrame(predictLoop);
}

function processTrackingResults(results) {
    landmarkCtx.clearRect(0, 0, landmarkCanvas.width, landmarkCanvas.height);
    
    if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];
        drawLandmarks(landmarks);
        
        // Gesture Detection
        const indexTip = landmarks[8];
        const middleTip = landmarks[12];
        const ringTip = landmarks[16];
        const pinkyTip = landmarks[20];

        // Coordinate Smoothing for Index Tip
        const rawX = indexTip.x * drawingCanvas.width;
        const rawY = indexTip.y * drawingCanvas.height;

        if (!smoothedPoint) {
            smoothedPoint = { x: rawX, y: rawY };
        } else {
            smoothedPoint.x = smoothedPoint.x + (rawX - smoothedPoint.x) * SMOOTHING_FACTOR;
            smoothedPoint.y = smoothedPoint.y + (rawY - smoothedPoint.y) * SMOOTHING_FACTOR;
        }

        const x = smoothedPoint.x;
        const y = smoothedPoint.y;

        // Robust Palm Open Detection (Distance-based)
        const wrist = landmarks[0];
        const fingerTips = [8, 12, 16, 20]; // Index, Middle, Ring, Pinky
        const fingerJoints = [6, 10, 14, 18]; // PIP joints
        
        let openFingers = 0;
        fingerTips.forEach((tipIdx, i) => {
            const tip = landmarks[tipIdx];
            const joint = landmarks[fingerJoints[i]];
            const tipDist = Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
            const jointDist = Math.hypot(joint.x - wrist.x, joint.y - wrist.y);
            if (tipDist > jointDist) openFingers++;
        });

        const palmOpen = openFingers >= 3;

        // Is Index Up Only? (Draw Mode)
        const indexOnly = indexTip.y < landmarks[6].y && 
                          middleTip.y > landmarks[10].y && 
                          ringTip.y > landmarks[14].y;

        updateStatus(palmOpen ? 'ERASING' : (indexOnly ? 'DRAWING' : 'IDLE'));

        if (indexOnly && !palmOpen) {
            if (!state.isDrawing) {
                state.isDrawing = true;
                state.currentPath = {
                    color: state.color,
                    thickness: state.thickness,
                    glow: state.glow,
                    points: [{ x, y }]
                };
            } else {
                state.currentPath.points.push({ x, y });
            }
        } else {
            if (state.isDrawing) {
                state.paths.push(state.currentPath);
                state.isDrawing = false;
                state.currentPath = null;
            }
        }

        if (palmOpen) {
            eraseAt(x, y);
        }
    } else {
        updateStatus('IDLE');
        smoothedPoint = null;
        if (state.isDrawing) {
            state.paths.push(state.currentPath);
            state.isDrawing = false;
            state.currentPath = null;
        }
    }
}

function updateStatus(mode) {
    if (mode === 'DRAWING') {
        statusText.textContent = 'DRAWING';
        statusIcon.textContent = '🤞';
        statusPill.style.borderColor = state.color;
    } else if (mode === 'ERASING') {
        statusText.textContent = 'ERASING';
        statusIcon.textContent = '✋';
        statusPill.style.borderColor = 'rgba(255,255,255,0.5)';
    } else {
        statusText.textContent = 'IDLE';
        statusIcon.textContent = '✨';
        statusPill.style.borderColor = 'rgba(255,255,255,0.1)';
    }
}

function eraseAt(x, y) {
    const eraseRadius = 80;
    state.paths = state.paths.map(path => ({
        ...path,
        points: path.points.filter(p => {
            const dist = Math.sqrt(Math.pow(p.x - x, 2) + Math.pow(p.y - y, 2));
            return dist > eraseRadius;
        })
    })).filter(path => path.points.length > 1);
}

// --- Rendering ---
function drawLandmarks(landmarks) {
    landmarkCtx.fillStyle = "rgba(255, 255, 255, 0.5)";
    landmarkCtx.strokeStyle = "rgba(255, 255, 255, 0.3)";
    landmarkCtx.lineWidth = 1;

    // Draw connecting lines
    const connections = [
        [0, 1, 2, 3, 4], // Thumb
        [0, 5, 6, 7, 8], // Index
        [0, 9, 10, 11, 12], // Middle
        [0, 13, 14, 15, 16], // Ring
        [0, 17, 18, 19, 20], // Pinky
        [5, 9, 13, 17] // Palm
    ];

    connections.forEach(chain => {
        landmarkCtx.beginPath();
        landmarkCtx.moveTo(landmarks[chain[0]].x * landmarkCanvas.width, landmarks[chain[0]].y * landmarkCanvas.height);
        for (let i = 1; i < chain.length; i++) {
            landmarkCtx.lineTo(landmarks[chain[i]].x * landmarkCanvas.width, landmarks[chain[i]].y * landmarkCanvas.height);
        }
        landmarkCtx.stroke();
    });

    // Draw dots
    landmarks.forEach(lm => {
        landmarkCtx.beginPath();
        landmarkCtx.arc(lm.x * landmarkCanvas.width, lm.y * landmarkCanvas.height, 2, 0, Math.PI * 2);
        landmarkCtx.fill();
    });
}

function renderDrawing() {
    drawingCtx.clearRect(0, 0, drawingCanvas.width, drawingCanvas.height);
    drawingCtx.lineCap = "round";
    drawingCtx.lineJoin = "round";

    const allPaths = [...state.paths];
    if (state.isDrawing && state.currentPath) allPaths.push(state.currentPath);

    allPaths.forEach(path => {
        if (path.points.length < 2) return;

        drawingCtx.strokeStyle = path.color;
        drawingCtx.lineWidth = path.thickness;
        
        // Glow effect
        if (path.glow > 0) {
            drawingCtx.shadowBlur = path.thickness * path.glow * 2;
            drawingCtx.shadowColor = path.color;
        } else {
            drawingCtx.shadowBlur = 0;
        }

        drawingCtx.beginPath();
        drawingCtx.moveTo(path.points[0].x, path.points[0].y);
        for (let i = 1; i < path.points.length; i++) {
            drawingCtx.lineTo(path.points[i].x, path.points[i].y);
        }
        drawingCtx.stroke();
    });
}

// --- Tool Functions ---
function undo() {
    if (state.paths.length > 0) {
        state.paths.pop();
    }
}

function clearCanvas() {
    state.paths = [];
}

function downloadDrawing() {
    const link = document.createElement('a');
    link.download = 'air-draw-masterpiece.png';
    link.href = drawingCanvas.toDataURL();
    link.click();
}

// Start
init();
