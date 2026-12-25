const connections = [
    [11, 12], [23, 24], [11, 23], [12, 24], [11, 13], [13, 15],
    [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28],
];
const analysisInterval = 83;
const maxPendingFrames = 2;

export default function ({ parentElement, data }) {
    const screen = parentElement.querySelector(".screen");
    const video = parentElement.querySelector("video");
    const overlay = parentElement.querySelector("canvas");
    const overlayCount = parentElement.querySelector(".overlay-count");
    const overlayCue = parentElement.querySelector(".overlay-cue");
    const camera = parentElement.querySelector(".camera");
    const voice = parentElement.querySelector(".voice");
    const lens = parentElement.querySelector("select");
    const status = parentElement.querySelector(".status");
    const micStatus = parentElement.querySelector(".mic-status");
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const canvas = document.createElement("canvas");
    const paint = canvas.getContext("2d", {alpha: false});
    const drawing = overlay.getContext("2d");
    let stream, socket, timer, recognition, restart, worker, workerTimeout;
    let micOn = false;
    let generation = 0;
    let pending = 0;
    let lastVideoTime = -1;
    let lastAnalysis;
    let mode;
    let tracking = false;
    let firstPose = false;
    let lastSentPose = -Infinity;

    function stopVoice(message = "") {
        micOn = false;
        clearTimeout(restart);
        const active = recognition;
        recognition = undefined;
        active?.abort();
        voice.textContent = "Enable voice commands";
        voice.setAttribute("aria-pressed", "false");
        voice.disabled = !stream || !SpeechRecognition;
        micStatus.textContent = message;
    }

    function clearOverlay() {
        drawing.clearRect(0, 0, overlay.width, overlay.height);
        overlayCount.hidden = overlayCue.hidden = true;
    }

    function stopCamera(message = "Camera off.") {
        generation += 1;
        clearTimeout(timer);
        clearTimeout(workerTimeout);
        worker?.terminate();
        worker = undefined;
        pending = 0;
        tracking = false;
        firstPose = false;
        lastVideoTime = -1;
        lastAnalysis = undefined;
        lastSentPose = -Infinity;
        mode = undefined;
        stopVoice();
        socket?.close();
        socket = undefined;
        stream?.getTracks().forEach(track => track.stop());
        stream = undefined;
        video.srcObject = null;
        clearOverlay();
        screen.hidden = true;
        camera.textContent = "Enable camera";
        camera.disabled = false;
        lens.disabled = false;
        voice.disabled = true;
        status.textContent = message;
    }

    function captureRemote(id) {
        if (id !== generation || socket?.readyState !== WebSocket.OPEN) return;
        timer = setTimeout(() => captureRemote(id), analysisInterval);
        if (lastAnalysis && performance.now() - lastAnalysis > 1200) {
            clearOverlay();
            status.textContent = "Camera live · Waiting for analysis…";
        }
        if (pending >= maxPendingFrames || socket.bufferedAmount > 120_000
            || video.readyState < 2 || !video.videoWidth || video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;
        const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
        const width = Math.round(video.videoWidth * scale);
        const height = Math.round(video.videoHeight * scale);
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        paint.drawImage(video, 0, 0, canvas.width, canvas.height);
        pending += 1;
        canvas.toBlob(blob => {
            if (id !== generation || socket?.readyState !== WebSocket.OPEN) return;
            if (blob) socket.send(blob);
            else pending -= 1;
        }, "image/jpeg", .60);
    }

    function showSkeleton(points, width, height) {
        if (overlay.width !== width || overlay.height !== height) {
            overlay.width = width;
            overlay.height = height;
        }
        drawing.clearRect(0, 0, width, height);
        drawing.strokeStyle = "#adea8e";
        drawing.lineWidth = 2;
        drawing.beginPath();
        for (const [from, to] of connections) {
            if (!points[from] || !points[to]) continue;
            drawing.moveTo(...points[from]);
            drawing.lineTo(...points[to]);
        }
        drawing.stroke();
        drawing.fillStyle = "#deffeb";
        for (const [x, y] of Object.values(points)) {
            drawing.beginPath();
            drawing.arc(x, y, 3, 0, Math.PI * 2);
            drawing.fill();
        }
    }

    function showFeedback({count, caption}) {
        overlayCount.textContent = count;
        overlayCount.hidden = false;
        overlayCue.textContent = caption;
        overlayCue.hidden = !caption;
    }

    function connect(id) {
        if (socket) return;
        const url = new URL(`/coach-camera/${data.key}`, window.location.href);
        url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        socket = new WebSocket(url);
        socket.onopen = () => {
            if (mode === "remote") captureRemote(id);
        };
        socket.onmessage = ({data: response}) => {
            if (id !== generation) return;
            pending = Math.max(0, pending - 1);
            const analysis = JSON.parse(response);
            if (analysis.type !== "analysis") return;
            lastAnalysis = performance.now();
            status.textContent = mode === "local" ? "On-device tracking · Analysis ready." : "Server tracking · Analysis ready.";
            if (mode === "remote" && analysis.points) {
                showSkeleton(analysis.points, analysis.width, analysis.height);
            }
            showFeedback(analysis);
        };
        socket.onclose = () => {
            if (id !== generation) return;
            if (mode === "local") {
                overlayCount.hidden = overlayCue.hidden = true;
                status.textContent = "Pose tracking is live · Re-enable the camera to reconnect the counter.";
            } else {
                stopCamera("Camera disconnected. Enable it to reconnect.");
            }
        };
    }

    function fallback(id) {
        if (id !== generation || mode === "remote") return;
        clearTimeout(workerTimeout);
        clearTimeout(timer);
        worker?.terminate();
        worker = undefined;
        mode = "remote";
        lastVideoTime = -1;
        clearOverlay();
        status.textContent = "On-device tracking unavailable · Connecting server tracking…";
        if (socket?.readyState === WebSocket.OPEN) captureRemote(id);
        else connect(id);
    }

    async function captureLocal(id) {
        if (id !== generation || mode !== "local") return;
        timer = setTimeout(() => captureLocal(id), 32);
        if (tracking || video.readyState < 2 || !video.videoWidth || video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;
        tracking = true;
        workerTimeout = setTimeout(() => fallback(id), firstPose ? 4500 : 15_000);
        const timestamp = performance.now();
        const ratio = Math.min(1, 480 / Math.max(video.videoWidth, video.videoHeight));
        try {
            const bitmap = await createImageBitmap(video, {
                resizeWidth: Math.round(video.videoWidth * ratio), resizeHeight: Math.round(video.videoHeight * ratio),
            });
            if (id !== generation || mode !== "local") {
                bitmap.close();
                return;
            }
            worker.postMessage({bitmap, timestamp}, [bitmap]);
        } catch {
            fallback(id);
        }
    }

    function loadPoseTracker(id) {
        status.textContent = "Camera live · Loading on-device tracking…";
        try {
            worker = new Worker("/coach-pose/worker.js");
        } catch {
            fallback(id);
            return;
        }
        worker.onerror = () => fallback(id);
        worker.onmessage = ({data: result}) => {
            if (id !== generation || mode === "remote") return;
            if (result.type === "ready") {
                clearTimeout(workerTimeout);
                mode = "local";
                status.textContent = "Camera live · Starting pose model…";
                captureLocal(id);
                return;
            }
            if (result.type === "unavailable") {
                fallback(id);
                return;
            }
            clearTimeout(workerTimeout);
            tracking = false;
            if (!firstPose) {
                firstPose = true;
                status.textContent = "On-device tracking · Connecting counter…";
                connect(id);
            }
            const {width, height, points} = result;
            const visible = Object.fromEntries(points
                .filter(([, x, y, visibility]) => visibility >= .5 && x >= 0 && y >= 0 && x < 1 && y < 1)
                .map(([index, x, y]) => [index, [x * width, y * height]]));
            showSkeleton(visible, width, height);
            const now = performance.now();
            if (lastAnalysis && now - lastAnalysis > 1200) {
                overlayCue.hidden = true;
                if (socket?.readyState === WebSocket.OPEN) status.textContent = "On-device tracking · Waiting for counter…";
            }
            if (socket?.readyState === WebSocket.OPEN && socket.bufferedAmount < 4096
                && now - lastSentPose >= 65) {
                socket.send(JSON.stringify({width, height, points}));
                lastSentPose = now;
            }
        };
        workerTimeout = setTimeout(() => fallback(id), 30_000);
        worker.postMessage({type: "init"});
    }

    camera.onclick = async () => {
        if (stream) {
            stopCamera();
            return;
        }
        const id = ++generation;
        camera.disabled = lens.disabled = true;
        status.textContent = "Waiting for camera permission…";
        try {
            if (!navigator.mediaDevices?.getUserMedia) {
                stopCamera("Open this page over HTTPS to use the camera.");
                return;
            }
            const acquired = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {facingMode: {ideal: lens.value}, width: {ideal: 640},
                        height: {ideal: 480}, frameRate: {ideal: 30, max: 30}},
            });
            if (id !== generation) {
                acquired.getTracks().forEach(track => track.stop());
                return;
            }
            stream = acquired;
            stream.getVideoTracks()[0].onended = () => stopCamera("Camera was turned off.");
            video.srcObject = stream;
            screen.hidden = false;
            await video.play();
            if (id !== generation) return;
            screen.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
            camera.disabled = false;
            camera.textContent = "Turn off camera";
            voice.disabled = !SpeechRecognition;
            if (!SpeechRecognition) micStatus.textContent = "Voice recognition unavailable. Try Chrome or use the set buttons.";
            loadPoseTracker(id);
        } catch (error) {
            if (id !== generation) return;
            stopCamera(error.name === "NotAllowedError"
                ? "Camera permission denied. Allow access in your browser and retry."
                : "Could not open the camera. Check that it is available and retry.");
        }
    };

    voice.onclick = async () => {
        if (micOn) {
            stopVoice();
            return;
        }
        if (!stream || !SpeechRecognition) return;
        const id = generation;
        voice.disabled = true;
        micStatus.textContent = "Waiting for microphone permission…";
        try {
            const access = await navigator.mediaDevices.getUserMedia({audio: true, video: false});

            access.getTracks().forEach(track => track.stop());
        } catch (error) {
            if (id !== generation) return;
            stopVoice(error.name === "NotAllowedError"
                ? "Microphone blocked. In your browser's site settings, allow Microphone and tap again."
                : "Could not open the microphone. Check that it is available and tap again.");
            return;
        }
        if (id !== generation) return;
        const active = new SpeechRecognition();
        recognition = active;
        active.lang = "en-US";
        active.continuous = true;
        active.interimResults = false;
        active.onresult = event => {
            if (!micOn || socket?.readyState !== WebSocket.OPEN) return;
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const result = event.results[i];
                if (!result.isFinal) continue;
                const words = result[0].transcript.toLowerCase().trim().replace(/[.!?]+$/, "");
                if (!/^(start|stop)( (set|workout))?$/.test(words)) continue;
                const action = words.split(" ")[0];
                if (action === "start" && (!lastAnalysis || performance.now() - lastAnalysis > 2500)) {
                    micStatus.textContent = "Wait for camera analysis, then say Start again.";
                    continue;
                }
                socket.send(action);
            }
        };
        active.onstart = () => {
            if (micOn) micStatus.textContent = 'Listening. Say "Start" or "Stop".';
        };
        active.onerror = event => {
            if (active !== recognition || event.error === "no-speech") return;
            stopVoice(event.error === "not-allowed" || event.error === "service-not-allowed"
                ? "Speech recognition was blocked. Try Chrome or use the set buttons."
                : "Voice recognition unavailable. Use the set buttons or try again.");
        };
        active.onend = () => {
            if (!micOn || active !== recognition) return;
            restart = setTimeout(() => {
                if (!micOn) return;
                try { active.start(); }
                catch { stopVoice("Voice commands paused. Tap to enable again."); }
            }, 350);
        };
        try {
            micOn = true;
            micStatus.textContent = "Starting speech recognition…";
            active.start();
            voice.textContent = "Disable voice commands";
            voice.setAttribute("aria-pressed", "true");
            voice.disabled = false;
        } catch {
            stopVoice("Could not start voice recognition.");
        }
    };
    const close = () => stopCamera();
    window.addEventListener("pagehide", close);
    return () => {
        window.removeEventListener("pagehide", close);
        close();
    };
}
