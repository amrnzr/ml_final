const points = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
let detector;
let load;
let delegate = "GPU";

async function createDetector() {
    const {FilesetResolver, PoseLandmarker} = await import("./vision_bundle.mjs");
    const files = await FilesetResolver.forVisionTasks(new URL("./wasm", self.location).href);
    const options = {
        baseOptions: {modelAssetPath: new URL("./pose_landmarker_lite.task", self.location).href},
        runningMode: "VIDEO",
        numPoses: 1,
    };
    try {
        detector = await PoseLandmarker.createFromOptions(files, {
            ...options, baseOptions: {...options.baseOptions, delegate},
        });
    } catch (error) {
        if (delegate !== "GPU") throw error;
        delegate = "CPU";
        detector = await PoseLandmarker.createFromOptions(files, {
            ...options, baseOptions: {...options.baseOptions, delegate},
        });
    }
}

self.onmessage = async ({data}) => {
    if (data.type === "init") {
        try {
            load ??= createDetector();
            await load;
            self.postMessage({type: "ready"});
        } catch {
            self.postMessage({type: "unavailable"});
        }
        return;
    }
    const {bitmap, timestamp} = data;
    try {
        let result;
        try {
            result = detector.detectForVideo(bitmap, timestamp);
        } catch (error) {
            if (delegate !== "GPU") throw error;
            detector.close();
            delegate = "CPU";
            await createDetector();
            result = detector.detectForVideo(bitmap, timestamp);
        }
        const landmarks = result.landmarks[0] ?? [];
        const coordinates = points.flatMap(index => {
            const landmark = landmarks[index];
            if (!landmark) return [];
            const {x, y, visibility} = landmark;
            if (![x, y, visibility].every(value => Number.isFinite(value) && value >= -4 && value <= 5)) return [];
            return [[index, x, y, Math.min(1, Math.max(0, visibility))]];
        });
        self.postMessage({type: "pose", width: bitmap.width, height: bitmap.height, points: coordinates});
    } catch {
        self.postMessage({type: "unavailable"});
    } finally {
        bitmap.close();
    }
};
