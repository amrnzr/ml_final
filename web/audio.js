const tracks = ["click", "lower", "hips_up", "hips_down", "straight"];
let context;
let decoded;
let enabled = false;
let previous;

function play(name, delay = 0) {
    const buffer = decoded?.[name];
    if (!enabled || !buffer || context.state !== "running") return;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.start(context.currentTime + delay);
}

export default function ({ parentElement, data }) {
    const button = parentElement.querySelector("button");
    button.textContent = enabled ? "Sound on" : "Enable sound";
    button.setAttribute("aria-pressed", String(enabled));
    button.onclick = async () => {
        if (enabled) {
            enabled = false;
        } else {
            button.disabled = true;
            try {
                const Audio = window.AudioContext || window.webkitAudioContext;
                context ??= new Audio();
                await context.resume();
                if (!decoded) {
                    const entries = await Promise.all(tracks.map(async (name) => {
                        const bytes = Uint8Array.from(atob(recordedClips[name]), char => char.charCodeAt(0));
                        return [name, await context.decodeAudioData(bytes.buffer)];
                    }));
                    decoded = Object.fromEntries(entries);
                }
                enabled = true;
                play("click");
            } catch {
                button.textContent = "Sound unavailable";
                return;
            } finally {
                button.disabled = false;
            }
        }
        button.textContent = enabled ? "Sound on" : "Enable sound";
        button.setAttribute("aria-pressed", String(enabled));
    };

    if (previous && (data.running || (previous.running && previous.token === data.token))) {
        const same = previous.token === data.token;
        const newReps = Math.max(0, data.count - (same ? previous.count : 0));
        for (let i = 0; i < newReps; i++) play("click", i * .19);
        if (data.cue && (!same || previous.serial !== data.serial)) {
            if (data.cue === "chest_high" && enabled && "speechSynthesis" in window) {
                const hint = new SpeechSynthesisUtterance("Lower your chest");
                hint.lang = "en-US";
                speechSynthesis.speak(hint);
            } else {
                play(data.cue, newReps * .19);
            }
        }
    }
    previous = data;
}
