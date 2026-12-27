// ============================================================
//  ALL-IN-AI PROVIDER — Dashboard Edition
//  Services: Audio Transcription + Bill Recognition + Surface Defect Detection
// ============================================================

// ─── Sidebar Router ──────────────────────────────────────────
class SidebarRouter {
    constructor() {
        this._navItems = document.querySelectorAll('.nav-item');
        this._panels = document.querySelectorAll('.service-panel');
        this._initEvents();
    }

    _initEvents() {
        this._navItems.forEach(btn => {
            btn.addEventListener('click', () => {
                const targetId = btn.dataset.panel;
                this._activate(targetId, btn);
            });
        });
    }

    _activate(panelId, activeBtn) {
        // Update nav buttons
        this._navItems.forEach(b => {
            b.classList.toggle('active', b === activeBtn);
            b.setAttribute('aria-pressed', b === activeBtn ? 'true' : 'false');
        });

        // Show/hide panels
        this._panels.forEach(panel => {
            panel.classList.toggle('hidden', panel.id !== panelId);
        });
    }
}

// ─── Transcript API ───────────────────────────────────────────
class TranscriptAPI {
    constructor(baseUrl = '/api/v1') { this.baseUrl = baseUrl; }

    async uploadAudio(file) {
        const fd = new FormData();
        fd.append('audio', file);
        const res = await fetch(`${this.baseUrl}/transcript`, { method: 'POST', body: fd });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `server returned ${res.status}`);
        }
        return res.json();
    }
}

// ─── Bill API ────────────────────────────────────────────────
class BillAPI {
    constructor(baseUrl = '/api/v1') { this.baseUrl = baseUrl; }

    async uploadImage(file) {
        const fd = new FormData();
        fd.append('image', file);
        const res = await fetch(`${this.baseUrl}/bill`, { method: 'POST', body: fd });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `server returned ${res.status}`);
        }
        return res.json();
    }
}

// ─── Defect Detection API ────────────────────────────────────
class DefectAPI {
    constructor(baseUrl = '/api/v1') { this.baseUrl = baseUrl; }

    async uploadImage(file) {
        const fd = new FormData();
        fd.append('image', file);
        const res = await fetch(`${this.baseUrl}/defect-detection`, { method: 'POST', body: fd });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            const detail = err.detail;
            const message = typeof detail === 'string'
                ? detail
                : (detail != null ? JSON.stringify(detail) : `server returned ${res.status}`);
            throw new Error(message);
        }
        return res.json();
    }
}

// ─── Wav Recorder ───────────────────────────────────────────
class WavRecorder {
    constructor() {
        this.audioContext = null;
        this.processor = null;
        this.input = null;
        this.stream = null;
        this.leftChannel = [];
        this.recording = false;
        this.recordingLength = 0;
        this.sampleRate = 0;
    }

    async start() {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
        this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
        this.sampleRate = this.audioContext.sampleRate;
        this.input = this.audioContext.createMediaStreamSource(this.stream);
        // Using ScriptProcessor for simple PCM collection
        this.processor = this.audioContext.createScriptProcessor(4096, 1, 1);

        this.leftChannel = [];
        this.recordingLength = 0;

        this.processor.onaudioprocess = (e) => {
            if (!this.recording) return;
            const left = e.inputBuffer.getChannelData(0);
            this.leftChannel.push(new Float32Array(left));
            this.recordingLength += 4096;
        };

        this.input.connect(this.processor);
        this.processor.connect(this.audioContext.destination);
        this.recording = true;
    }

    async stop() {
        this.recording = false;
        
        // Stop all tracks in the stream
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }

        if (this.processor) {
            this.processor.disconnect();
            this.input.disconnect();
        }
        
        if (this.audioContext) {
            await this.audioContext.close();
        }

        // Flatten data
        const samples = new Float32Array(this.recordingLength);
        let offset = 0;
        for (let i = 0; i < this.leftChannel.length; i++) {
            samples.set(this.leftChannel[i], offset);
            offset += this.leftChannel[i].length;
        }

        // Encode to WAV
        const buffer = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buffer);

        const writeString = (view, offset, string) => {
            for (let i = 0; i < string.length; i++) {
                view.setUint8(offset + i, string.charCodeAt(i));
            }
        };

        /* RIFF identifier */
        writeString(view, 0, 'RIFF');
        /* RIFF chunk length */
        view.setUint32(4, 36 + samples.length * 2, true);
        /* RIFF type */
        writeString(view, 8, 'WAVE');
        /* format chunk identifier */
        writeString(view, 12, 'fmt ');
        /* format chunk length */
        view.setUint32(16, 16, true);
        /* sample format (raw) */
        view.setUint16(20, 1, true);
        /* channel count */
        view.setUint16(22, 1, true);
        /* sample rate */
        view.setUint32(24, this.sampleRate, true);
        /* byte rate (sample rate * block align) */
        view.setUint32(28, this.sampleRate * 2, true);
        /* block align (channel count * bytes per sample) */
        view.setUint16(32, 2, true);
        /* bits per sample */
        view.setUint16(34, 16, true);
        /* data chunk identifier */
        writeString(view, 36, 'data');
        /* data chunk length */
        view.setUint32(40, samples.length * 2, true);

        // Write PCM samples
        let index = 44;
        for (let i = 0; i < samples.length; i++) {
            let s = Math.max(-1, Math.min(1, samples[i]));
            view.setInt16(index, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
            index += 2;
        }

        return new Blob([view], { type: 'audio/wav' });
    }
}

// ─── Base Panel Manager ──────────────────────────────────────
class BasePanelManager {
    constructor(prefix) {
        this._p = prefix;
        this.uploadSection = this._el('upload-section');
        this.statusSection = this._el('status-section');
        this.resultSection = this._el('result-section');
        this.dropZone = this._el('drop-zone');
        this.fileInput = this._el('file-input');
        this.browseLink = this._el('browse-link');
        this.loadingState = this._el('loading-state');
        this.errorState = this._el('error-state');
        this.errorMessage = this._el('error-message');
        this.btnRetry = this._el('btn-retry');
        this.btnNew = this._el('btn-new');
        this.progressFill = this._el('progress-fill');
        this._progressTimer = null;
        this._progressChars = ['░', '▒', '▓', '█'];
        this._progressLen = 16;
    }

    _el(id) { return document.getElementById(`${this._p}-${id}`); }

    _bindBase() {
        // Drop zone click
        this.dropZone.addEventListener('click', () => this.fileInput.click());
        this.browseLink.addEventListener('click', e => { e.stopPropagation(); this.fileInput.click(); });
        this.fileInput.addEventListener('change', e => this._onFileSelect(e.target.files));

        // Drag & drop
        const prevent = e => { e.preventDefault(); e.stopPropagation(); };
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(ev =>
            this.dropZone.addEventListener(ev, prevent, false));
        ['dragenter', 'dragover'].forEach(ev =>
            this.dropZone.addEventListener(ev, () => this.dropZone.classList.add('dragover')));
        ['dragleave', 'drop'].forEach(ev =>
            this.dropZone.addEventListener(ev, () => this.dropZone.classList.remove('dragover')));
        this.dropZone.addEventListener('drop', e => this._onFileSelect(e.dataTransfer.files));

        // Buttons
        this.btnRetry.addEventListener('click', () => this._reset());
        this.btnNew.addEventListener('click', () => this._reset());
    }

    _reset() {
        this.fileInput.value = '';
        this._stopProgress();
        this.uploadSection.classList.remove('hidden');
        if (this.recordingState) this.recordingState.classList.add('hidden');
        this.statusSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
    }

    _showLoading() {
        this.uploadSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
        this.statusSection.classList.remove('hidden');
        this.loadingState.classList.remove('hidden');
        this.errorState.classList.add('hidden');
        this._startProgress();
    }

    _showError(message) {
        this._stopProgress();
        this.uploadSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
        this.statusSection.classList.remove('hidden');
        this.loadingState.classList.add('hidden');
        this.errorState.classList.remove('hidden');
        this.errorMessage.textContent = message;
    }

    _startProgress() {
        let frame = 0;
        const chars = this._progressChars;
        const len = this._progressLen;
        const tick = () => {
            let bar = '';
            for (let i = 0; i < len; i++) bar += chars[(i + frame) % chars.length];
            if (this.progressFill) this.progressFill.textContent = bar;
            frame = (frame + 1) % (chars.length * 4);
        };
        tick();
        this._progressTimer = setInterval(tick, 120);
    }

    _stopProgress() {
        clearInterval(this._progressTimer);
        this._progressTimer = null;
    }
}

// ─── Transcript Panel Manager ────────────────────────────────
class TranscriptPanelManager extends BasePanelManager {
    constructor() {
        super('t');
        this.api = new TranscriptAPI();
        this.btnCopy = this._el('btn-copy');
        this.transcriptContent = this._el('transcript-content');
        this.fileInfo = this._el('file-info');
        
        // Recording elements
        this.btnRecord = this._el('record-btn');
        this.btnStop = this._el('btn-stop');
        this.recordingState = this._el('recording-state');
        this.recordTimer = this._el('record-timer');
        
        this.recorder = new WavRecorder();
        this._timerInterval = null;
        this._startTime = 0;

        this._bindBase();
        this.btnCopy.addEventListener('click', () => this._copy());
        this.btnRecord.addEventListener('click', e => { e.stopPropagation(); this._startRecording(); });
        this.btnStop.addEventListener('click', () => this._stopRecording());
    }

    async _startRecording() {
        try {
            await this.recorder.start();
            this.uploadSection.classList.add('hidden');
            this.recordingState.classList.remove('hidden');
            
            this._startTime = Date.now();
            this._timerInterval = setInterval(() => {
                const elapsed = Math.floor((Date.now() - this._startTime) / 1000);
                const m = String(Math.floor(elapsed / 60)).padStart(2, '0');
                const s = String(elapsed % 60).padStart(2, '0');
                this.recordTimer.textContent = `${m}:${s}`;
            }, 1000);
        } catch (err) {
            console.error('[recorder]', err);
            this._showError('Microphone access denied or error occurred.');
        }
    }

    async _stopRecording() {
        clearInterval(this._timerInterval);
        this.recordingState.classList.add('hidden');
        this._showLoading();
        
        try {
            const blob = await this.recorder.stop();
            const file = new File([blob], `recorded_audio_${Date.now()}.wav`, { type: 'audio/wav' });
            this._process(file);
        } catch (err) {
            console.error('[recorder stop]', err);
            this._showError('Failed to encode audio.');
        }
    }

    _onFileSelect(files) {
        if (!files || !files.length) return;
        const file = files[0];
        if (!file.name.toLowerCase().endsWith('.wav')) {
            this._showError(`invalid file type: "${file.name}"\nexpected: .wav`);
            return;
        }
        this._process(file);
    }

    async _process(file) {
        this._showLoading();
        try {
            const result = await this.api.uploadAudio(file);
            this._showResult(result.transcript, result.filename || file.name);
        } catch (err) {
            console.error('[transcript]', err);
            this._showError(err.message);
        }
    }

    _showResult(transcript, filename) {
        this._stopProgress();
        this.uploadSection.classList.add('hidden');
        this.statusSection.classList.add('hidden');
        this.resultSection.classList.remove('hidden');
        this.fileInfo.textContent = filename || 'output.txt';
        this.transcriptContent.textContent = transcript || '// (empty transcript)';
    }

    async _copy() {
        const text = this.transcriptContent.textContent;
        try {
            await navigator.clipboard.writeText(text);
            this.btnCopy.textContent = 'copied!';
            setTimeout(() => { this.btnCopy.textContent = 'copy'; }, 2000);
        } catch {
            this.btnCopy.textContent = 'failed';
            setTimeout(() => { this.btnCopy.textContent = 'copy'; }, 2000);
        }
    }
}

// ─── Bill Panel Manager ──────────────────────────────────────
const BILL_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.tiff', '.tif'];

class BillPanelManager extends BasePanelManager {
    constructor() {
        super('b');
        this.api = new BillAPI();
        this.btnCopy = this._el('btn-copy');
        this.billContent = this._el('bill-content');
        this.fileInfo = this._el('file-info');
        this._billData = null;
        this._bindBase();
        this.btnCopy.addEventListener('click', () => this._copy());
    }

    _onFileSelect(files) {
        if (!files || !files.length) return;
        const file = files[0];
        const lower = file.name.toLowerCase();
        if (!BILL_EXTENSIONS.some(ext => lower.endsWith(ext))) {
            this._showError(`invalid file type: "${file.name}"\nexpected: .jpg .png .webp .tiff`);
            return;
        }
        this._process(file);
    }

    async _process(file) {
        this._showLoading();
        try {
            const result = await this.api.uploadImage(file);
            this._billData = result.bill_information;
            this._showResult(result.bill_information, result.filename || file.name);
        } catch (err) {
            console.error('[bill]', err);
            this._showError(err.message);
        }
    }

    _showResult(billInfo, filename) {
        this._stopProgress();
        this.uploadSection.classList.add('hidden');
        this.statusSection.classList.add('hidden');
        this.resultSection.classList.remove('hidden');
        this.fileInfo.textContent = filename || 'output';
        this.billContent.innerHTML = this._renderBillInfo(billInfo);
    }

    _renderBillInfo(info) {
        if (!info || typeof info !== 'object') {
            return `<pre class="bill-raw">${JSON.stringify(info, null, 2)}</pre>`;
        }

        const rows = Object.entries(info).map(([k, v]) => {
            const val = typeof v === 'object' ? JSON.stringify(v, null, 2) : String(v ?? '—');
            return `<tr>
                <td class="kv-key">${k.replace(/_/g, ' ')}</td>
                <td class="kv-val">${this._escHtml(val)}</td>
            </tr>`;
        }).join('');

        return `<table class="bill-kv-table"><tbody>${rows}</tbody></table>`;
    }

    _escHtml(str) {
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    async _copy() {
        const text = JSON.stringify(this._billData, null, 2) || this.billContent.textContent;
        try {
            await navigator.clipboard.writeText(text);
            this.btnCopy.textContent = 'copied!';
            setTimeout(() => { this.btnCopy.textContent = 'copy_json'; }, 2000);
        } catch {
            this.btnCopy.textContent = 'failed';
            setTimeout(() => { this.btnCopy.textContent = 'copy_json'; }, 2000);
        }
    }
}

// ─── Defect Panel Manager ────────────────────────────────────
const DEFECT_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'];

class DefectPanelManager extends BasePanelManager {
    constructor() {
        super('d');
        this.api = new DefectAPI();
        this.btnCopy = this._el('btn-copy');
        this.defectContent = this._el('defect-content');
        this.fileInfo = this._el('file-info');
        this.thresholdMeta = this._el('threshold-meta');
        this.thresholdInfo = this._el('threshold-info');
        this._defectData = null;
        this._bindBase();
        this.btnCopy.addEventListener('click', () => this._copy());
    }

    _onFileSelect(files) {
        if (!files || !files.length) return;
        const file = files[0];
        const lower = file.name.toLowerCase();
        if (!DEFECT_EXTENSIONS.some(ext => lower.endsWith(ext))) {
            this._showError(`invalid file type: "${file.name}"\nexpected: .jpg .png .webp .bmp .tiff`);
            return;
        }
        this._process(file);
    }

    async _process(file) {
        this._showLoading();
        try {
            const result = await this.api.uploadImage(file);
            this._defectData = result.defect_detection;
            this._showResult(result.defect_detection, result.filename || file.name);
        } catch (err) {
            console.error('[defect]', err);
            this._showError(err.message);
        }
    }

    _showResult(detection, filename) {
        this._stopProgress();
        this.uploadSection.classList.add('hidden');
        this.statusSection.classList.add('hidden');
        this.resultSection.classList.remove('hidden');
        this.fileInfo.textContent = filename || 'output';

        const threshold = detection && detection.detection_threshold;
        const hasThreshold = typeof threshold === 'number';
        if (this.thresholdMeta) this.thresholdMeta.classList.toggle('hidden', !hasThreshold);
        if (this.thresholdInfo && hasThreshold) this.thresholdInfo.textContent = threshold.toFixed(2);

        this.defectContent.innerHTML = this._renderDetection(detection || {});
    }

    _renderDetection(detection) {
        const defectType = detection.defect_type || 'unknown';
        const confidence = typeof detection.confidence === 'number' ? detection.confidence : 0;
        const detections = Array.isArray(detection.detections) ? detection.detections : [];

        // Best confidence per distinct class, so a near-tie is not presented as certainty.
        const byClass = new Map();
        for (const d of detections) {
            const prev = byClass.get(d.defect_type);
            if (prev === undefined || d.confidence > prev) byClass.set(d.defect_type, d.confidence);
        }
        const ranked = [...byClass.entries()].sort((a, b) => b[1] - a[1]);

        if (defectType === 'no_defect') {
            return `<div class="defect-headline defect-none">no_defect</div>
                <p class="defect-sub">no region scored above the detection threshold</p>
                <p class="defect-caveat">// not a clean-surface verdict — this detector has not been calibrated on
defect-free surfaces. treat this as "nothing detected above threshold", not "surface is clean".</p>`;
        }

        const also = ranked
            .filter(([cls]) => cls !== defectType)
            .map(([cls, score]) => `${this._escHtml(cls)} ${score.toFixed(2)}`);
        const alsoLine = also.length
            ? `<p class="defect-also">also detected: ${also.join(' · ')}</p>`
            : '';

        const rows = detections.map(d => `<tr>
                <td class="defect-cls">${this._escHtml(d.defect_type ?? '—')}</td>
                <td class="defect-conf">${typeof d.confidence === 'number' ? d.confidence.toFixed(4) : '—'}</td>
                <td class="defect-box">${this._formatBox(d.box)}</td>
            </tr>`).join('');

        const table = detections.length
            ? `<table class="defect-table">
                    <thead><tr><th>class</th><th>confidence</th><th>box [x1, y1, x2, y2]</th></tr></thead>
                    <tbody>${rows}</tbody>
                </table>`
            : `<p class="defect-caveat">// no boxes returned above threshold</p>`;

        return `<div class="defect-headline">${this._escHtml(defectType)}</div>
            <p class="defect-confidence">confidence: ${confidence.toFixed(2)}</p>
            ${alsoLine}
            <p class="defect-caveat">// headline is the top-scoring box; a near-tie is possible. boxes below are in image pixels.</p>
            ${table}`;
    }

    _formatBox(box) {
        if (!Array.isArray(box)) return '—';
        return box.map(v => (typeof v === 'number' ? Math.round(v) : v)).join(', ');
    }

    _escHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    }

    async _copy() {
        const text = JSON.stringify(this._defectData, null, 2);
        try {
            await navigator.clipboard.writeText(text);
            this.btnCopy.textContent = 'copied!';
            setTimeout(() => { this.btnCopy.textContent = 'copy_json'; }, 2000);
        } catch {
            this.btnCopy.textContent = 'failed';
            setTimeout(() => { this.btnCopy.textContent = 'copy_json'; }, 2000);
        }
    }
}

// ─── API Health Check ────────────────────────────────────────
async function checkHealth() {
    const statusText = document.querySelector('.status-text');
    if (!statusText) return;
    try {
        const res = await fetch('/api/v1/health');
        if (res.ok) {
            statusText.textContent = 'connected';
            statusText.style.color = 'var(--green)';
        } else {
            statusText.textContent = 'degraded';
            statusText.style.color = 'var(--orange)';
        }
    } catch {
        statusText.textContent = 'offline';
        statusText.style.color = 'var(--error-col)';
    }
}

// ─── Bootstrap ───────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    new SidebarRouter();
    new TranscriptPanelManager();
    new BillPanelManager();
    new DefectPanelManager();
    checkHealth();
});
