// Clean Architecture: Separation of presentation logic and API service

// --- Service Layer ---
class TranscriptAPI {
    constructor(baseUrl = '/api/v1') {
        this.baseUrl = baseUrl;
    }

    async uploadAudio(file) {
        const formData = new FormData();
        formData.append('audio', file);

        try {
            const response = await fetch(`${this.baseUrl}/transcript`, {
                method: 'POST',
                body: formData,
                // Browser auto sets multipart/form-data content-type with boundary here
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.detail || `Server error: ${response.status}`);
            }

            return await response.json();
        } catch (error) {
            console.error('Transcription error:', error);
            throw error;
        }
    }
}

// --- Presentation / UI Layer ---
class UIManager {
    constructor() {
        this.api = new TranscriptAPI();
        
        // DOM Elements
        this.uploadSection = document.getElementById('upload-section');
        this.statusSection = document.getElementById('status-section');
        this.resultSection = document.getElementById('result-section');
        
        this.dropZone = document.getElementById('drop-zone');
        this.fileInput = document.getElementById('file-input');
        
        this.loadingState = document.getElementById('loading-state');
        this.errorState = document.getElementById('error-state');
        this.errorMessage = document.getElementById('error-message');
        
        this.btnRetry = document.getElementById('btn-retry');
        this.btnCopy = document.getElementById('btn-copy');
        this.btnNew = document.getElementById('btn-new');
        
        this.transcriptContent = document.getElementById('transcript-content');
        this.fileInfo = document.getElementById('file-info');

        this.initEventListeners();
    }

    initEventListeners() {
        // File selection via click
        this.dropZone.addEventListener('click', () => this.fileInput.click());
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e.target.files));

        // File selection via Drag & Drop
        const preventDefaults = (e) => {
            e.preventDefault();
            e.stopPropagation();
        };

        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            this.dropZone.addEventListener(eventName, preventDefaults, false);
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            this.dropZone.addEventListener(eventName, () => this.dropZone.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            this.dropZone.addEventListener(eventName, () => this.dropZone.classList.remove('dragover'), false);
        });

        this.dropZone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            this.handleFileSelect(files);
        });

        // Other buttons
        this.btnRetry.addEventListener('click', () => this.resetUI());
        this.btnNew.addEventListener('click', () => this.resetUI());
        
        // Copy functionality
        this.btnCopy.addEventListener('click', async () => {
            const text = this.transcriptContent.textContent;
            try {
                await navigator.clipboard.writeText(text);
                const originalTitle = this.btnCopy.getAttribute('title');
                this.btnCopy.setAttribute('title', 'Copied!');
                
                // Temporary visual feedback
                const svg = this.btnCopy.querySelector('svg');
                const origSvg = svg.innerHTML;
                svg.innerHTML = `<path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" />`;
                
                setTimeout(() => {
                    this.btnCopy.setAttribute('title', originalTitle);
                    svg.innerHTML = origSvg;
                }, 2000);
            } catch (err) {
                console.error('Failed to copy text: ', err);
            }
        });
    }

    handleFileSelect(files) {
        if (!files || files.length === 0) return;
        
        const file = files[0];
        
        // Validate file type
        if (!file.name.toLowerCase().endsWith('.mp3')) {
            this.showError('Invalid file type. Please upload a .mp3 file.');
            return;
        }

        this.processAudio(file);
    }

    async processAudio(file) {
        this.showLoading();
        
        try {
            const result = await this.api.uploadAudio(file);
            this.showResult(result.transcript, result.filename);
        } catch (error) {
            this.showError(error.message);
        }
    }

    // --- State Transitions ---

    resetUI() {
        this.fileInput.value = '';
        this.uploadSection.classList.remove('hidden');
        this.statusSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
    }

    showLoading() {
        this.uploadSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
        
        this.statusSection.classList.remove('hidden');
        this.loadingState.classList.remove('hidden');
        this.errorState.classList.add('hidden');
    }

    showError(message) {
        this.uploadSection.classList.add('hidden');
        this.resultSection.classList.add('hidden');
        
        this.statusSection.classList.remove('hidden');
        this.loadingState.classList.add('hidden');
        this.errorState.classList.remove('hidden');
        
        this.errorMessage.textContent = message;
    }

    showResult(transcript, filename) {
        this.uploadSection.classList.add('hidden');
        this.statusSection.classList.add('hidden');
        
        this.resultSection.classList.remove('hidden');
        
        this.fileInfo.textContent = filename || 'Uploaded Audio';
        this.transcriptContent.textContent = transcript || 'No transcript generated.';
    }
}

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    new UIManager();
});
