import { sleep } from '/common/page.js';

const SIZE = { width: { ideal: 1280 }, height: { ideal: 720 } };
const BACK_LABEL = /back|rear|environment|rück/i;
const STORAGE_KEY = 'entify-photos-camera';
const IDLE_MS = 300;

function getVideo(constraints) {
  return navigator.mediaDevices.getUserMedia({ audio: false, video: { ...SIZE, ...constraints } });
}

async function videoInputs() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((device) => device.kind === 'videoinput');
}

function isBackCamera(device) {
  return BACK_LABEL.test(device.label) || (device.getCapabilities?.().facingMode ?? []).includes('environment');
}

export class Camera {
  constructor({ video, guide, select, onUnavailable, storageKey = STORAGE_KEY }) {
    Object.assign(this, { video, guide, select, storageKey, onUnavailable, stream: null, mask: { shape: 'none' } });
    select.addEventListener('change', () => {
      localStorage.setItem(storageKey, select.value);
      this.open(select.value);
    });
    video.addEventListener('loadedmetadata', () => this.placeGuide());
    new ResizeObserver(() => this.placeGuide()).observe(video);
  }

  get ready() {
    return Boolean(this.stream && this.video.videoWidth);
  }

  stop() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
  }

  async openStream(deviceId) {
    if (deviceId) {
      try {
        return await getVideo({ deviceId: { exact: deviceId } });
      } catch {
        localStorage.removeItem(this.storageKey);
      }
    }
    try {
      return await getVideo({ facingMode: { exact: 'environment' } });
    } catch {
      return getVideo({});
    }
  }

  async open(deviceId = localStorage.getItem(this.storageKey)) {
    if (!navigator.mediaDevices?.getUserMedia) {
      return this.onUnavailable(window.isSecureContext ? 'the browser has no camera access' : 'the page is not served over HTTPS');
    }
    this.stop();
    try {
      this.stream = await this.openStream(deviceId);
      const settings = this.stream.getVideoTracks()[0].getSettings();
      if (!deviceId && settings.facingMode !== 'environment') {
        const back = (await videoInputs()).find(isBackCamera);
        if (back && back.deviceId !== settings.deviceId) {
          this.stop();
          this.stream = await this.openStream(back.deviceId);
        }
      }
    } catch (error) {
      this.stop();
      return this.onUnavailable(`camera error: ${error.name}`);
    }
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
    await this.renderCameras();
  }

  async renderCameras() {
    const cameras = await videoInputs();
    const current = this.stream?.getVideoTracks()[0]?.getSettings().deviceId;
    this.select.replaceChildren(
      ...cameras.map((camera, index) =>
        Object.assign(document.createElement('option'), {
          value: camera.deviceId, textContent: camera.label || `Camera ${index + 1}`, selected: camera.deviceId === current,
        })),
    );
    this.select.hidden = cameras.length < 2;
  }

  // The mask's overlay (see entify/classify/mask.py): rect, rounded, ellipse or none.
  setMask(mask) {
    this.mask = mask;
    this.placeGuide();
  }

  placeGuide() {
    const { shape, aspect, fill, radius } = this.mask;
    this.guide.hidden = shape === 'none';
    if (shape === 'none' || !this.video.videoWidth) return;
    const width = this.video.clientWidth;
    const height = this.video.clientHeight;
    let h = height * fill;
    let w = h * aspect;
    if (w > width * fill) {
      w = width * fill;
      h = w / aspect;
    }
    const corners = { rect: '0', rounded: `${radius * 100}%`, ellipse: '50%' };
    Object.assign(this.guide.style, {
      left: `${(width - w) / 2}px`, top: `${(height - h) / 2}px`, width: `${w}px`, height: `${h}px`,
      borderRadius: corners[shape],
    });
  }

  capture(canvas, quality) {
    canvas.width = this.video.videoWidth;
    canvas.height = this.video.videoHeight;
    canvas.getContext('2d').drawImage(this.video, 0, 0);
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
  }

  // JPEG frames as long as active() holds, waiting while the camera is not ready or the page is hidden.
  async *frames(canvas, quality, active = () => true) {
    while (active()) {
      const blob = this.ready && !document.hidden ? await this.capture(canvas, quality) : null;
      if (blob) yield blob;
      else await sleep(IDLE_MS);
    }
  }
}
