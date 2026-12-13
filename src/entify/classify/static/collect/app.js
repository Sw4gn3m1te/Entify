import { Camera } from '/common/camera.js';
import { Suggestions, folderName } from '/common/suggest.js';

const JPEG_QUALITY = 0.92;
const DETECT_QUALITY = 0.85;
const IDLE_MS = 300;
const RETRY_MS = 1000;
const STORE_KEY = 'entify-photos';
const CAMERA_KEY = 'entify-photos-camera';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const state = {
  labels: [], counts: {}, samples: 5, nothing: '_none', split: '', tags: {}, chosen: {}, saved: [], busy: false,
  detecting: false, detectRun: 0, detectFrames: 3,
};
const detectCanvas = document.createElement('canvas');

function countText(label) {
  return `${state.counts[folderName(label, state.split)] ?? 0}/${state.samples}`;
}

const suggestions = new Suggestions({ input: $('label'), list: $('suggestions'), detail: countText, onSelect: selectLabel });
const camera = new Camera({
  video: $('video'), guide: $('guide'), select: $('camera-select'), storageKey: CAMERA_KEY, onUnavailable: useFallback,
});

function remember() {
  localStorage.setItem(STORE_KEY, JSON.stringify({ label: $('label').value, chosen: state.chosen }));
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) ?? '{}');
    if (typeof saved.label === 'string') $('label').value = saved.label;
    if (saved.chosen && typeof saved.chosen === 'object') state.chosen = saved.chosen;
  } catch {
    localStorage.removeItem(STORE_KEY);
  }
}

function status(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

function renderLabel() {
  const label = $('label').value.trim();
  const folder = label ? folderName(label, state.split) : '';
  const known = state.labels.some((name) => name.toLowerCase() === label.toLowerCase());
  let info = '';
  if (folder) {
    const count = state.counts[folder] ?? 0;
    info = `${count} photo${count === 1 ? '' : 's'} of ${folder}`;
    if (!known && label !== state.nothing) info += ' (not in the labels list, saved under this name anyway)';
  }
  $('label-info').textContent = info;
  $('snap').disabled = !folder || state.busy;
}

function renderProgress() {
  const missing = state.labels
    .map((name) => ({ name, count: state.counts[folderName(name, state.split)] ?? 0 }))
    .filter((entry) => entry.count < state.samples);
  const done = state.labels.length - missing.length;
  const photos = Object.values(state.counts).reduce((sum, count) => sum + count, 0);
  $('progress-summary').textContent =
    `${done} of ${state.labels.length} labels have ${state.samples}+ photos · ${photos} photos in total`;
  $('todo').replaceChildren(
    ...missing.map((entry) => {
      const item = document.createElement('li');
      const name = document.createElement('span');
      const count = document.createElement('span');
      name.textContent = entry.name;
      count.textContent = `${entry.count}/${state.samples}`;
      count.className = 'count';
      item.append(name, count);
      item.addEventListener('click', () => suggestions.select(entry.name));
      return item;
    }),
  );
  renderLabel();
}

function renderTags() {
  $('tags').replaceChildren(
    ...Object.entries(state.tags).map(([group, values]) => {
      const row = document.createElement('div');
      row.className = 'tag-group';
      const title = document.createElement('span');
      title.textContent = group;
      row.append(title);
      for (const value of values) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = value;
        button.classList.toggle('on', state.chosen[group] === value);
        button.addEventListener('click', () => {
          state.chosen[group] = state.chosen[group] === value ? undefined : value;
          remember();
          renderTags();
        });
        row.append(button);
      }
      return row;
    }),
  );
}

function selectLabel() {
  remember();
  renderLabel();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function postFrame(url, blob) {
  const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? response.statusText);
  return result;
}

function renderDetect() {
  $('detect').classList.toggle('on', state.detecting);
  $('detect').textContent = state.detecting ? 'Detecting…' : 'Detect';
}

function stopDetecting() {
  state.detecting = false;
  renderDetect();
}

function guess(found) {
  return `${found.label} ${found.score.toFixed(2)}${found.sure ? ' (sure)' : ''}`;
}

// The label the model has been sure of in detectFrames frames in a row, or null.
function settle(streak, found) {
  const label = found.sure ? found.label : null;
  streak.count = label && streak.label === label ? streak.count + 1 : Number(Boolean(label));
  streak.label = label;
  return streak.count >= state.detectFrames ? label : null;
}

async function detect() {
  const run = ++state.detectRun;
  const streak = { label: null, count: 0 };
  const active = () => state.detecting && run === state.detectRun;
  while (active()) {
    const blob = camera.ready && !document.hidden ? await camera.capture(detectCanvas, DETECT_QUALITY) : null;
    if (!blob) {
      await sleep(IDLE_MS);
      continue;
    }
    try {
      const found = await postFrame('/api/detect', blob);
      if (!active()) return;
      status(`Seeing: ${guess(found)}`);
      const label = settle(streak, found);
      if (label) {
        stopDetecting();
        suggestions.select(label);
        status(`Detected ${label}`);
      }
    } catch (error) {
      status(`Detecting failed: ${error.message}`, true);
      await sleep(RETRY_MS);
    }
  }
}

function toggleDetect() {
  state.detecting = !state.detecting;
  renderDetect();
  if (state.detecting) detect();
  else status('');
}

async function upload(blob) {
  const label = $('label').value.trim();
  const tags = Object.values(state.chosen).filter(Boolean).join(',');
  state.busy = true;
  renderLabel();
  try {
    const response = await fetch(`/api/photos?label=${encodeURIComponent(label)}&tags=${encodeURIComponent(tags)}`, {
      method: 'POST',
      headers: { 'Content-Type': blob.type || 'application/octet-stream' },
      body: blob,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? response.statusText);
    state.counts = result.counts;
    state.saved.push({ folder: result.folder, file: result.file });
    $('undo').disabled = false;
    status(`Saved ${result.folder}/${result.file} (${Math.round(blob.size / 1024)} KB)`);
  } catch (error) {
    status(`Saving failed: ${error.message}`, true);
  } finally {
    state.busy = false;
    renderProgress();
  }
}

async function undo() {
  const last = state.saved.pop();
  if (!last) return;
  $('undo').disabled = state.saved.length === 0;
  try {
    const response = await fetch(`/api/photos/${encodeURIComponent(last.folder)}/${encodeURIComponent(last.file)}`, {
      method: 'DELETE',
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? response.statusText);
    state.counts = result.counts;
    status(`Deleted ${last.folder}/${last.file}`);
  } catch (error) {
    status(`Deleting failed: ${error.message}`, true);
  }
  renderProgress();
}

async function snap() {
  const captured = camera.capture($('canvas'), JPEG_QUALITY);
  const view = $('camera');
  view.classList.remove('flash');
  void view.offsetWidth;
  view.classList.add('flash');
  const blob = await captured;
  if (blob) upload(blob);
  else status('The frame could not be captured', true);
}

function useFallback(reason) {
  $('camera').hidden = true;
  $('fallback').hidden = false;
  $('fallback-reason').textContent = reason;
  $('snap').hidden = true;
  $('detect').hidden = true;
  stopDetecting();
  $('file').addEventListener('change', () => {
    const file = $('file').files[0];
    $('file').value = '';
    if (!file) return;
    if (!$('label').value.trim()) return status('Choose a label first', true);
    upload(file);
  });
}

async function start() {
  restore();
  const session = await (await fetch('/api/session')).json();
  const { mask } = session;
  Object.assign(state, {
    labels: session.labels, counts: session.counts, samples: session.samples, tags: session.tags,
    nothing: mask.nothing, split: mask.split, detectFrames: session.detectFrames,
  });
  camera.setMask(mask);
  if (mask.text.title) document.title = mask.text.title;
  if (mask.text.label) $('label').placeholder = mask.text.label;
  if (mask.text.nothing) $('nothing').textContent = mask.text.nothing;
  $('detect').hidden = !session.detect;
  suggestions.labels = state.labels;
  $('output').textContent = `Saved to ${session.output}`;
  $('label').addEventListener('input', () => {
    remember();
    renderLabel();
  });
  $('nothing').addEventListener('click', () => suggestions.select(state.nothing));
  $('detect').addEventListener('click', toggleDetect);
  $('snap').addEventListener('click', snap);
  $('undo').addEventListener('click', undo);
  renderTags();
  renderProgress();
  await camera.open();
}

start().catch((error) => status(`Starting failed: ${error.message}`, true));
