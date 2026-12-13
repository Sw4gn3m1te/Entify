import { Camera } from '/common/camera.js';
import { Suggestions } from '/common/suggest.js';

const STORE_KEY = 'entify-test';
const CAMERA_KEY = 'entify-photos-camera';
const FRAME_QUALITY = 0.85;
const TOP = 3;
const IDLE_MS = 300;
const RETRY_MS = 1000;

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const state = { last: null };

const suggestions = new Suggestions({ input: $('label'), list: $('suggestions'), onSelect: changeLabel });
const camera = new Camera({
  video: $('video'), guide: $('guide'), select: $('camera-select'), storageKey: CAMERA_KEY, onUnavailable: showUnavailable,
});

function status(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

function showUnavailable(reason) {
  $('camera').hidden = true;
  $('unavailable').hidden = false;
  $('unavailable').textContent = `The live camera is not available here (${reason}).`;
}

function changeLabel() {
  localStorage.setItem(STORE_KEY, $('label').value);
  if (state.last) render(state.last);
}

function cell(prediction, truth, first) {
  const td = document.createElement('td');
  if (!prediction) {
    td.textContent = '–';
    return td;
  }
  const score = document.createElement('span');
  score.className = 'score';
  score.textContent = prediction.score.toFixed(2);
  td.append(prediction.label, score);
  const right = prediction.label.toLowerCase() === truth;
  td.classList.toggle('right', Boolean(truth) && right);
  td.classList.toggle('wrong', Boolean(truth) && first && !right);
  return td;
}

function textCells(tag, texts) {
  return texts.map((text) => Object.assign(document.createElement(tag), { textContent: text }));
}

// One column per model: its top labels, and its time per frame below.
function render(result) {
  state.last = result;
  const truth = $('label').value.trim().toLowerCase();
  $('rows').replaceChildren(
    ...Array.from({ length: TOP }, (_, rank) => {
      const row = document.createElement('tr');
      row.append(...result.models.map((model) => cell(model.top[rank], truth, rank === 0)));
      return row;
    }),
  );
  $('times').replaceChildren(...textCells('td', result.models.map((model) => `${Math.round(model.ms)} ms`)));
}

async function predict(blob) {
  const response = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? response.statusText);
  return result;
}

async function scan() {
  for (;;) {
    const blob = document.hidden || !camera.ready ? null : await camera.capture($('canvas'), FRAME_QUALITY);
    if (!blob) {
      await sleep(IDLE_MS);
      continue;
    }
    try {
      render(await predict(blob));
      status('');
    } catch (error) {
      status(`Prediction failed: ${error.message}`, true);
      await sleep(RETRY_MS);
    }
  }
}

async function start() {
  $('label').value = localStorage.getItem(STORE_KEY) ?? '';
  const session = await (await fetch('/api/session')).json();
  suggestions.labels = session.labels;
  camera.setMask(session.mask);
  $('names').replaceChildren(...textCells('th', session.models));
  $('label').addEventListener('input', changeLabel);
  $('clear').addEventListener('click', () => {
    $('label').value = '';
    changeLabel();
  });
  await camera.open();
  scan();
}

start().catch((error) => status(`Starting failed: ${error.message}`, true));
