import { Camera } from '/common/camera.js';
import { $, postBlob, requestJson, showStatus as status, sleep } from '/common/page.js';
import { Suggestions } from '/common/suggest.js';

const STORE_KEY = 'entify-test';
const FRAME_QUALITY = 0.85;
const TOP = 3;
const RETRY_MS = 1000;

const state = { last: null };

const suggestions = new Suggestions({ input: $('label'), list: $('suggestions'), onSelect: changeLabel });
const camera = new Camera({
  video: $('video'), guide: $('guide'), select: $('camera-select'), onUnavailable: showUnavailable,
});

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

async function scan() {
  for await (const blob of camera.frames($('canvas'), FRAME_QUALITY)) {
    try {
      render(await postBlob('/api/predict', blob));
      status('');
    } catch (error) {
      status(`Prediction failed: ${error.message}`, true);
      await sleep(RETRY_MS);
    }
  }
}

async function start() {
  $('label').value = localStorage.getItem(STORE_KEY) ?? '';
  const session = await requestJson('/api/session');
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
