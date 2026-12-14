export const $ = (id) => document.getElementById(id);
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function showStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

// The JSON answer of the server; throws with the server's error message if the request failed.
export async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail ?? response.statusText);
  return result;
}

export function postBlob(url, blob) {
  return requestJson(url, {
    method: 'POST', headers: { 'Content-Type': blob.type || 'application/octet-stream' }, body: blob,
  });
}
