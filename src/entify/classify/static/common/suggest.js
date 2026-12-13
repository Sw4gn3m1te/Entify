const MAX_SUGGESTIONS = 8;

// As folder_name in entify/classify/labels.py; split is the mask's.
export function folderName(label, split = '') {
  return (split ? label.split(split)[0] : label).trim().replace(/[<>:"/\\|?*\x00-\x1f]/g, '').replace(/^[ .]+|[ .]+$/g, '');
}

function searchable(text) {
  return text.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
}

export class Suggestions {
  constructor({ input, list, detail = () => '', onSelect = () => {} }) {
    Object.assign(this, { input, list, detail, onSelect, labels: [], selectOnRelease: false });
    input.addEventListener('input', () => this.render());
    input.addEventListener('focus', () => {
      input.select();
      this.selectOnRelease = true;
      this.render();
    });
    // The tap that focuses the box places the cursor when it is released, which would undo the selection.
    input.addEventListener('pointerup', (event) => {
      if (!this.selectOnRelease) return;
      this.selectOnRelease = false;
      event.preventDefault();
      input.select();
    });
    input.addEventListener('blur', () => {
      this.selectOnRelease = false;
      this.hide();
    });
    input.addEventListener('keydown', (event) => {
      this.selectOnRelease = false;
      if (event.key === 'Escape') this.hide();
      if (event.key !== 'Enter') return;
      const first = this.list.hidden ? undefined : this.matches()[0];
      if (first) this.select(first);
      else input.blur();
    });
  }

  matches() {
    const query = searchable(this.input.value.trim());
    if (!query) return [];
    return this.labels
      .map((label) => ({ label, at: searchable(label).indexOf(query) }))
      .filter(({ label, at }) => at >= 0 && searchable(label) !== query)
      .sort((a, b) => (a.at !== 0) - (b.at !== 0) || a.label.localeCompare(b.label))
      .slice(0, MAX_SUGGESTIONS)
      .map(({ label }) => label);
  }

  render() {
    const matches = this.matches();
    this.list.replaceChildren(
      ...matches.map((label) => {
        const item = document.createElement('li');
        item.setAttribute('role', 'option');
        const name = document.createElement('span');
        name.textContent = label;
        item.append(name);
        const detail = this.detail(label);
        if (detail) {
          const extra = document.createElement('span');
          extra.className = 'count';
          extra.textContent = detail;
          item.append(extra);
        }
        item.addEventListener('pointerdown', (event) => {
          event.preventDefault();
          this.select(label);
        });
        return item;
      }),
    );
    this.list.hidden = matches.length === 0;
  }

  hide() {
    this.list.hidden = true;
  }

  select(label) {
    this.input.value = label;
    this.hide();
    this.input.blur();
    this.onSelect(label);
  }
}
