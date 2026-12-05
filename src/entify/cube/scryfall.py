import gzip
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

from entify import __version__
from entify.cube.paths import DATA_DIR, IMAGE_DIR, POOL_FILE, SCRYFALL_DIR

USER_AGENT = f"entify/{__version__} (card classifier)"
JSON_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
IMAGE_HEADERS = {"User-Agent": USER_AGENT, "Accept": "image/jpeg,image/*"}
BULK_HEADERS = {"User-Agent": USER_AGENT, "Accept": "*/*"}
BULK_LIST_URL = "https://api.scryfall.com/bulk-data"
CARD_URL = "https://api.scryfall.com/cards/{}"

IMAGE_SIZE = "large"
USABLE_GERMAN_STATUSES = ("highres_scan", "lowres")
STATUS_RANK = {"highres_scan": 3, "lowres": 2, "placeholder": 1, "missing": 0}
MAX_AGE_DAYS = 7
PARALLEL_DOWNLOADS = 4
ATTEMPTS = 5
API_INTERVAL = 0.15
DEFAULT_RETRY_WAIT = 30
MAX_RETRY_WAIT = 120
CHUNK_SIZE = 1 << 20
REQUEST_ERRORS = (urllib.error.URLError, OSError, http.client.HTTPException)

GERMAN_MARKER = '"lang":"de"'
JPEG_MAGIC = b"\xff\xd8"

log = logging.getLogger(__name__)


class ScryfallError(Exception):
    pass


class NotFound(ScryfallError):
    pass


CARD_ERRORS = (ScryfallError, OSError, ValueError, KeyError)


@dataclass
class CardImages:
    lang: str = None
    status: str = "missing"
    german_id: str = None
    paths: list = field(default_factory=list)
    reason: str = None


class RequestSpacer:
    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        time.sleep(delay)


API_SPACER = RequestSpacer(API_INTERVAL)


def retry_delay(error, attempt):
    if error.code == 429:
        try:
            return min(int(error.headers.get("Retry-After")), MAX_RETRY_WAIT)
        except (TypeError, ValueError):
            return DEFAULT_RETRY_WAIT
    if error.code >= 500:
        return 2**attempt
    return None


def with_retries(url, operation):
    last_error = None
    for attempt in range(ATTEMPTS):
        try:
            return operation()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise NotFound(f"{url}: not found") from error
            delay = retry_delay(error, attempt)
            if delay is None:
                raise ScryfallError(f"{url}: HTTP {error.code}") from error
            last_error = error
        except REQUEST_ERRORS as error:
            delay = 2**attempt
            last_error = error
        time.sleep(delay)
    raise ScryfallError(f"{url}: {last_error}")


def fetch(url, headers, spacer=None):
    def operation():
        if spacer:
            spacer.wait()
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
            return response.read()

    return with_retries(url, operation)


def get_json(url):
    return json.loads(fetch(url, JSON_HEADERS, API_SPACER))


def is_fresh(path, max_age_days):
    return path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400


def write_atomically(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(target)


def stream_to_file(url, target, listed_size):
    partial = target.with_suffix(target.suffix + ".part")

    def operation():
        request = urllib.request.Request(url, headers=BULK_HEADERS)
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as file:
                expected = int(response.headers.get("Content-Length") or listed_size)
                with tqdm(total=expected, desc=target.name, unit="B", unit_scale=True, disable=None) as bar:
                    while chunk := response.read(CHUNK_SIZE):
                        file.write(chunk)
                        bar.update(len(chunk))
                if file.tell() != expected:
                    raise OSError(f"truncated download: {file.tell()} of {expected} bytes")
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(target)

    with_retries(url, operation)


def download_bulk(directory, max_age_days):
    target = directory / "all_cards.jsonl.gz"
    if is_fresh(target, max_age_days):
        return target
    entries = get_json(BULK_LIST_URL)["data"]
    entry = next((entry for entry in entries if entry["type"] == "all_cards"), None)
    if entry is None:
        raise ScryfallError("Scryfall bulk data list has no all_cards entry")
    directory.mkdir(parents=True, exist_ok=True)
    stream_to_file(entry["jsonl_download_uri"], target, entry.get("compressed_size"))
    return target


def face_urls(card):
    faces = card.get("card_faces") or []
    if faces and all("image_uris" in face for face in faces):
        sources = [face["image_uris"] for face in faces]
    elif "image_uris" in card:
        sources = [card["image_uris"]]
    else:
        return []
    if any(IMAGE_SIZE not in source for source in sources):
        return []
    return [source[IMAGE_SIZE] for source in sources]


def printing_key(set_code, collector_number):
    return f"{set_code}/{collector_number}"


def german_printings(bulk_path):
    with gzip.open(bulk_path, "rt", encoding="utf-8") as file:
        for line in tqdm(file, desc="indexing", unit="card", leave=False, disable=None):
            if GERMAN_MARKER not in line:
                continue
            card = json.loads(line)
            if card.get("lang") == "de":
                yield card


def build_german_index(bulk_path, index_path):
    index = {}
    for card in german_printings(bulk_path):
        key = printing_key(card["set"], card["collector_number"])
        entry = {"id": card["id"], "image_status": card["image_status"], "urls": face_urls(card)}
        if key in index:
            log.warning("duplicate German printing %s (%s and %s)", key, index[key]["id"], entry["id"])
            if STATUS_RANK[entry["image_status"]] <= STATUS_RANK[index[key]["image_status"]]:
                continue
        index[key] = entry
    if not index:
        raise ScryfallError(f"No German printings found in {bulk_path}")
    write_atomically(index_path, json.dumps(index).encode("utf-8"))
    return index


def load_german_index(directory=SCRYFALL_DIR, max_age_days=MAX_AGE_DAYS):
    index_path = directory / "de_index.json"
    if is_fresh(index_path, max_age_days):
        return json.loads(index_path.read_text(encoding="utf-8"))
    return build_german_index(download_bulk(directory, max_age_days), index_path)


def german_printing(card, german_index):
    return german_index.get(printing_key(card["set_code"], card["collector_number"]))


def german_rejection(german):
    if german is None:
        return "no German printing with this set and collector number"
    if german["image_status"] not in USABLE_GERMAN_STATUSES:
        return f"German image status {german['image_status']}"
    if not german["urls"]:
        return "German printing has no image urls"
    return None


def english_urls(scryfall_id):
    try:
        return face_urls(get_json(CARD_URL.format(scryfall_id)))
    except NotFound:
        return []


def download_image(url, target):
    if target.exists():
        return
    data = fetch(url, IMAGE_HEADERS)
    if not data.startswith(JPEG_MAGIC):
        raise ScryfallError(f"{url}: not a JPEG")
    write_atomically(target, data)


def download_faces(card, urls, lang, image_dir):
    paths = []
    for face, url in enumerate(urls):
        target = image_dir / card["scryfall_id"] / f"{face}_{lang}.jpg"
        download_image(url, target)
        paths.append(target)
    return paths


def collect_card_images(card, german_index, image_dir):
    german = german_printing(card, german_index)
    reason = german_rejection(german)
    german_id = german["id"] if german else None
    if reason is None:
        try:
            paths = download_faces(card, german["urls"], "de", image_dir)
            return CardImages("de", german["image_status"], german_id, paths)
        except CARD_ERRORS as error:
            reason = f"German download failed: {error}"
    try:
        urls = english_urls(card["scryfall_id"])
        if not urls:
            return CardImages(german_id=german_id, reason=f"{reason}; English card has no image")
        paths = download_faces(card, urls, "en", image_dir)
    except CARD_ERRORS as error:
        return CardImages(german_id=german_id, reason=f"{reason}; English image failed: {error}")
    return CardImages("en", "english_fallback", german_id, paths, reason)


def fetch_card_images(pool_path=POOL_FILE, image_dir=IMAGE_DIR, scryfall_dir=SCRYFALL_DIR,
                      max_age_days=MAX_AGE_DAYS):
    pool = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    german_index = load_german_index(scryfall_dir, max_age_days)
    cards = pool["cards"]

    def collect(card):
        return collect_card_images(card, german_index, image_dir)

    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as executor:
        results = list(tqdm(executor.map(collect, cards), total=len(cards), desc="card images",
                            unit="card", disable=None))

    manifest = build_manifest(cards, results)
    write_atomically(image_dir / "manifest.json", json.dumps(manifest, indent=1).encode("utf-8"))
    write_atomically(image_dir / "coverage.md", coverage_report(manifest).encode("utf-8"))
    return manifest


def project_path(path):
    try:
        return path.relative_to(DATA_DIR.parent).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_manifest(cards, results):
    return {
        str(card["class_index"]): {
            "scryfall_id": card["scryfall_id"],
            "name": card["name"],
            "lang": result.lang,
            "de_scryfall_id": result.german_id,
            "image_status": result.status,
            "images": [project_path(path) for path in result.paths],
            "reason": result.reason,
        }
        for card, result in zip(cards, results)
    }


def coverage_report(manifest):
    entries = list(manifest.values())
    lines = [
        "# Image coverage",
        "",
        f"- German: {sum(entry['lang'] == 'de' for entry in entries)}",
        f"- English fallback: {sum(entry['lang'] == 'en' for entry in entries)}",
        f"- Missing: {sum(entry['lang'] is None for entry in entries)}",
        f"- Total: {len(entries)}",
    ]
    exceptions = [(index, entry) for index, entry in manifest.items() if entry["lang"] != "de"]
    if exceptions:
        lines += ["", "| Class | Name | Used | Reason |", "|---|---|---|---|"]
        for index, entry in exceptions:
            lines.append(f"| {index} | {entry['name']} | {entry['lang'] or 'missing'} | {entry['reason']} |")
    return "\n".join(lines) + "\n"
