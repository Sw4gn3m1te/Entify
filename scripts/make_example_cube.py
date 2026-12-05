import argparse
import hashlib
import json
import random
import sqlite3
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from entify import __version__
from entify.cube.replay import MAIN_CUBE_ID, replay

API_URL = "https://api.scryfall.com"
HEADERS = {"User-Agent": f"entify/{__version__} (card classifier)", "Accept": "application/json"}
API_INTERVAL = 0.6
MAX_WAIT = 60
COLLECTION_SIZE = 75
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cube"
DEFAULT_OUT = DATA_DIR / "example.sqlite"
DEFAULT_CACHE = DATA_DIR / "example_cache"

SKIPPED_LAYOUTS = {"token", "double_faced_token", "emblem", "art_series", "vanguard", "scheme", "planar", "front_card"}
SKIPPED_SET_TYPES = {"token", "minigame"}
SECONDARY_SET_TYPES = (
    "memorabilia", "promo", "box", "funny", "token", "alchemy", "minigame", "treasure_chest", "vanguard",
)

MAIN_RESERVE = 40
EXTENSION_SIZE = 30
PRINTING_CHANGES = 3


class Scryfall:
    def __init__(self, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.last_request = 0.0

    def fetch(self, path, body=None):
        key = hashlib.sha256((path + json.dumps(body, sort_keys=True)).encode()).hexdigest()[:24]
        cached = self.cache / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))
        data = self.request(path, body)
        cached.write_text(json.dumps(data), encoding="utf-8")
        return data

    def request(self, path, body, attempts=4):
        headers = dict(HEADERS, **({"Content-Type": "application/json"} if body is not None else {}))
        payload = json.dumps(body).encode() if body is not None else None
        for attempt in range(attempts):
            time.sleep(max(0.0, self.last_request + API_INTERVAL - time.monotonic()))
            self.last_request = time.monotonic()
            try:
                request = urllib.request.Request(API_URL + path, data=payload, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return {"object": "list", "data": [], "not_found": True}
                if error.code != 429 or attempt == attempts - 1:
                    raise
                time.sleep(min(int(error.headers.get("Retry-After") or 0) or 30, MAX_WAIT))

    def collection(self, names):
        found, missing = [], []
        for start in range(0, len(names), COLLECTION_SIZE):
            chunk = names[start:start + COLLECTION_SIZE]
            data = self.fetch("/cards/collection", {"identifiers": [{"name": name} for name in chunk]})
            found += data["data"]
            missing += [identifier["name"] for identifier in data.get("not_found", [])]
        return found, missing

    def prints(self, oracle_id):
        query = urllib.parse.urlencode({"q": f"oracleid:{oracle_id}", "unique": "prints", "order": "released"})
        return self.fetch(f"/cards/search?{query}")["data"]


def oracle_id(card):
    return card.get("oracle_id") or (card.get("card_faces") or [{}])[0].get("oracle_id")


def playable(card):
    return (
        card.get("object") == "card"
        and not card.get("digital")
        and not card.get("oversized")
        and "paper" in card.get("games", ["paper"])
        and card.get("layout") not in SKIPPED_LAYOUTS
        and card.get("set_type") not in SKIPPED_SET_TYPES
        and bool(oracle_id(card))
    )


def normalize_name(name):
    decomposed = unicodedata.normalize("NFD", name)
    return "".join(c for c in decomposed if not 0x300 <= ord(c) <= 0x36F).lower().strip()


def price(prices, *keys):
    for key in keys:
        value = (prices or {}).get(key)
        if value not in (None, ""):
            return float(value)
    return None


def joined_faces(faces, key):
    parts = [face.get(key) for face in faces if face.get(key)]
    return " // ".join(parts) if parts else None


def card_row(card):
    faces = card.get("card_faces") or []
    front = faces[0] if faces else {}
    images = card.get("image_uris") or front.get("image_uris") or {}
    mapped_faces = [
        {
            "name": face.get("name", ""),
            "manaCost": face.get("mana_cost") or None,
            "typeLine": face.get("type_line", ""),
            "oracleText": face.get("oracle_text"),
            "colors": face.get("colors"),
            "imageNormal": (face.get("image_uris") or {}).get("normal"),
            "imageSmall": (face.get("image_uris") or {}).get("small"),
        }
        for face in faces
    ]
    prices = card.get("prices")
    return {
        "scryfall_id": card["id"],
        "oracle_id": oracle_id(card),
        "name": card["name"],
        "name_norm": normalize_name(card["name"]),
        "set_code": card["set"],
        "set_name": card.get("set_name") or card["set"].upper(),
        "collector_number": card.get("collector_number", ""),
        "released_at": card.get("released_at"),
        "mana_cost": card.get("mana_cost", joined_faces(faces, "mana_cost") if faces else None),
        "cmc": card.get("cmc", 0) if isinstance(card.get("cmc"), (int, float)) else 0,
        "type_line": card.get("type_line") or joined_faces(faces, "type_line") or "",
        "oracle_text": card.get("oracle_text", joined_faces(faces, "oracle_text") if faces else None),
        "colors": json.dumps(card.get("colors", front.get("colors", []))),
        "color_identity": json.dumps(card.get("color_identity", [])),
        "rarity": card.get("rarity", "common"),
        "layout": card.get("layout", "normal"),
        "image_normal": images.get("normal"),
        "image_small": images.get("small"),
        "image_art_crop": images.get("art_crop"),
        "card_faces": json.dumps(mapped_faces) if mapped_faces else None,
        "price_usd": price(prices, "usd", "usd_foil", "usd_etched"),
        "price_eur": price(prices, "eur", "eur_foil", "eur_etched"),
        "games": json.dumps(card.get("games", [])),
        "set_type": card.get("set_type", ""),
        "promo": int(bool(card.get("promo"))),
        "produced_mana": json.dumps(card.get("produced_mana", [])),
        "frame": card.get("frame", ""),
        "frame_effects": json.dumps(card.get("frame_effects", [])),
        "full_art": int(bool(card.get("full_art"))),
        "border_color": card.get("border_color", ""),
    }


def migrate(db, migrations):
    db.execute("CREATE TABLE IF NOT EXISTS schema_migrations (\n"
               "    version    INTEGER PRIMARY KEY,\n"
               "    name       TEXT NOT NULL,\n"
               "    applied_at TEXT NOT NULL\n"
               "  )")
    files = sorted(
        (path for path in Path(migrations).glob("*.sql") if path.name.split("_", 1)[0].isdigit()),
        key=lambda path: int(path.name.split("_", 1)[0]),
    )
    if not files:
        raise SystemExit(f"no numbered migrations in {migrations}")
    for path in files:
        db.executescript(path.read_text(encoding="utf-8"))
        db.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
            (int(path.name.split("_", 1)[0]), path.name, timestamp(datetime.now(timezone.utc))),
        )
        db.commit()
    return [path.name for path in files]


def timestamp(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def at(text):
    return timestamp(datetime.fromisoformat(text).replace(tzinfo=timezone.utc))


def insert_cards(db, rows):
    columns = list(rows[0])
    db.executemany(
        f"INSERT OR REPLACE INTO cards ({', '.join(columns)}) VALUES ({', '.join(':' + c for c in columns)})", rows
    )
    db.execute("DELETE FROM card_search")
    db.execute(f"""INSERT INTO card_search (oracle_id, name, name_norm, default_scryfall_id)
        SELECT oracle_id, name, name_norm, scryfall_id FROM (
          SELECT oracle_id, name, name_norm, scryfall_id,
            ROW_NUMBER() OVER (
              PARTITION BY oracle_id
              ORDER BY
                (promo = 1 OR set_type IN ({', '.join(repr(t) for t in SECONDARY_SET_TYPES)}) OR set_code = 'plst'),
                released_at DESC,
                CAST(collector_number AS INTEGER),
                collector_number
            ) AS rank
          FROM cards
        ) WHERE rank = 1""")


class History:
    def __init__(self, db):
        self.db = db

    def change(self, cube_id, when, note, adds=(), removes=(), replaces=()):
        change_id = self.db.execute(
            "INSERT INTO changes (created_at, note, cube_id) VALUES (?, ?, ?)", (at(when), note, cube_id)
        ).lastrowid
        items = [("remove", card) for card in removes] + [("add", card) for card in adds]
        for old, new in replaces:
            items += [("remove", old), ("add", new)]
        self.db.executemany(
            "INSERT INTO change_items (change_id, action, scryfall_id, oracle_id, card_name) VALUES (?, ?, ?, ?, ?)",
            [(change_id, action, card["id"], oracle_id(card), card["name"]) for action, card in items],
        )
        return change_id

    def key_date(self, when, label):
        self.db.execute("INSERT INTO key_dates (at, label, created_at) VALUES (?, ?, ?)", (at(when), label, at(when)))

    def materialize(self):
        for (cube_id,) in self.db.execute("SELECT id FROM cubes").fetchall():
            self.db.execute("DELETE FROM cube_cards WHERE cube_id = ?", (cube_id,))
            self.db.executemany(
                "INSERT INTO cube_cards (scryfall_id, oracle_id, card_name, added_change_id, cube_id) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (entry.scryfall_id, entry.oracle_id, entry.card_name, entry.change_id, cube_id)
                    for entry in replay(self.db, None, cube_id)
                ],
            )


def other_printing(scryfall, card):
    candidates = [
        printing for printing in scryfall.prints(oracle_id(card))
        if printing["id"] != card["id"] and playable(printing) and printing["lang"] == "en"
    ]
    regular = [printing for printing in candidates if not printing.get("promo")]
    return (regular or candidates or [None])[-1]


def write_history(db, scryfall, cards, rng):
    pool = list(cards)
    rng.shuffle(pool)
    extension = pool[:EXTENSION_SIZE]
    reserve = pool[EXTENSION_SIZE:EXTENSION_SIZE + MAIN_RESERVE]
    main = pool[EXTENSION_SIZE + MAIN_RESERVE:]

    upgrades, extra_printings = [], []
    for card in main:
        if len(upgrades) == PRINTING_CHANGES:
            break
        newer = other_printing(scryfall, card)
        if newer:
            upgrades.append((card, newer))
            extra_printings.append(newer)
    upgraded = {old["id"] for old, _ in upgrades}
    removable = [card for card in main if card["id"] not in upgraded]
    rng.shuffle(removable)

    def take(items, count):
        taken = items[:count]
        del items[:count]
        return taken

    history = History(db)
    db.execute("UPDATE cubes SET created_at = ? WHERE id = ?", (at("2025-01-12T18:00:00"), MAIN_CUBE_ID))
    history.change(MAIN_CUBE_ID, "2025-01-12T19:30:00", "Initial cube", adds=main)
    history.key_date("2025-02-01T12:00:00", "First draft weekend")
    history.change(MAIN_CUBE_ID, "2025-03-03T20:15:00", "Spring swaps",
                   removes=take(removable, 8), adds=take(reserve, 8))
    extension_id = db.execute(
        "INSERT INTO cubes (slug, name, kind, sort_order, created_at) VALUES (?, ?, 'extension', 1, ?)",
        ("example-extension", "Example extension", at("2025-03-15T10:00:00")),
    ).lastrowid
    extension_start = take(extension, 20) + removable[:2]
    history.change(extension_id, "2025-03-16T17:45:00", "Initial extension", adds=extension_start)
    history.change(MAIN_CUBE_ID, "2025-02-20T21:00:00", "Swaps entered later",
                   removes=take(removable, 2), adds=take(reserve, 2))
    history.key_date("2025-04-05T12:00:00", "Spring league")
    history.change(MAIN_CUBE_ID, "2025-05-10T19:00:00", "Printing upgrades", replaces=upgrades)
    history.change(extension_id, "2025-05-20T18:30:00", "Extension update",
                   removes=extension_start[:4], adds=take(extension, 6))
    temporary = take(reserve, 1)
    history.change(MAIN_CUBE_ID, "2025-06-02T20:00:00", "Early summer swaps",
                   removes=take(removable, 6), adds=take(reserve, 5) + temporary)
    history.change(MAIN_CUBE_ID, "2025-06-10T20:00:00", "Removed again", removes=temporary)
    history.key_date("2025-06-30T12:00:00", "Summer cube")
    history.change(MAIN_CUBE_ID, "2025-08-14T19:00:00", "Since summer",
                   removes=take(removable, 4), adds=take(reserve, 4))
    history.change(extension_id, "2025-08-20T18:00:00", "More extension cards", adds=take(extension, 3))
    history.materialize()
    return extra_printings


def main():
    parser = argparse.ArgumentParser(description="Create an example cube app database with a plausible history.")
    parser.add_argument("migrations", type=Path, help="migrations folder of the cube app (NNN_name.sql files)")
    parser.add_argument("cards", type=Path, help="card list, one card name per line")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"database to create (default: {DEFAULT_OUT})")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help=f"folder for cached Scryfall responses (default: {DEFAULT_CACHE})")
    parser.add_argument("--seed", type=int, default=0, help="seed for picking the changes (default: 0)")
    args = parser.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists, delete it first")
    names = list(dict.fromkeys(line.strip() for line in args.cards.read_text(encoding="utf-8").splitlines()))
    names = [name for name in names if name]
    scryfall = Scryfall(args.cache)
    found, missing = scryfall.collection(names)
    front_names = {name.split(" // ")[0]: name for name in missing if " // " in name}
    if front_names:
        found_by_front, still_missing = scryfall.collection(list(front_names))
        found += found_by_front
        missing = [name for name in missing if " // " not in name] + [front_names[name] for name in still_missing]
    cards = [card for card in found if playable(card)]
    needed = EXTENSION_SIZE + MAIN_RESERVE + PRINTING_CHANGES
    if len(cards) <= needed:
        raise SystemExit(f"only {len(cards)} cards found, need more than {needed}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out)
    try:
        db.execute("PRAGMA journal_mode = WAL")
        migrate(db, args.migrations)
        extra = write_history(db, scryfall, cards, random.Random(args.seed))
        insert_cards(db, [card_row(card) for card in cards + extra])
        db.commit()
    except BaseException:
        db.close()
        args.out.unlink()
        raise
    db.close()

    print(f"{len(cards)} cards resolved, written to {args.out}")
    if missing:
        print(f"not found on Scryfall ({len(missing)}): {', '.join(missing)}")


if __name__ == "__main__":
    main()
