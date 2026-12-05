import json
import logging
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from entify.cube.paths import POOL_FILE
from entify.cube.replay import Entry, replay

POOL_VERSION = 1

log = logging.getLogger(__name__)


class PoolError(Exception):
    pass


@dataclass
class PoolCard:
    latest: Entry
    cubes: set = field(default_factory=set)
    current: set = field(default_factory=set)


def connect_read_only(path, mode):
    return sqlite3.connect(f"{path.resolve().as_uri()}?{mode}", uri=True)


@contextmanager
def open_read_only(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no cube database at {path}")
    wal = path.with_name(path.name + "-wal")
    # SQLite creates -wal and -shm files next to a WAL database even for read-only connections. Without
    # pending WAL content the file can be opened as immutable, which creates nothing; otherwise a copy of
    # the database and its WAL is read, so that nothing is written next to the original.
    if not wal.is_file() or wal.stat().st_size == 0:
        db = connect_read_only(path, "immutable=1")
        try:
            yield db
        finally:
            db.close()
        return
    with tempfile.TemporaryDirectory(prefix="entify-pool-") as folder:
        copy = Path(folder) / path.name
        shutil.copyfile(path, copy)
        shutil.copyfile(wal, copy.with_name(wal.name))
        db = connect_read_only(copy, "mode=ro")
        try:
            yield db
        finally:
            db.close()


def key_dates(db):
    rows = db.execute("SELECT id, at, label FROM key_dates ORDER BY at, id").fetchall()
    return [{"id": id_, "at": at, "label": label} for id_, at, label in rows]


def cubes(db):
    rows = db.execute(
        "SELECT id, slug, name, kind FROM cubes ORDER BY kind = 'extension', sort_order, id"
    ).fetchall()
    return [{"id": id_, "slug": slug, "name": name, "kind": kind} for id_, slug, name, kind in rows]


def last_change_before(db, cube_id, at):
    row = db.execute(
        "SELECT id FROM changes WHERE cube_id = ? AND created_at <= ? ORDER BY created_at DESC, id DESC LIMIT 1",
        (cube_id, at),
    ).fetchone()
    return row[0] if row else None


def states(db, cube_list, dates):
    for cube in cube_list:
        for date in dates:
            change_id = last_change_before(db, cube["id"], date["at"])
            if change_id is not None:
                yield cube["slug"], replay(db, change_id, cube["id"]), False
        yield cube["slug"], replay(db, None, cube["id"]), True


def printings(db, scryfall_ids):
    found = {}
    ids = list(scryfall_ids)
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        rows = db.execute(
            f"SELECT scryfall_id, name, set_code, collector_number FROM cards "
            f"WHERE scryfall_id IN ({','.join('?' * len(chunk))})",
            chunk,
        ).fetchall()
        found.update({row[0]: row[1:] for row in rows})
    return found


def build_pool(db, source_name):
    cube_list = cubes(db)
    dates = key_dates(db)
    order = {cube["slug"]: index for index, cube in enumerate(cube_list)}
    pool = {}
    for slug, entries, is_current in states(db, cube_list, dates):
        for entry in entries:
            card = pool.setdefault(entry.oracle_id, PoolCard(entry))
            if entry.history_position > card.latest.history_position:
                card.latest = entry
            card.cubes.add(slug)
            if is_current:
                card.current.add(slug)

    details = printings(db, (card.latest.scryfall_id for card in pool.values()))
    cards = []
    for oracle_id, card in pool.items():
        name, set_code, collector_number = details.get(card.latest.scryfall_id, (card.latest.card_name, "", ""))
        if not set_code:
            log.warning(
                "%s (%s) is not in the cards table: set and collector number unknown",
                name, card.latest.scryfall_id,
            )
        cards.append({
            "scryfall_id": card.latest.scryfall_id,
            "oracle_id": oracle_id,
            "name": name,
            "set_code": set_code,
            "collector_number": collector_number,
            "cubes": sorted(card.cubes, key=order.get),
            "current": sorted(card.current, key=order.get),
        })
    cards.sort(key=lambda card: (card["name"], card["scryfall_id"]))
    return {
        "version": POOL_VERSION,
        "source": source_name,
        "key_dates": dates,
        "cubes": cube_list,
        "cards": [{"class_index": index, **card} for index, card in enumerate(cards)],
    }


def write_pool(database, out=POOL_FILE):
    try:
        with open_read_only(database) as db:
            pool = build_pool(db, Path(database).name)
    except sqlite3.DatabaseError as error:
        raise PoolError(f"{database} is not a readable cube database: {error}") from error
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pool, indent=1, ensure_ascii=False), encoding="utf-8")
    return pool
