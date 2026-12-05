from dataclasses import dataclass

MAIN_CUBE_ID = 1

# Changes can be inserted into the past, so history is ordered by time with ties broken by id.
AT_OR_BEFORE = "(c.created_at < :t OR (c.created_at = :t AND c.id <= :i))"


@dataclass(frozen=True)
class Entry:
    instance_id: int
    scryfall_id: str
    oracle_id: str
    card_name: str
    change_id: int
    added_at: str

    @property
    def history_position(self):
        return self.added_at, self.change_id, self.instance_id


def change_position(db, change_id):
    row = db.execute("SELECT created_at, id FROM changes WHERE id = ?", (change_id,)).fetchone()
    return {"t": row[0], "i": row[1]} if row else None


def item_rows(db, cube_id, at_change_id=None):
    position = None if at_change_id is None else change_position(db, at_change_id)
    if at_change_id is not None and position is None:
        return []
    condition = f"AND {AT_OR_BEFORE}" if position else ""
    return db.execute(
        f"""SELECT ci.id, ci.change_id, c.created_at, ci.action, ci.scryfall_id, ci.oracle_id, ci.card_name
            FROM change_items ci JOIN changes c ON c.id = ci.change_id
            WHERE c.cube_id = :cube {condition}
            ORDER BY c.created_at, c.id, ci.id""",
        {"cube": cube_id, **(position or {})},
    ).fetchall()


def fold(rows):
    # A remove takes the most recently added copy of that printing; if there is none (the printing of an
    # earlier change was edited), the most recently added copy of the same card.
    copies = {}
    for item_id, change_id, created_at, action, scryfall_id, oracle_id, card_name in rows:
        if action == "add":
            entry = Entry(item_id, scryfall_id, oracle_id, card_name, change_id, created_at)
            copies.setdefault(scryfall_id, []).append(entry)
            continue
        if copies.get(scryfall_id):
            copies[scryfall_id].pop()
            continue
        other = None
        for stack in copies.values():
            if stack and stack[0].oracle_id == oracle_id and (
                other is None or stack[-1].instance_id > other[-1].instance_id
            ):
                other = stack
        if other:
            other.pop()
    return sorted((entry for stack in copies.values() for entry in stack), key=lambda entry: entry.instance_id)


def replay(db, at_change_id=None, cube_id=MAIN_CUBE_ID):
    return fold(item_rows(db, cube_id, at_change_id))
