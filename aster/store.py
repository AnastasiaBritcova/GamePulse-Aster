"""Локальная доска задач. Одна транзакция на подтверждение, без перезаписи записей."""
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from time import monotonic


@dataclass(frozen=True)
class Exchange:
    question: str
    answer: str
    evidence: str


@dataclass
class Context:
    level: int | None = None
    day: int | None = None
    pending: dict | None = None
    exchange: Exchange | None = None
    browsing_book: bool = False
    touched: float = field(default_factory=monotonic)

    def propose(self, draft):
        self.pending = {**draft, "nonce": secrets.token_urlsafe(24)}
        return self.pending

    def decide(self, db, nonce, approved):
        if not self.pending or not secrets.compare_digest(self.pending["nonce"], nonce):
            raise ValueError("Нет такого предложения или решение уже принято.")
        draft = self.pending
        if not approved:
            self.pending = None
            return {"status": "cancelled", "answer": "Сохранение отменено. Доска задач не изменилась."}
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS issues(
                id INTEGER PRIMARY KEY, title TEXT UNIQUE, body TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            inserted = conn.execute("INSERT OR IGNORE INTO issues(title, body) VALUES (?, ?)",
                                    (draft["title"], draft["text"])).rowcount
            number, body = conn.execute("SELECT id, body FROM issues WHERE title=?",
                                        (draft["title"],)).fetchone()
            if body != draft["text"]:
                raise ValueError("На доске есть другая задача с таким названием. Запись не изменена.")
        self.pending = None
        return {"status": "saved" if inserted else "exists", "id": number,
                "answer": f"Задача №{number} " + ("сохранена" if inserted else "уже есть") +
                          " на локальной доске. " + draft["title"] + "."}


def board(db):
    if not db.exists():
        return []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM issues ORDER BY id DESC LIMIT 10")]
