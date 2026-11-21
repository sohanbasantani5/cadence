"""SQLite storage with 48-hour rolling retention, retryable audio, and auto-learning dictionary."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from cadence.config import DEFAULT_SETTINGS, get_db_path


@dataclass
class TranscriptionEntry:
    id: int
    created_at: float
    audio_path: str
    status: str  # completed | raw_only | cancelled | failed | processing
    raw_text: str
    clean_text: str
    duration_ms: int
    target_app: str
    mode: str  # hold | toggle
    error_message: str

    @property
    def display_text(self) -> str:
        return (self.clean_text or self.raw_text or "").strip()

    @property
    def word_count(self) -> int:
        text = self.display_text
        return len(text.split()) if text else 0


@dataclass
class DictionaryWord:
    id: int
    word: str
    category: str  # manual | auto
    usage_count: int
    created_at: float


@dataclass
class LifetimeStats:
    total_words: int
    avg_wpm: float
    day_streak: int
    last_dictation_date: str  # YYYY-MM-DD


class Database:
    """Thread-safe SQLite store with WAL mode and automatic 48-hour expiry."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS transcriptions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    audio_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'processing',
                    raw_text TEXT NOT NULL DEFAULT '',
                    clean_text TEXT NOT NULL DEFAULT '',
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    target_app TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 'hold',
                    error_message TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_transcriptions_created_at
                    ON transcriptions(created_at DESC);

                CREATE TABLE IF NOT EXISTS dictionary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    word TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    category TEXT NOT NULL DEFAULT 'manual',
                    usage_count INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lifetime_stats (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    total_words INTEGER NOT NULL DEFAULT 0,
                    avg_wpm REAL NOT NULL DEFAULT 0.0,
                    day_streak INTEGER NOT NULL DEFAULT 0,
                    last_dictation_date TEXT NOT NULL DEFAULT ''
                );
                """
            )
            # Initialize lifetime_stats row if not exists
            conn.execute(
                "INSERT OR IGNORE INTO lifetime_stats (id, total_words, avg_wpm, day_streak, last_dictation_date) VALUES (1, 0, 0.0, 0, '')"
            )
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )
            for word in ("Sohan Basantani", "Sohan", "Claude Code", "Codex"):
                conn.execute(
                    "INSERT OR IGNORE INTO dictionary (word, category, created_at) VALUES (?, 'manual', ?)",
                    (word, time.time()),
                )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            if row is not None:
                return str(row["value"])
            return DEFAULT_SETTINGS.get(key, default)

    def get_all_settings(self) -> dict[str, str]:
        result = dict(DEFAULT_SETTINGS)
        with self._lock, self._connect() as conn:
            for row in conn.execute("SELECT key, value FROM settings").fetchall():
                result[str(row["key"])] = str(row["value"])
        return result

    def set_setting(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    # ------------------------------------------------------------------
    # Transcriptions & 48-hour rolling retention
    # ------------------------------------------------------------------
    def create_transcription(
        self,
        audio_path: str,
        duration_ms: int,
        target_app: str = "",
        mode: str = "hold",
        status: str = "processing",
        raw_text: str = "",
        clean_text: str = "",
        error_message: str = "",
        created_at: float | None = None,
    ) -> int:
        ts = time.time() if created_at is None else created_at
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO transcriptions (
                    created_at, audio_path, status, raw_text, clean_text,
                    duration_ms, target_app, mode, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, audio_path, status, raw_text, clean_text, duration_ms, target_app, mode, error_message),
            )
            return int(cur.lastrowid)

    def update_transcription(
        self,
        entry_id: int,
        *,
        status: str | None = None,
        raw_text: str | None = None,
        clean_text: str | None = None,
        error_message: str | None = None,
    ) -> None:
        updates: list[str] = []
        params: list[object] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if raw_text is not None:
            updates.append("raw_text = ?")
            params.append(raw_text)
        if clean_text is not None:
            updates.append("clean_text = ?")
            params.append(clean_text)
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)
        if not updates:
            return
        params.append(entry_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE transcriptions SET {', '.join(updates)} WHERE id = ?", params)

    def get_transcription(self, entry_id: int) -> TranscriptionEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM transcriptions WHERE id = ?", (entry_id,)).fetchone()
            return self._row_to_entry(row) if row else None

    def get_latest_transcription(self) -> TranscriptionEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM transcriptions WHERE (clean_text != '' OR raw_text != '') "
                "ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return self._row_to_entry(row) if row else None

    def list_transcriptions(self, search: str = "", limit: int = 200) -> list[TranscriptionEntry]:
        with self._lock, self._connect() as conn:
            if search.strip():
                like = f"%{search.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM transcriptions
                    WHERE clean_text LIKE ? OR raw_text LIKE ? OR target_app LIKE ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (like, like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM transcriptions ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def delete_transcription(self, entry_id: int) -> None:
        entry = self.get_transcription(entry_id)
        if entry and entry.audio_path:
            try:
                p = Path(entry.audio_path)
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM transcriptions WHERE id = ?", (entry_id,))

    def purge_expired(self, retention_hours: float | None = None, now: float | None = None) -> int:
        """Delete transcriptions and cached audio files older than retention_hours (default 48h)."""
        if retention_hours is None:
            try:
                retention_hours = float(self.get_setting("retention_hours", "48"))
            except ValueError:
                retention_hours = 48.0
        cutoff = (time.time() if now is None else now) - (retention_hours * 3600.0)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, audio_path FROM transcriptions WHERE created_at < ?",
                (cutoff,),
            ).fetchall()
            for row in rows:
                audio_path = str(row["audio_path"] or "")
                if audio_path:
                    try:
                        p = Path(audio_path)
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass
            conn.execute("DELETE FROM transcriptions WHERE created_at < ?", (cutoff,))
            return len(rows)

    # ------------------------------------------------------------------
    # Lifetime Stats (persist across 48-hour purges)
    # ------------------------------------------------------------------
    def get_lifetime_stats(self) -> LifetimeStats:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM lifetime_stats WHERE id = 1").fetchone()
            if row:
                return LifetimeStats(
                    total_words=int(row["total_words"]),
                    avg_wpm=float(row["avg_wpm"]),
                    day_streak=int(row["day_streak"]),
                    last_dictation_date=str(row["last_dictation_date"]),
                )
            return LifetimeStats(0, 0.0, 0, "")

    def update_lifetime_stats_on_dictation(
        self, word_count: int, duration_ms: int, created_at: float | None = None
    ) -> LifetimeStats:
        """Update lifetime stats when a dictation is completed. Returns updated stats."""
        if word_count <= 0 or duration_ms <= 0:
            return self.get_lifetime_stats()

        ts = created_at or time.time()
        date_str = time.strftime("%Y-%m-%d", time.localtime(ts))

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM lifetime_stats WHERE id = 1").fetchone()
            if not row:
                # Should not happen, but handle gracefully
                conn.execute(
                    "INSERT INTO lifetime_stats (id, total_words, avg_wpm, day_streak, last_dictation_date) VALUES (1, ?, ?, 1, ?)",
                    (word_count, word_count / (duration_ms / 60000.0), date_str),
                )
                return LifetimeStats(word_count, word_count / (duration_ms / 60000.0), 1, date_str)

            total_words = int(row["total_words"]) + word_count
            # Recalculate avg_wpm across all completed dictations
            # We'll use a running average approach for simplicity
            old_avg = float(row["avg_wpm"])
            old_total = int(row["total_words"])
            if old_total > 0:
                # Weighted average: (old_avg * old_total + new_wpm * word_count) / total_words
                new_wpm = word_count / (duration_ms / 60000.0)
                avg_wpm = (old_avg * old_total + new_wpm * word_count) / total_words
            else:
                avg_wpm = word_count / (duration_ms / 60000.0)

            # Update day streak
            last_date = str(row["last_dictation_date"])
            day_streak = int(row["day_streak"])
            if last_date != date_str:
                # Check if it's the next day (streak continues) or a gap (streak resets)
                try:
                    from datetime import datetime, timedelta
                    last_dt = datetime.strptime(last_date, "%Y-%m-%d").date()
                    curr_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
                    if curr_dt - last_dt == timedelta(days=1):
                        day_streak += 1
                    elif curr_dt > last_dt:
                        day_streak = 1
                except ValueError:
                    day_streak = 1

            conn.execute(
                "UPDATE lifetime_stats SET total_words = ?, avg_wpm = ?, day_streak = ?, last_dictation_date = ? WHERE id = 1",
                (total_words, avg_wpm, day_streak, date_str),
            )

            return LifetimeStats(total_words, avg_wpm, day_streak, date_str)

    def recalculate_lifetime_stats(self) -> LifetimeStats:
        """Full recalculation from all completed transcriptions (useful after purge or manual fix)."""
        with self._lock, self._connect() as conn:
            # Compute word_count from text fields since it's not a stored column
            rows = conn.execute(
                """
                SELECT 
                    duration_ms,
                    created_at,
                    COALESCE(NULLIF(clean_text, ''), NULLIF(raw_text, '')) as text_content
                FROM transcriptions 
                WHERE status = 'completed' AND duration_ms > 0 
                  AND (clean_text != '' OR raw_text != '')
                ORDER BY created_at ASC
                """
            ).fetchall()

            if not rows:
                conn.execute(
                    "UPDATE lifetime_stats SET total_words = 0, avg_wpm = 0.0, day_streak = 0, last_dictation_date = '' WHERE id = 1"
                )
                return LifetimeStats(0, 0.0, 0, "")

            total_words = 0
            total_wpm_weighted = 0.0
            dates = set()

            for row in rows:
                wc = len(row["text_content"].split()) if row["text_content"] else 0
                if wc <= 0:
                    continue
                dur = int(row["duration_ms"])
                total_words += wc
                wpm = wc / (dur / 60000.0)
                total_wpm_weighted += wpm * wc
                date_str = time.strftime("%Y-%m-%d", time.localtime(float(row["created_at"])))
                dates.add(date_str)

            avg_wpm = total_wpm_weighted / total_words if total_words > 0 else 0.0

            # Calculate streak from sorted dates
            if dates:
                sorted_dates = sorted(dates)
                day_streak = 1
                for i in range(1, len(sorted_dates)):
                    d1 = time.strptime(sorted_dates[i - 1], "%Y-%m-%d")
                    d2 = time.strptime(sorted_dates[i], "%Y-%m-%d")
                    diff = time.mktime(d2) - time.mktime(d1)
                    if diff == 86400:  # exactly 1 day
                        day_streak += 1
                    elif diff > 86400:
                        day_streak = 1
                last_date = sorted_dates[-1]
            else:
                day_streak = 0
                last_date = ""

            conn.execute(
                "UPDATE lifetime_stats SET total_words = ?, avg_wpm = ?, day_streak = ?, last_dictation_date = ? WHERE id = 1",
                (total_words, avg_wpm, day_streak, last_date),
            )

            return LifetimeStats(total_words, avg_wpm, day_streak, last_date)

    # ------------------------------------------------------------------
    # Custom & Auto-Learned Dictionary
    # ------------------------------------------------------------------
    def add_dictionary_word(self, word: str, category: str = "manual") -> bool:
        cleaned = " ".join(word.strip().split())
        if not cleaned or len(cleaned) < 2:
            return False
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, word, category FROM dictionary WHERE word = ? COLLATE NOCASE",
                (cleaned,),
            ).fetchone()
            if existing:
                new_cat = "manual" if (category == "manual" or existing["category"] == "manual") else "auto"
                new_word = cleaned if category == "manual" else str(existing["word"])
                conn.execute(
                    "UPDATE dictionary SET usage_count = usage_count + 1, category = ?, word = ? WHERE id = ?",
                    (new_cat, new_word, existing["id"]),
                )
                return False
            conn.execute(
                "INSERT INTO dictionary (word, category, usage_count, created_at) VALUES (?, ?, 1, ?)",
                (cleaned, category, now),
            )
            return True

    def add_auto_learned_words(self, words: Iterable[str]) -> list[str]:
        added: list[str] = []
        for w in words:
            if self.add_dictionary_word(w, category="auto"):
                added.append(" ".join(w.strip().split()))
        return added

    def list_dictionary(
        self,
        category: str | None = None,
        search: str = "",
    ) -> list[DictionaryWord]:
        clauses: list[str] = []
        params: list[object] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if search.strip():
            clauses.append("word LIKE ? COLLATE NOCASE")
            params.append(f"%{search.strip()}%")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dictionary" + where
                + " ORDER BY category DESC, usage_count DESC, word ASC",
                tuple(params),
            ).fetchall()
            return [
                DictionaryWord(
                    id=int(r["id"]),
                    word=str(r["word"]),
                    category=str(r["category"]),
                    usage_count=int(r["usage_count"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]

    def get_dictionary_words_list(self) -> list[str]:
        return [item.word for item in self.list_dictionary()]

    def delete_dictionary_word(self, word_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM dictionary WHERE id = ?", (word_id,))

    def promote_dictionary_word(self, word_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE dictionary SET category = 'manual' WHERE id = ?", (word_id,))

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> TranscriptionEntry:
        return TranscriptionEntry(
            id=int(row["id"]),
            created_at=float(row["created_at"]),
            audio_path=str(row["audio_path"]),
            status=str(row["status"]),
            raw_text=str(row["raw_text"]),
            clean_text=str(row["clean_text"]),
            duration_ms=int(row["duration_ms"]),
            target_app=str(row["target_app"]),
            mode=str(row["mode"]),
            error_message=str(row["error_message"]),
        )
