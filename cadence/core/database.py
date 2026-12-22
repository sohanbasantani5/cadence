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


_STARTER_CACHE: dict | None = None


def _starter_data() -> dict:
    """Built-in "Cadence Brain" data from cadence/data/starter_dictionary.json (cached)."""
    global _STARTER_CACHE
    if _STARTER_CACHE is None:
        import json
        import sys

        # The package folder works both from source and inside the PyInstaller bundle
        # (--add-data lands it at _internal/cadence/data).
        candidates = [
            Path(__file__).resolve().parents[1] / "data" / "starter_dictionary.json",
            Path(getattr(sys, "_MEIPASS", "")) / "cadence" / "data" / "starter_dictionary.json",
        ]
        _STARTER_CACHE = {"terms": {}, "phonetic_corrections": {}}
        for path in candidates:
            if path.is_file():
                try:
                    _STARTER_CACHE = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                break
    return _STARTER_CACHE


def starter_terms() -> list[str]:
    """All built-in terms (250+), in group order."""
    return [t for group in _starter_data().get("terms", {}).values() for t in group]


def rank_terms_by_recent_use(terms: list[str], recent_text: str) -> list[str]:
    """Terms the user actually said lately first (most used first), then the rest in the given order.

    The speech model only takes ~35 terms as a hint, but the built-in dictionary now spans finance,
    medicine, filming, coding... so the hint follows what THIS user talks about, not a fixed list.
    """
    text = recent_text.lower()
    if not text.strip():
        return list(terms)
    counts = {t: text.count(t.lower()) for t in terms if len(t) >= 3}
    used = sorted((t for t, c in counts.items() if c), key=lambda t: -counts[t])
    seen = set(used)
    return used + [t for t in terms if t not in seen]


def starter_priority_terms() -> list[str]:
    """The most valuable built-in terms, put into the Whisper hint first (brand + tech + Hinglish)."""
    terms = _starter_data().get("terms", {})
    order = ("ai_and_coding", "design_and_video", "business_finance_india", "hinglish_and_phrases",
             "finance_and_accounting", "sales_and_marketing", "medicine_and_biology", "law_and_compliance",
             "science_and_engineering", "filming_and_editing", "ai_models_and_news", "indian_names_and_places")
    return [t for key in order for t in terms.get(key, [])]


def starter_corrections() -> dict[str, str]:
    """Built-in phonetic repairs applied to transcripts (heard -> corrected)."""
    return dict(_starter_data().get("phonetic_corrections", {}))


def load_starter_dictionary() -> dict:
    """Built-in brain still loaded for cleaner + Whisper hints. Not shown in the Dictionary UI."""
    return _starter_data()


# Shown only when a brand-new database has zero dictionary rows. Never personal names.
GENERIC_STARTER_WORDS = ("Cadence", "GitHub", "Figma", "WhatsApp", "Google Meet", "YouTube")
# First install: the starter words are plain entries, and only "Cadence" is pinned to the top.
# Anyone can pin or unpin any word afterwards; no limit.
STARTER_PINNED = ("Cadence",)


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
    pinned: bool = False  # pinned words sort first and are sent to the speech model first


@dataclass
class MeetingEntry:
    id: int
    title: str
    started_at: float
    ended_at: float
    duration_sec: int
    status: str  # recording | paused | processing | completed | failed
    overview: str
    transcript: str
    folder: str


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

                CREATE TABLE IF NOT EXISTS meetings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    ended_at REAL NOT NULL DEFAULT 0,
                    duration_sec INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'recording',
                    overview TEXT NOT NULL DEFAULT '',
                    transcript TEXT NOT NULL DEFAULT '',
                    folder TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_meetings_started_at
                    ON meetings(started_at DESC);
                """
            )
            # Pin support for dictionary words (older databases get the column once).
            if "pinned" not in {r[1] for r in conn.execute("PRAGMA table_info(dictionary)")}:
                conn.execute("ALTER TABLE dictionary ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            # Initialize lifetime_stats row if not exists
            conn.execute(
                "INSERT OR IGNORE INTO lifetime_stats (id, total_words, avg_wpm, day_streak, last_dictation_date) VALUES (1, 0, 0.0, 0, '')"
            )
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                    (key, value),
                )
            # One-time: move shortcuts still at an *earlier shipped default* to the current
            # defaults. Alt blurs the chat box via menu bars; Win opens Start / switches virtual
            # desktops; Ctrl+3 and Ctrl+Shift+C are Chrome's. Any value the user chose themselves
            # (anything not in these old-default lists) is left alone.
            if conn.execute("SELECT 1 FROM settings WHERE key = 'shortcut_defaults_v3'").fetchone() is None:
                for key, old_defaults in (
                    ("hotkey_hold", ("alt+1", "ctrl+win")),
                    ("hotkey_copy_last", ("alt+3", "ctrl+3")),
                    ("hotkey_open_app", ("alt+shift+c", "ctrl+shift+c")),
                ):
                    conn.execute(
                        f"UPDATE settings SET value = ? WHERE key = ? AND value IN ({','.join('?' * len(old_defaults))})",
                        (DEFAULT_SETTINGS[key], key, *old_defaults),
                    )
                conn.execute("INSERT INTO settings (key, value) VALUES ('shortcut_defaults_v3', 'true')")
            # One-time: large-v3 is the recommended Groq model (better on slow speech, Indian
            # English, Hinglish). The old default was turbo; turbo stays selectable in Settings.
            if conn.execute("SELECT 1 FROM settings WHERE key = 'asr_large_v3_default'").fetchone() is None:
                conn.execute(
                    "UPDATE settings SET value = 'whisper-large-v3' WHERE key = 'asr_cloud_model' AND value = 'whisper-large-v3-turbo'"
                )
                conn.execute("INSERT INTO settings (key, value) VALUES ('asr_large_v3_default', 'true')")
            # "Static bar" pill mode was removed: fall back to Wave Only.
            conn.execute("UPDATE settings SET value = 'dynamic' WHERE key = 'pill_mode' AND value NOT IN ('dynamic', 'live_preview')")
            # One-time: the old default was local-only Parakeet. Groq Whisper is now tried
            # first whenever a Groq key exists ("auto"); Local-only stays selectable.
            if conn.execute("SELECT 1 FROM settings WHERE key = 'asr_auto_v1'").fetchone() is None:
                conn.execute(
                    "UPDATE settings SET value = 'auto' WHERE key = 'asr_provider' AND value IN ('parakeet_onnx', 'cloud_openai')"
                )
                conn.execute("INSERT INTO settings (key, value) VALUES ('asr_auto_v1', 'true')")
            dict_count = conn.execute("SELECT COUNT(*) AS n FROM dictionary").fetchone()["n"]
            if dict_count == 0:
                now = time.time()
                for word in GENERIC_STARTER_WORDS:
                    conn.execute(
                        "INSERT OR IGNORE INTO dictionary (word, category, created_at, pinned) VALUES (?, 'manual', ?, ?)",
                        (word, now, int(word in STARTER_PINNED)),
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
        """Full recalculation from all completed transcriptions (useful after purge or manual fix).

        Counts every finished dictation with text — both ``completed`` (LLM-cleaned)
        and ``raw_only`` (local Parakeet / Groq raw, no LLM cleanup) — never
        cancelled/failed/processing. When no rows remain (e.g. after the 48h purge)
        the stored lifetime counters are preserved instead of being zeroed.
        """
        with self._lock, self._connect() as conn:
            # Compute word_count from text fields since it's not a stored column
            rows = conn.execute(
                """
                SELECT
                    duration_ms,
                    created_at,
                    COALESCE(NULLIF(clean_text, ''), NULLIF(raw_text, '')) as text_content
                FROM transcriptions
                WHERE status IN ('completed', 'raw_only') AND duration_ms > 0
                  AND (clean_text != '' OR raw_text != '')
                ORDER BY created_at ASC
                """
            ).fetchall()

            if not rows:
                stored = conn.execute(
                    "SELECT total_words, avg_wpm, day_streak, last_dictation_date FROM lifetime_stats WHERE id = 1"
                ).fetchone()
                if stored:
                    return LifetimeStats(
                        int(stored["total_words"]), float(stored["avg_wpm"]),
                        int(stored["day_streak"]), str(stored["last_dictation_date"]),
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
        if category == "auto" and "->" in cleaned:
            heard, _, written = cleaned.partition("->")
            if heard.lower().replace(" ", "") == written.lower().replace(" ", ""):
                return False  # "Large v3 Turbo -> Large V3 Turbo": a case/spacing-only rule teaches nothing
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

    @property
    def notes_path(self) -> Path:
        r"""Human-readable mirror of confirmed words (%APPDATA%\Cadence\dictionary_notes.txt)."""
        return self.db_path.parent / "dictionary_notes.txt"

    def confirm_learned_word(self, word: str, heard: str = "") -> list[str]:
        """Save a user-confirmed word; if corrected from `heard`, also save `heard -> word`."""
        word = " ".join(word.strip().split())
        heard = " ".join(heard.strip().split())
        if len(word) < 2:
            return []
        entries = [word]
        if heard and heard.lower() != word.lower():
            entries.insert(0, f"{heard} -> {word}")
        saved = [e for e in entries if self.add_dictionary_word(e, category="auto")]
        if saved:
            stamp = time.strftime("%Y-%m-%d %H:%M")
            with self.notes_path.open("a", encoding="utf-8") as fh:
                for entry in saved:
                    fh.write(f"{stamp}  {entry}\n")
        return saved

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
                + " ORDER BY pinned DESC, category DESC, usage_count DESC, word ASC",
                tuple(params),
            ).fetchall()
            return [
                DictionaryWord(
                    id=int(r["id"]),
                    word=str(r["word"]),
                    category=str(r["category"]),
                    usage_count=int(r["usage_count"]),
                    created_at=float(r["created_at"]),
                    pinned=bool(r["pinned"]),
                )
                for r in rows
            ]

    def recent_clean_text(self, limit: int = 150) -> str:
        """The user's last dictations as one string (used to rank speech-hint terms)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT clean_text FROM transcriptions WHERE clean_text != '' ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return "\n".join(str(r["clean_text"]) for r in rows)

    def get_dictionary_words_list(self) -> list[str]:
        return [item.word for item in self.list_dictionary()]

    def get_asr_hint_terms(self) -> list[str]:
        """User dictionary first, then built-in Cadence Brain terms (deduplicated).

        Used for the cleanup prompt and the Whisper hint. The built-in list is never
        written to the user's dictionary table.
        """
        seen: set[str] = set()
        out: list[str] = []
        for term in [*self.get_dictionary_words_list(), *starter_terms()]:
            key = term.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(term.strip())
        return out

    def _sync_dictionary_notes(self) -> None:
        """Rewrite the human-readable mirror from the live table (old names disappear)."""
        words = [item.word for item in self.list_dictionary()]
        try:
            self.notes_path.write_text(
                "".join(f"{w}\n" for w in words), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001 - the DB is authoritative; notes are a mirror
            pass

    def update_dictionary_word(self, word_id: int, new_word: str) -> str | None:
        """Rename a dictionary entry. Returns an error string, or None on success.

        Updates the DB row and the ``dictionary_notes.txt`` mirror immediately so
        the cleaner/ASR hints (which read ``list_dictionary``) see the new word.
        """
        cleaned = " ".join((new_word or "").strip().split())
        if "->" in cleaned:
            heard, _, written = cleaned.partition("->")
            heard, written = " ".join(heard.split()), " ".join(written.split())
            if len(heard) < 2 or len(written) < 2:
                return "Use 'heard -> write as' with both sides filled."
            cleaned = f"{heard} -> {written}"
        if not cleaned or len(cleaned) < 2:
            return "Word must be at least 2 characters."
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT word FROM dictionary WHERE id = ?", (int(word_id),)
            ).fetchone()
            if row is None:
                return "That word no longer exists."
            if str(row["word"]) == cleaned:
                return None  # unchanged (a case-only edit like "groq api" -> "Groq API" still saves)
            clash = conn.execute(
                "SELECT id FROM dictionary WHERE word = ? COLLATE NOCASE AND id != ?",
                (cleaned, int(word_id)),
            ).fetchone()
            if clash is not None:
                return "That word is already in your dictionary."
            conn.execute(
                "UPDATE dictionary SET word = ? WHERE id = ?", (cleaned, int(word_id))
            )
        self._sync_dictionary_notes()
        return None

    def delete_dictionary_word(self, word_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM dictionary WHERE id = ?", (word_id,))

    def promote_dictionary_word(self, word_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE dictionary SET category = 'manual' WHERE id = ?", (word_id,))

    def toggle_pin_dictionary_word(self, word_id: int) -> bool:
        """Pin / unpin a word. Pinned words sort to the top and are sent to the speech model first.
        Pinning also keeps an auto-learned word for good. Returns the new pinned state."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT pinned FROM dictionary WHERE id = ?", (word_id,)).fetchone()
            if row is None:
                return False
            now_pinned = not bool(row["pinned"])
            conn.execute(
                "UPDATE dictionary SET pinned = ?, category = CASE WHEN ? THEN 'manual' ELSE category END WHERE id = ?",
                (int(now_pinned), int(now_pinned), word_id),
            )
        return now_pinned

    # ------------------------------------------------------------------
    # Meetings (100% local: rows here, WAV chunks under meetings/<id>/)
    # ------------------------------------------------------------------
    def create_meeting(self, title: str = "", *, folder: str = "", started_at: float | None = None) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO meetings (title, started_at, status, folder) VALUES (?, ?, 'recording', ?)",
                (title.strip(), started_at or time.time(), folder),
            )
            return int(cur.lastrowid)

    def update_meeting(
        self,
        meeting_id: int,
        *,
        title: str | None = None,
        status: str | None = None,
        ended_at: float | None = None,
        duration_sec: int | None = None,
        overview: str | None = None,
        transcript: str | None = None,
        folder: str | None = None,
    ) -> None:
        sets: list[str] = []
        params: list[object] = []
        for col, val in (
            ("title", title), ("status", status), ("ended_at", ended_at),
            ("duration_sec", duration_sec), ("overview", overview),
            ("transcript", transcript), ("folder", folder),
        ):
            if val is not None:
                sets.append(f"{col} = ?")
                params.append(val)
        if not sets:
            return
        params.append(int(meeting_id))
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE meetings SET {', '.join(sets)} WHERE id = ?", tuple(params))

    def list_meetings(self, search: str = "", limit: int = 100) -> list[MeetingEntry]:
        where = " WHERE title LIKE ? COLLATE NOCASE" if search.strip() else ""
        params: tuple = (f"%{search.strip()}%",) if search.strip() else ()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM meetings{where} ORDER BY started_at DESC LIMIT ?",
                (*params, int(limit)),
            ).fetchall()
            return [self._row_to_meeting(r) for r in rows]

    def get_meeting(self, meeting_id: int) -> MeetingEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (int(meeting_id),)).fetchone()
            return self._row_to_meeting(row) if row else None

    def delete_meeting(self, meeting_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM meetings WHERE id = ?", (int(meeting_id),))

    @staticmethod
    def _row_to_meeting(row: sqlite3.Row) -> MeetingEntry:
        return MeetingEntry(
            id=int(row["id"]), title=str(row["title"]), started_at=float(row["started_at"]),
            ended_at=float(row["ended_at"]), duration_sec=int(row["duration_sec"]),
            status=str(row["status"]), overview=str(row["overview"]),
            transcript=str(row["transcript"]), folder=str(row["folder"]),
        )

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
