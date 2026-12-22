"""Central application controller coordinating hotkeys, audio, Parakeet v3, LLM cleanup, and UI signals."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from cadence.config import get_cadence_logger
from cadence.core.audio import AudioRecorder, RecordingResult
from cadence.core.cleaner import TranscriptCleaner
from cadence.core.database import (
    Database,
    TranscriptionEntry,
    rank_terms_by_recent_use,
    starter_corrections,
    starter_priority_terms,
)
from cadence.core.hotkeys import GlobalHotkeyManager
from cadence.core.injector import copy_to_clipboard, inspect_focused_window, paste_text_if_focused
from cadence.core.models import downloaded_models
from cadence.core.transcriber import (
    quietest_cut,  # re-exported: tests and callers import it from here
    romanize_devanagari,
    strip_nonspeech,
    Transcriber,
    TranscriberError,
    active_engine_label,
    build_whisper_prompt,
    drop_quiet_hallucination,
    effective_asr_provider,
    waveform_is_quiet,
)
from cadence.core.sounds import play_start_listening, play_done_pasted, play_cancel_error

_LOG = get_cadence_logger(__name__)

# Live Preview: re-transcribe the rolling window every ~1.3 s on local Parakeet.
PREVIEW_INTERVAL = 1.3
# Audio older than this is "committed" at a pause so each pass stays short and fast.
PREVIEW_COMMIT_AFTER = 8.0
PREVIEW_COMMIT_MIN = 5.0
PREVIEW_NO_MODEL = "Live preview needs a local model (download one in Models)."
PREVIEW_LOADING = "Loading local model for live preview…"


def join_chunk_transcripts(chunks: dict[int, str], tail: str = "") -> str:
    """Join background chunk results in chronological order, then the final tail."""
    parts = [chunks[i].strip() for i in sorted(chunks) if chunks.get(i, "").strip()]
    if tail.strip():
        parts.append(tail.strip())
    return " ".join(parts)


class CadenceController:
    """Connects all core engines and emits UI callbacks cleanly."""

    def __init__(
        self,
        db: Database,
        *,
        on_pill_state: Callable[[str, str, str], None],  # (state, title, subtitle)
        on_audio_levels: Callable[[list[float]], None],
        on_history_changed: Callable[[], None],
        on_dictionary_changed: Callable[[], None],
        on_open_window: Callable[[], None],
        on_pill_mode_changed: Callable[[str], None] | None = None,
        on_sound_cues_changed: Callable[[bool], None] | None = None,
        on_engine_ready: Callable[[], None] | None = None,
        on_toast: Callable[[str], None] | None = None,
        on_word_suggestions: Callable[[list[dict[str, str]]], None] | None = None,
        on_preview_text: Callable[[str], None] | None = None,
        on_engine_changed: Callable[[str], None] | None = None,
        on_pill_reset: Callable[[], None] | None = None,
        on_pill_edge: Callable[[str], None] | None = None,
    ) -> None:
        self.db = db
        self.on_pill_state = on_pill_state
        self.on_history_changed = on_history_changed
        self.on_dictionary_changed = on_dictionary_changed
        self.on_open_window = on_open_window
        self._on_pill_mode_changed = on_pill_mode_changed
        self._on_sound_cues_changed = on_sound_cues_changed
        self._on_engine_ready = on_engine_ready
        self._on_toast = on_toast
        self._mic_fallback_told = False
        self._on_word_suggestions = on_word_suggestions
        self._on_preview_text = on_preview_text
        self._on_engine_changed = on_engine_changed
        self._on_pill_reset = on_pill_reset
        self._on_pill_edge = on_pill_edge
        # Words the user answered "No/Skip" to — never asked again this session.
        self._skipped_terms: set[str] = set()
        self._preview_stop = threading.Event()
        self._preview_stop.set()

        settings = self.db.get_all_settings()
        dev_raw = settings.get("audio_device_index", "").strip()
        dev_idx = int(dev_raw) if dev_raw.isdigit() else None

        # Capture rate is chosen per device; the pipeline itself is always 16 kHz.
        self.recorder = AudioRecorder(
            device_index=dev_idx,
            device_name=settings.get("audio_device_name", ""),
            on_levels=on_audio_levels,
            on_chunk=self._on_audio_chunk,
        )
        self.transcriber = Transcriber()
        self.cleaner = TranscriptCleaner()
        # One worker transcribes ~20s slices while the user is still speaking.
        self._chunk_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="CadenceChunk")
        self._chunk_lock = threading.Lock()
        self._ranked_terms: list[str] = []
        self._ranked_terms_at = 0.0
        self._chunk_results: dict[int, str] = {}
        self._chunk_futures: list[Future] = []
        self._active_mode = "hold"
        self._active_target_app = ""
        self._started_focus = None
        self._focus_ready = threading.Event()
        self._focus_ready.set()

        # Sound cues state
        self._sound_cues_enabled = settings.get("sound_cues", "true").lower() == "true"
        # Pill mode state
        self._pill_mode = "live_preview" if settings.get("pill_mode") == "live_preview" else "dynamic"

        self.hotkeys = GlobalHotkeyManager(
            on_hold_start=self.start_hold_recording,
            on_hold_stop=self.stop_and_process,
            on_toggle=self.toggle_recording,
            on_cancel=self.cancel_recording,
            on_copy_last=self.copy_last_transcription,
            on_open_app=self.on_open_window,
            is_recording_fn=lambda: self.recorder.is_recording,
        )
        self.reload_hotkeys()

    def start(self) -> None:
        self.db.purge_expired()
        self.hotkeys.start()
        # Recalculate lifetime stats in case of manual cleanup
        self.db.recalculate_lifetime_stats()
        # Resolve + validate the microphone now so the first hotkey press opens instantly.
        threading.Thread(target=self.recorder.prepare, name="CadenceMicPrepare", daemon=True).start()
        # Lazy engine: only warm local Parakeet (background thread) when it will be used.
        if self._needs_local_model(self.db.get_all_settings()):
            threading.Thread(target=self._warmup_transcriber, daemon=True).start()
        elif self._on_engine_ready:
            self._on_engine_ready()

    def _needs_local_model(self, settings: dict[str, str]) -> bool:
        """Local Parakeet is needed up front for Local mode or the Live Preview strip.

        With a Groq key it is otherwise loaded lazily, only if Whisper falls back.
        """
        return effective_asr_provider(settings) == "local" or self._pill_mode == "live_preview"

    def engine_label(self) -> str:
        """What will transcribe the next dictation, e.g. "Groq Whisper (Cloud) · whisper-large-v3-turbo"."""
        return active_engine_label(self.db.get_all_settings())

    def _warmup_transcriber(self) -> None:
        try:
            settings = self.db.get_all_settings()
            self.transcriber.warmup(settings)
        except Exception:
            pass  # Warmup is best-effort; first real request will lazy-load if it fails
        finally:
            if self._on_engine_ready:
                try:
                    self._on_engine_ready()
                except Exception:
                    pass

    def warmup_engine(self, *, force: bool = False) -> None:
        """Warm (or re-warm after a new model download) on a background thread."""
        if force:
            self.transcriber.reset()
        if self._needs_local_model(self.db.get_all_settings()):
            threading.Thread(target=self._warmup_transcriber, daemon=True).start()
        elif self._on_engine_ready:
            self._on_engine_ready()

    def _on_audio_chunk(self, samples: np.ndarray, index: int) -> None:
        """Queue a completed speech slice for GPU transcription off the audio thread."""
        future = self._chunk_executor.submit(self._transcribe_chunk, samples.copy(), index)
        with self._chunk_lock:
            self._chunk_futures.append(future)

    def _transcribe_chunk(self, samples: np.ndarray, index: int) -> None:
        started = time.perf_counter()
        settings = self.db.get_all_settings()
        try:
            waveform = samples.astype(np.float32) / 32768.0
            text = self.transcriber.transcribe_samples(
                waveform, self.recorder.sample_rate, settings, prompt=self._asr_prompt()
            )
        except Exception as exc:
            _LOG.warning("background chunk %s failed: %s", index, exc)
            text = ""
        with self._chunk_lock:
            self._chunk_results[index] = text
        _LOG.info("background chunk %s asr_ms=%.1f", index, (time.perf_counter() - started) * 1000)

    def stop(self) -> None:
        """App quit: stop hotkeys, the mic stream and workers before Python exits."""
        self._preview_stop.set()
        self.hotkeys.stop()
        self.recorder.close()  # an open PortAudio stream at exit crashes sounddevice's atexit hook
        self.cleaner.close()
        self._chunk_executor.shutdown(wait=False, cancel_futures=True)

    def set_hotkeys_suspended(self, suspended: bool) -> None:
        """Pause global dispatch while a shortcut recorder captures keys."""
        self.hotkeys.set_suspended(suspended)

    def reload_hotkeys(self) -> None:
        s = self.db.get_all_settings()
        self.hotkeys.update_bindings(
            {
                "hold": s.get("hotkey_hold", "ctrl+shift+space"),
                "toggle": s.get("hotkey_toggle", "ctrl+2"),
                "cancel": s.get("hotkey_cancel", "esc"),
                "copy_last": s.get("hotkey_copy_last", "ctrl+shift+f9"),
                "open_app": s.get("hotkey_open_app", "ctrl+shift+f10"),
            }
        )

    def update_pill_mode(self, mode: str) -> None:
        """Pill mode: "dynamic" (Wave Only) or "live_preview" (Wave + Live Preview)."""
        mode = "live_preview" if mode == "live_preview" else "dynamic"
        self._pill_mode = mode
        self.db.set_setting("pill_mode", mode)
        if self._on_pill_mode_changed:
            self._on_pill_mode_changed(mode)
        if mode == "live_preview" and not self.transcriber.model_loaded:
            self.warmup_engine()  # the preview strip runs on local Parakeet

    def update_sound_cues(self, enabled: bool) -> None:
        """Update sound cues from settings."""
        self._sound_cues_enabled = enabled
        if self._on_sound_cues_changed:
            self._on_sound_cues_changed(enabled)

    def save_pill_position(self, offset: tuple[int, int]) -> None:
        """Persist the dragged pill spot (screen-relative, so it survives resolution changes)."""
        self.db.set_setting("pill_position", f"{int(offset[0])},{int(offset[1])}")

    def load_pill_position(self) -> tuple[int, int] | None:
        raw = self.db.get_setting("pill_position", "").strip()
        try:
            x, y = (int(v) for v in raw.split(","))
            return (x, y)
        except ValueError:
            return None

    def reset_pill_position(self) -> None:
        self.db.set_setting("pill_position", "bottom")
        if self._on_pill_reset:
            self._on_pill_reset()

    def load_pill_edge(self) -> str:
        raw = self.db.get_setting("pill_position", "").strip().lower()
        return raw if raw in ("bottom", "top", "left", "right") else "bottom"

    def move_pill_to_edge(self, edge: str) -> None:
        """Persist the named dock edge and move the live pill there immediately."""
        edge = str(edge).lower()
        if edge not in ("bottom", "top", "left", "right"):
            edge = "bottom"
        self.db.set_setting("pill_position", edge)
        if self._on_pill_edge is not None:
            self._on_pill_edge(edge)
        elif edge == "bottom" and self._on_pill_reset is not None:
            self._on_pill_reset()

    def update_audio_device(self, device_index: int | None, device_name: str | None = None) -> None:
        """Switch microphones now (an active recording continues on the new mic)."""
        self.recorder.set_device_index(device_index, device_name)

    def start_hold_recording(self) -> None:
        if self.recorder.is_recording:
            return
        self._begin_recording(mode="hold")

    def toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self.stop_and_process()
        else:
            self._begin_recording(mode="toggle")

    def _capture_focus(self, ready: threading.Event) -> None:
        """Remember which app had focus when dictation started (UI Automation can be slow)."""
        try:
            focus = inspect_focused_window()
            self._started_focus = focus
            self._active_target_app = focus.app_name
        except Exception:  # noqa: BLE001 - paste still falls back to a live inspection
            _LOG.exception("focus capture failed")
        finally:
            ready.set()

    def _begin_recording(self, mode: str) -> None:
        """Start dictation with the least possible delay before the first syllable is captured.

        Order matters: (1) show the pill, (2) kick off focus capture in parallel, (3) open the
        pre-validated mic stream. The mic's device index and native rate are cached
        (``recorder.prepare``), so no ``sounddevice.query_devices()`` call happens here.
        """
        if effective_asr_provider(self.db.get_all_settings()) == "local" and not downloaded_models():
            self.on_pill_state("error", "No model installed", "Download one in Models")
            if self._sound_cues_enabled:
                play_cancel_error()
            return
        label = "Hold · Listening" if mode == "hold" else "Toggle · Listening"
        self.on_pill_state("recording", label, "Esc to cancel")  # queued to the UI thread: instant
        with self._chunk_lock:
            self._chunk_results.clear()
            self._chunk_futures.clear()
        self._active_mode = mode
        self._started_focus = None
        self._active_target_app = ""
        self._focus_ready = threading.Event()
        threading.Thread(target=self._capture_focus, args=(self._focus_ready,), name="CadenceFocus", daemon=True).start()
        try:
            self.recorder.start()
        except Exception as exc:  # noqa: BLE001
            self.on_pill_state("error", "Microphone unavailable", str(exc)[:60])
            if self._sound_cues_enabled:
                play_cancel_error()
            return
        if self.recorder.used_fallback and not self._mic_fallback_told:
            self._mic_fallback_told = True
            self.db.set_setting("audio_device_index", "")
            self.db.set_setting("audio_device_name", "System Default (Auto-Follow)")
            self.on_pill_state("recording", label, "Chosen mic not found · using default")
            if self._on_toast is not None:
                try:
                    self._on_toast("Chosen microphone unavailable — using system default")
                except Exception:  # noqa: BLE001 - toast must never break recording
                    pass
        self._start_live_preview()
        if self._sound_cues_enabled:
            play_start_listening()

    def cancel_recording(self) -> None:
        """Cancel via Escape — still saves the audio locally so user can 3-dot Retry if accidental."""
        self._preview_stop.set()
        result = self.recorder.stop_and_save()
        self._focus_ready.wait(0.5)
        if result is not None:
            self._undo_entry_id = self.db.create_transcription(
                audio_path=str(result.audio_path),
                duration_ms=result.duration_ms,
                target_app=self._active_target_app,
                mode=self._active_mode,
                status="cancelled",
                error_message="Cancelled via Escape — click Retry to recover transcription.",
            )
            self.on_history_changed()
        else:
            self._undo_entry_id = None
        self.on_pill_state("cancelled", "Transcript cancelled", "")
        if self._sound_cues_enabled:
            play_cancel_error()

    def stop_and_process(self) -> None:
        self._preview_stop.set()
        result = self.recorder.stop_and_save()
        if result is None:
            self.on_pill_state("hidden", "", "")
            return
        self._focus_ready.wait(0.5)

        entry_id = self.db.create_transcription(
            audio_path=str(result.audio_path),
            duration_ms=result.duration_ms,
            target_app=self._active_target_app,
            mode=self._active_mode,
            status="processing",
        )
        self.on_history_changed()
        self.on_pill_state("processing", "Transcribing", self.engine_label().split(" · ")[0])
        threading.Thread(
            target=self._run_pipeline,
            args=(entry_id, result.audio_path, result, True),
            daemon=True,
        ).start()

    def undo_cancel(self) -> None:
        entry_id = getattr(self, "_undo_entry_id", None)
        self._undo_entry_id = None
        if not entry_id:
            self._toast_recovery_failed()
            return
        self.retry_transcription(entry_id, paste=True)

    def retry_transcription(self, entry_id: int, *, paste: bool = False) -> None:
        """Re-run transcription on a saved cancelled or failed recording."""
        entry = self.db.get_transcription(entry_id)
        audio_path = Path(entry.audio_path) if entry and entry.audio_path else None
        if audio_path is None or not audio_path.is_file() or audio_path.stat().st_size <= 44:
            self._toast_recovery_failed()
            return
        self.db.update_transcription(entry_id, status="processing", error_message="")
        self.on_history_changed()
        self.on_pill_state("processing", "Retrying", "Recovering audio")
        threading.Thread(
            target=self._run_pipeline,
            args=(entry_id, audio_path, None, paste),
            daemon=True,
        ).start()

    def _toast_recovery_failed(self) -> None:
        if self._on_toast:
            self._on_toast("Recovery couldn't be completed. Please start a new transcription.")

    @staticmethod
    def _log_timing(asr_ms: float, cleanup_ms: float, total_start: float, inject_ms: float = 0.0) -> None:
        """One canonical latency line per dictation for cadence.log analysis."""
        total_ms = (time.perf_counter() - total_start) * 1000
        _LOG.info(
            "dictation timing: asr_ms=%.1f cleanup_ms=%.1f inject_ms=%.1f total_ms=%.1f",
            asr_ms,
            cleanup_ms,
            inject_ms,
            total_ms,
        )

    def _run_pipeline(
        self,
        entry_id: int,
        audio_path: Path,
        recording_result: RecordingResult | None,
        should_paste: bool,
    ) -> None:
        settings = self.db.get_all_settings()
        t_total_start = time.perf_counter()
        asr_ms = 0.0
        try:
            t_asr = time.perf_counter()
            if recording_result is not None and recording_result.samples is not None:
                # Background chunks were transcribed while the user spoke;
                # wait for the last in-flight slice and join it with the tail.
                with self._chunk_lock:
                    futures = list(self._chunk_futures)
                for future in futures:
                    try:
                        future.result()
                    except Exception:
                        pass
                with self._chunk_lock:
                    results = dict(self._chunk_results)
                samples = recording_result.samples
                cutoff = min(recording_result.chunk_cutoff_samples, samples.size)
                tail = samples[cutoff:]
                tail_text = ""
                if tail.size >= 800:  # ~50ms — skip trailing silence
                    tail_text = self.transcriber.transcribe_samples(
                        tail.astype(np.float32) / 32768.0,
                        self.recorder.sample_rate,
                        settings,
                        prompt=self._asr_prompt(),
                    )
                raw_text = join_chunk_transcripts(results, tail_text)
            else:
                # Retry path: only source is the 48h vaulted WAV on disk.
                raw_text = self.transcriber.transcribe(audio_path, settings, prompt=self._asr_prompt())
            asr_ms = (time.perf_counter() - t_asr) * 1000
        except TranscriberError as exc:
            self._log_timing(asr_ms, 0.0, t_total_start)
            self.db.update_transcription(entry_id, status="failed", error_message=str(exc))
            self.on_history_changed()
            self.on_pill_state("error", "Transcription failed", "Saved for Retry in Cadence")
            if self._sound_cues_enabled:
                play_cancel_error()
            return
        except Exception as exc:  # noqa: BLE001 - keep the pipeline thread alive
            _LOG.exception("unexpected ASR failure")
            self._log_timing(asr_ms, 0.0, t_total_start)
            self.db.update_transcription(entry_id, status="failed", error_message=str(exc))
            self.on_history_changed()
            self.on_pill_state("error", "Transcription failed", "Saved for Retry in Cadence")
            if self._sound_cues_enabled:
                play_cancel_error()
            return

        if not raw_text:
            self._log_timing(asr_ms, 0.0, t_total_start)
            self.db.update_transcription(
                entry_id,
                status="failed",
                error_message="No speech detected in audio.",
            )
            self.on_history_changed()
            self.on_pill_state("notice", "No speech detected", "Saved in Recent")
            if self._sound_cues_enabled:
                play_cancel_error()
            return

        # User dictionary first, then built-in Cadence Brain terms (cleanup + Whisper hints).
        dict_words = self.db.get_asr_hint_terms()
        entry = self.db.get_transcription(entry_id)
        target_app = entry.target_app if entry else ""

        t_llm = time.perf_counter()
        clean_res = self.cleaner.clean(
            raw_text,
            dictionary_words=dict_words,
            target_app=target_app,
            settings=settings,
        )
        llm_ms = (time.perf_counter() - t_llm) * 1000
        _LOG.info("cleanup_ms=%.1f used_llm=%s provider=%s", llm_ms, clean_res.used_llm, clean_res.provider)
        # Learn new proper nouns / technical terms — ask first unless the user opted out.
        suggestions: list[dict[str, str]] = []
        if settings.get("auto_learn_dictionary", "true").lower() == "true":
            if settings.get("ask_before_saving_words", "true").lower() == "true":
                suggestions = self.pending_word_suggestions(
                    clean_res.new_terms, clean_res.uncertain_terms, dict_words
                )
            elif clean_res.new_terms and self.db.add_auto_learned_words(clean_res.new_terms):
                self.on_dictionary_changed()

        status = "completed" if (clean_res.used_llm or settings.get("cleanup_level", "light") != "none") else "raw_only"
        final_text = clean_res.cleaned_text or raw_text
        word_count = len(final_text.split()) if final_text else 0

        # Update transcription
        self.db.update_transcription(
            entry_id,
            status=status,
            raw_text=raw_text,
            clean_text=clean_res.cleaned_text,
            error_message=clean_res.error,
        )

        # Update lifetime stats (persists across 48h purge) for both fresh
        # dictations and first-time retries — never double-count a re-retry.
        duration_ms = 0
        if recording_result is not None:
            duration_ms = recording_result.duration_ms
        elif entry is not None and entry.status not in ("completed", "raw_only"):
            duration_ms = entry.duration_ms
        if word_count > 0 and duration_ms > 0:
            self.db.update_lifetime_stats_on_dictation(word_count, duration_ms)
            self.on_history_changed()  # Refresh feed + live stats cards

        self.db.purge_expired()
        self.on_history_changed()

        t_inject = time.perf_counter()
        if should_paste:
            restore_cb = settings.get("paste_restore_clipboard", "true").lower() == "true"
            self._focus_ready.wait(1.0)  # normally long done; only matters for very short taps
            focus_info = paste_text_if_focused(final_text, restore_clipboard=restore_cb, started_focus=self._started_focus)
            if focus_info.can_paste:
                self.on_pill_state("done", "Pasted", f"{word_count} words")
                if self._sound_cues_enabled:
                    play_done_pasted()
            else:
                self.on_pill_state("notice", "No text box focused", "Saved to Cadence · Ready to copy")
                if self._sound_cues_enabled:
                    play_cancel_error()
        else:
            copy_to_clipboard(final_text)
            if self._on_toast:
                self._on_toast("Copied to clipboard")
            self.on_pill_state("done", "Recovered & Copied", f"{word_count} words")
            if self._sound_cues_enabled:
                play_done_pasted()
        inject_ms = (time.perf_counter() - t_inject) * 1000

        self._log_timing(asr_ms, llm_ms, t_total_start, inject_ms)
        if self._on_engine_changed and self.transcriber.last_engine:
            # The engine that really ran (e.g. "Local Parakeet (CPU) (fallback)" on a 429).
            self._on_engine_changed(self.transcriber.last_engine)
        # Shown only after the paste so the card never interrupts dictation.
        if suggestions and self._on_word_suggestions:
            self._on_word_suggestions(suggestions)

    # ------------------------------------------------------------------
    # Ask-before-saving word learning
    # ------------------------------------------------------------------
    def pending_word_suggestions(
        self,
        new_terms: list[str],
        uncertain_terms: list[dict[str, str]],
        dictionary_words: list[str],
    ) -> list[dict[str, str]]:
        """Suggestions not already in the dictionary and not skipped this session."""
        seen = {w.strip().lower() for entry in dictionary_words for w in (entry, *entry.split("->"))}
        seen |= self._skipped_terms
        out: list[dict[str, str]] = []
        for word in new_terms:
            if word.lower() not in seen:
                seen.add(word.lower())
                out.append({"kind": "new", "heard": word, "guess": word})
        for item in uncertain_terms:
            heard = item.get("heard", "")
            if heard and heard.lower() not in seen:
                seen.add(heard.lower())
                out.append({"kind": "uncertain", "heard": heard, "guess": item.get("guess", "")})
        return out

    def accept_word(self, heard: str, word: str) -> list[str]:
        """Yes/Save: store `word` (plus `heard -> word` when corrected) and refresh the UI."""
        saved = self.db.confirm_learned_word(word, heard=heard)
        self._skipped_terms.update(t.lower() for t in (heard, word) if t)
        if saved:
            self.on_dictionary_changed()
        return saved

    def skip_word(self, heard: str) -> None:
        """No/Skip: don't save, and don't ask about this word again this session."""
        if heard:
            self._skipped_terms.add(heard.strip().lower())

    def _asr_prompt(self) -> str:
        """Hinglish + dictionary hint for cloud Whisper (ignored by local Parakeet)."""
        english_only = self.db.get_setting("asr_language", "auto") == "en"
        now = time.monotonic()
        if now - self._ranked_terms_at > 120 or not self._ranked_terms:  # re-rank every 2 minutes at most
            self._ranked_terms = rank_terms_by_recent_use(starter_priority_terms(), self.db.recent_clean_text())
            self._ranked_terms_at = now
        return build_whisper_prompt(self.db.get_dictionary_words_list(), self._ranked_terms, english_only)

    # ------------------------------------------------------------------
    # Live Preview pill
    # ------------------------------------------------------------------
    def _start_live_preview(self) -> None:
        self._preview_stop.set()  # end any previous preview loop
        if self._pill_mode != "live_preview" or self._on_preview_text is None:
            return
        stop = threading.Event()
        self._preview_stop = stop
        threading.Thread(target=self._run_live_preview, args=(stop,), name="CadencePreview", daemon=True).start()

    def _emit_preview(self, text: str, hint: bool = False) -> None:
        try:
            self._on_preview_text(text, hint)
        except TypeError:  # older single-argument callbacks
            self._on_preview_text(text)

    def _run_live_preview(self, stop: threading.Event) -> None:
        """Stream a live transcript into the pill while the user speaks.

        Every PREVIEW_INTERVAL s the uncommitted audio (since the last pause-aligned commit)
        is re-transcribed on local CPU Parakeet in this worker thread, so capture is never
        blocked. Past PREVIEW_COMMIT_AFTER s, audio up to the quietest gap is committed and
        its text frozen, keeping each pass short. Local only: a cloud call every 1.3 s
        would exhaust Groq's rate limit. The final paste still uses the normal engine.
        """
        settings = dict(self.db.get_all_settings(), asr_provider="parakeet_onnx")
        if not settings.get("parakeet_model_dir", "").strip() or not downloaded_models():
            self._emit_preview(PREVIEW_NO_MODEL, True)
            return
        if not self.transcriber.model_loaded:
            self._emit_preview(PREVIEW_LOADING, True)
        rate = self.recorder.sample_rate
        committed, commit_at, last = "", 0, ""
        wait = PREVIEW_INTERVAL
        while not stop.wait(wait) and self.recorder.is_recording:
            started = time.perf_counter()
            audio, _ = self.recorder.samples_since(0)
            window = audio[commit_at:]
            if window.size < rate * 0.4:
                continue
            try:
                if window.size > rate * PREVIEW_COMMIT_AFTER:
                    cut = quietest_cut(window, rate, PREVIEW_COMMIT_MIN, PREVIEW_COMMIT_AFTER)
                    piece = self.transcriber.transcribe_samples(window[:cut].astype(np.float32) / 32768.0, rate, settings)
                    committed = f"{committed} {piece}".strip()
                    commit_at += cut
                    window = audio[commit_at:]
                live = ""
                if window.size >= rate * 0.4 and not waveform_is_quiet(window, rate):
                    live = self.transcriber.transcribe_samples(window.astype(np.float32) / 32768.0, rate, settings)
                    live = drop_quiet_hallucination(live, quiet=waveform_is_quiet(window, rate))
            except Exception as exc:  # noqa: BLE001 - preview is best effort
                _LOG.warning("live preview pass failed: %s", exc)
                continue
            # A slow model (Whisper on CPU, 3-6 s a pass) must not queue passes back to back.
            wait = max(PREVIEW_INTERVAL, time.perf_counter() - started)
            text = strip_nonspeech(romanize_devanagari(f"{committed} {live}".strip()))
            if text and text != last and not stop.is_set():
                last = text
                self._emit_preview(text)

    def copy_last_transcription(self) -> TranscriptionEntry | None:
        entry = self.db.get_latest_transcription()
        if entry and entry.display_text:
            copy_to_clipboard(entry.display_text)
            # Global shortcut feedback is the floating pill ONLY — the
            # in-window "Copied to clipboard" toast is reserved for explicit
            # Copy actions inside the main window.
            self.on_pill_state("done", f"Copied last transcript · {entry.word_count} words", "")
            if self._sound_cues_enabled:
                play_done_pasted()
            return entry
        self.on_pill_state("notice", "No recent transcript", "Nothing to copy yet")
        return None