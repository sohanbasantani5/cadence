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
from cadence.core.database import Database, TranscriptionEntry
from cadence.core.hotkeys import GlobalHotkeyManager
from cadence.core.injector import copy_to_clipboard, inspect_focused_window, paste_text_if_focused
from cadence.core.models import downloaded_models
from cadence.core.transcriber import Transcriber, TranscriberError
from cadence.core.sounds import play_start_listening, play_done_pasted, play_cancel_error

_LOG = get_cadence_logger(__name__)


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

        settings = self.db.get_all_settings()
        dev_raw = settings.get("audio_device_index", "").strip()
        dev_idx = int(dev_raw) if dev_raw.isdigit() else None
        sample_rate = int(settings.get("sample_rate", "16000") or "16000")

        self.recorder = AudioRecorder(
            sample_rate=sample_rate,
            device_index=dev_idx,
            on_levels=on_audio_levels,
            on_chunk=self._on_audio_chunk,
        )
        self.transcriber = Transcriber()
        self.cleaner = TranscriptCleaner()
        # One worker transcribes ~20s slices while the user is still speaking.
        self._chunk_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="CadenceChunk")
        self._chunk_lock = threading.Lock()
        self._chunk_results: dict[int, str] = {}
        self._chunk_futures: list[Future] = []
        self._active_mode = "hold"
        self._active_target_app = ""
        self._started_focus = None

        # Sound cues state
        self._sound_cues_enabled = settings.get("sound_cues", "true").lower() == "true"
        # Pill mode state
        self._pill_mode = settings.get("pill_mode", "dynamic")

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
        # Pre-warm Parakeet v3 in background to eliminate first-dictation lag
        threading.Thread(target=self._warmup_transcriber, daemon=True).start()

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
        threading.Thread(target=self._warmup_transcriber, daemon=True).start()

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
            text = self.transcriber.transcribe_samples(waveform, self.recorder.sample_rate, settings)
        except Exception as exc:
            _LOG.warning("background chunk %s failed: %s", index, exc)
            text = ""
        with self._chunk_lock:
            self._chunk_results[index] = text
        _LOG.info("background chunk %s asr_ms=%.1f", index, (time.perf_counter() - started) * 1000)

    def stop(self) -> None:
        self.hotkeys.stop()
        self.cleaner.close()
        self._chunk_executor.shutdown(wait=False, cancel_futures=True)

    def reload_hotkeys(self) -> None:
        s = self.db.get_all_settings()
        self.hotkeys.update_bindings(
            {
                "hold": s.get("hotkey_hold", "alt+1"),
                "toggle": s.get("hotkey_toggle", "alt+2"),
                "cancel": s.get("hotkey_cancel", "esc"),
                "copy_last": s.get("hotkey_copy_last", "alt+3"),
                "open_app": s.get("hotkey_open_app", "alt+shift+c"),
            }
        )

    def update_pill_mode(self, mode: str) -> None:
        """Update pill mode from settings."""
        self._pill_mode = mode
        if self._on_pill_mode_changed:
            self._on_pill_mode_changed(mode)

    def update_sound_cues(self, enabled: bool) -> None:
        """Update sound cues from settings."""
        self._sound_cues_enabled = enabled
        if self._on_sound_cues_changed:
            self._on_sound_cues_changed(enabled)

    def update_audio_device(self, device_index: int | None) -> None:
        """Update the audio input device index immediately."""
        self.recorder.set_device_index(device_index)

    def start_hold_recording(self) -> None:
        if self.recorder.is_recording:
            return
        self._begin_recording(mode="hold")

    def toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self.stop_and_process()
        else:
            self._begin_recording(mode="toggle")

    def _begin_recording(self, mode: str) -> None:
        if not downloaded_models():
            self.on_pill_state(
                "error", "No model installed", "Download one in Models"
            )
            if self._sound_cues_enabled:
                play_cancel_error()
            return
        with self._chunk_lock:
            self._chunk_results.clear()
            self._chunk_futures.clear()
        self._active_mode = mode
        focus = inspect_focused_window()
        self._started_focus = focus
        self._active_target_app = focus.app_name
        try:
            self.recorder.start()
            label = "Hold · Listening" if mode == "hold" else "Toggle · Listening"
            self.on_pill_state("recording", label, "Esc to cancel")
            # Play start sound cue
            if self._sound_cues_enabled:
                play_start_listening()
        except Exception as exc:
            self.on_pill_state("error", "Microphone unavailable", str(exc)[:60])
            if self._sound_cues_enabled:
                play_cancel_error()

    def cancel_recording(self) -> None:
        """Cancel via Escape — still saves the audio locally so user can 3-dot Retry if accidental."""
        result = self.recorder.stop_and_save()
        if result is not None:
            self.db.create_transcription(
                audio_path=str(result.audio_path),
                duration_ms=result.duration_ms,
                target_app=self._active_target_app,
                mode=self._active_mode,
                status="cancelled",
                error_message="Cancelled via Escape — click Retry to recover transcription.",
            )
            self.on_history_changed()
        self.on_pill_state("notice", "Cancelled", "Saved to Recent for Retry")
        if self._sound_cues_enabled:
            play_cancel_error()

    def stop_and_process(self) -> None:
        result = self.recorder.stop_and_save()
        if result is None:
            self.on_pill_state("hidden", "", "")
            return

        entry_id = self.db.create_transcription(
            audio_path=str(result.audio_path),
            duration_ms=result.duration_ms,
            target_app=self._active_target_app,
            mode=self._active_mode,
            status="processing",
        )
        self.on_history_changed()
        self.on_pill_state("processing", "Transcribing", "Parakeet v3 + Polish")
        threading.Thread(
            target=self._run_pipeline,
            args=(entry_id, result.audio_path, result, True),
            daemon=True,
        ).start()

    def retry_transcription(self, entry_id: int) -> None:
        """Re-run Parakeet v3 + LLM cleanup on an existing saved recording (3-dot Retry)."""
        entry = self.db.get_transcription(entry_id)
        if not entry or not entry.audio_path:
            return
        audio_path = Path(entry.audio_path)
        self.db.update_transcription(entry_id, status="processing", error_message="")
        self.on_history_changed()
        self.on_pill_state("processing", "Retrying", "Recovering audio")
        threading.Thread(
            target=self._run_pipeline,
            args=(entry_id, audio_path, None, False),
            daemon=True,
        ).start()

    @staticmethod
    def _log_timing(asr_ms: float, llm_ms: float, total_start: float) -> None:
        """One canonical latency line per dictation for cadence.log analysis."""
        total_ms = (time.perf_counter() - total_start) * 1000
        _LOG.info(
            "dictation timing: asr_ms=%.1f llm_ms=%.1f total_ms=%.1f",
            asr_ms,
            llm_ms,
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
                    )
                raw_text = join_chunk_transcripts(results, tail_text)
            else:
                # Retry path: only source is the 48h vaulted WAV on disk.
                raw_text = self.transcriber.transcribe(audio_path, settings)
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

        dict_words = self.db.get_dictionary_words_list()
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
        _LOG.info("Groq cleanup_ms=%.1f used_llm=%s", llm_ms, clean_res.used_llm)

        # Auto-learn new proper nouns / technical terms into dictionary
        if (
            clean_res.new_terms
            and settings.get("auto_learn_dictionary", "true").lower() == "true"
        ):
            added = self.db.add_auto_learned_words(clean_res.new_terms)
            if added:
                self.on_dictionary_changed()

        status = "completed" if (clean_res.used_llm or settings.get("llm_enabled", "true").lower() != "true") else "raw_only"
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

        # Update lifetime stats (persists across 48h purge)
        if word_count > 0 and recording_result and recording_result.duration_ms > 0:
            self.db.update_lifetime_stats_on_dictation(
                word_count, recording_result.duration_ms
            )
            self.on_history_changed()  # Refresh to show updated stats

        self.db.purge_expired()
        self.on_history_changed()

        if should_paste:
            restore_cb = settings.get("paste_restore_clipboard", "true").lower() == "true"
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

        self._log_timing(asr_ms, llm_ms, t_total_start)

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