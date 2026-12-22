"""Pluggable ASR: local CPU Parakeet TDT 0.6B v3 (default) or Groq Whisper for Hinglish."""

from __future__ import annotations

import threading
import time
import os
import re
import tempfile
import wave
from pathlib import Path
from typing import Any, Iterable

import httpx
import numpy as np
from cadence.config import get_cadence_logger
from cadence.core.dsp import MIN_CLIP_SECONDS, TARGET_RATE, pad_for_local, preprocess_for_asr, resample
from cadence.core.hardware import record_execution_providers

_LOG = get_cadence_logger(__name__)

# Groq Whisper models offered in Settings -> Engine & AI.
# large-v3 (32 decoder layers) is the default: clearly better on slow speech, Indian English and
# Hinglish, and still sub-second on Groq. turbo stays selectable for the lowest latency.
WHISPER_MODELS = ("whisper-large-v3", "whisper-large-v3-turbo")

# Roman-Hinglish + tech vocabulary that nudges Whisper toward Latin-script
# Hinglish and correct domain spellings. Whisper only reads ~224 prompt tokens.
_WHISPER_BASE_HINT = (
    "Natural English and Roman Hinglish, never Devanagari: aaj main kaam nahi karunga, "
    "theek hai, chalte hai, haan, nahi, bhai, matlab, kya, kaise. "
    "Jahan tak mujhe pata hai. huggingface.co, github.com, npm run dev, Udyam, Muse AI."
)
WHISPER_PROMPT_MAX = 480

# Whisper's known silence-outro hallucinations (trained on subtitled video). Dropped only
# when they make up the whole transcript or sit at the tail of a low-energy stretch.
PHANTOM_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "transcribed by",
    "amara.org",
    "mbc news",
)
QUIET_HALLUCINATIONS = ("mm-hmm", "mm hmm", "mhm", "uh-huh", "uh huh", "okay", "ok", "thank you")
NO_SPEECH_MAX = 0.65  # segments above this are silence Whisper invented
AVG_LOGPROB_MIN = -1.0  # segments below this are low-confidence guesses


_SOUND_WORDS = (
    r"laugh(?:s|ing|ter)?|cough(?:s|ing)?|sigh(?:s|ing)?|sneez(?:e|es|ing)|clears? throat|"
    r"music|applause|silence|blank[_ ]audio|inaudible|noise|background noise|breath(?:ing|es)?|"
    r"chuckles?|giggles?|sniff(?:s|ing)?|static|beep(?:s|ing)?|crosstalk|no audio|silent"
)
# "*laughter*", "[Music]", "(coughs)", "[BLANK_AUDIO]": Whisper's sound captions, never dictated text.
_SOUND_TAG = re.compile(rf"[\*\[\(]\s*(?:{_SOUND_WORDS})\s*[\*\]\)]", re.IGNORECASE)
# Whole outro sentences Whisper copies from YouTube subtitles. Matched as a complete sentence only,
# so real speech that contains "video" or "subscribe" is never touched.
_OUTRO_SENTENCE = re.compile(
    r"^(?:(?:if you (?:liked|like|enjoyed) (?:this|the) video,? )?(?:please )?(?:don't forget to )?"
    r"(?:like,? (?:and|&) )?subscribe(?: to (?:my|our|the) channel)?(?: for more(?: videos)?)?"
    r"|thanks? (?:you )?(?:so much )?for watching(?: (?:this|the) video)?"
    r"|see you (?:in the )?next (?:video|time)|subtitles? by .*|captions? by .*)[.!]?$",
    re.IGNORECASE,
)


def strip_nonspeech(text: str) -> str:
    """Drop Whisper's sound captions and whole YouTube-outro sentences, wherever they appear."""
    text = _SOUND_TAG.sub(" ", text)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if s.strip() and not _OUTRO_SENTENCE.match(s.strip())]
    text = " ".join(kept)
    text = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text))
    return re.sub(r"^[\s,.;:!?-]+", "", text).strip()


def strip_phantom_phrases(text: str, *, tail_only_quiet: bool = False) -> str:
    """Remove known outro hallucinations.

    A phrase is removed only when it is the entire transcript, or (tail_only_quiet=True) the last
    sentence of a quiet clip. Real speech that merely contains the words is left alone.
    """
    cleaned = text.strip()
    body = cleaned.rstrip(" .!?")
    lower = body.lower()
    for phrase in PHANTOM_PHRASES:
        if lower == phrase:
            return ""
        if tail_only_quiet and lower.endswith(phrase):
            return body[: len(body) - len(phrase)].rstrip(" ,.;")
    return cleaned


# Whisper invents fluent text from silence ("In this video, I will show you how to install a new web
# browser..."). Room noise is never perfectly silent (clicks, breaths reach -40 dBFS), so "no loud
# sound" is the wrong test; "almost no frames at speech level" is the right one. Measured on the
# cleaned audio (soft voices are already boosted there): real speech has well over 20% of its 20 ms
# frames above SPEECH_DBFS, a silent stretch with a few clicks has under 1%.
SPEECH_DBFS = -38.0
RAW_SPEECH_DBFS = -50.0  # raw (un-boosted) audio, judged before preprocess_for_asr; soft voices stay above it
MIN_SPEECH_FRACTION = 0.04  # lifts room noise to speech level, so a silent slice must be judged raw
COMPRESSION_MAX = 2.4  # Whisper's own threshold: higher means a repetition loop, not speech
_HINT_WORD = re.compile(r"[a-z0-9][a-z0-9.+#-]*")


def is_hint_echo(text: str, prompt: str) -> bool:
    """True when a segment is mostly words copied from the Whisper hint.

    On background noise Whisper "reads back" its prompt ("npm install, node, cargo, cd, ls, git").
    Real speech that mentions a few terms has plenty of other words, so it stays.
    """
    if not prompt:
        return False
    words = _HINT_WORD.findall(text.lower())
    # Noise read-back is a LIST of terms ("npm install, node, cargo, cd, ls, git, load, ..."). A short
    # phrase the user really said ("Large V3 Turbo", "Groq API key") is fewer than 8 words even when
    # every word is a known term, so it is never treated as an echo.
    if len(words) < 8:
        return False
    hint = set(_HINT_WORD.findall(prompt.lower()))
    return sum(w in hint for w in words) / len(words) >= 0.7  # real speech has far more own words


def is_word_loop(text: str) -> bool:
    """True for noise loops like "git, load, git, load, git, load": few distinct words, many repeats."""
    words = _HINT_WORD.findall(text.lower())
    return len(words) >= 8 and len(set(words)) / len(words) < 0.45  # natural speech is ~0.7+


def speech_fraction(samples, sample_rate: int, floor_dbfs: float = SPEECH_DBFS) -> float:
    """Share of 20 ms frames whose level is at speech level (``floor_dbfs``)."""
    x = np.asarray(samples, dtype=np.float32).flatten()
    if x.size and np.max(np.abs(x)) > 1.5:  # int16
        x = x / 32768.0
    frame = max(1, int(sample_rate * 0.02))
    count = x.size // frame
    if count == 0:
        return 1.0  # too short to judge: never drop
    rms = np.sqrt(np.mean(x[: count * frame].reshape(count, frame) ** 2, axis=1) + 1e-12)
    return float(np.mean(20 * np.log10(rms) >= floor_dbfs))


def quiet_span_checker(path: Path):
    """Return f(start_s, end_s) -> True when that stretch of the WAV holds no speech energy."""
    try:
        with wave.open(str(path), "rb") as wf:
            rate, frames = wf.getframerate(), wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16)
    except Exception:  # noqa: BLE001 - unknown audio: never drop anything
        return lambda start, end: False

    def quiet(start: float, end: float) -> bool:
        span = pcm[int(max(0.0, start) * rate):int(end * rate)]
        return span.size > 0 and speech_fraction(span, rate) < MIN_SPEECH_FRACTION

    return quiet


def text_from_verbose(payload: dict, prompt: str = "", is_quiet=None) -> str:
    """Join kept segments of a verbose_json response.

    Drops no-speech, low-confidence, repetition-loop (high compression) and hint-echo segments.
    Falls back to the plain ``text`` field when the response has no segment scores.
    """
    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        text = str(payload.get("text", "")).strip()
        return "" if is_hint_echo(text, prompt) or is_word_loop(text) else text
    kept: list[str] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        if float(seg.get("no_speech_prob", 0.0) or 0.0) > NO_SPEECH_MAX:
            continue
        if float(seg.get("avg_logprob", 0.0) or 0.0) < AVG_LOGPROB_MIN:
            continue
        if float(seg.get("compression_ratio", 0.0) or 0.0) > COMPRESSION_MAX:
            continue
        if is_quiet is not None and is_quiet(float(seg.get("start", 0.0) or 0.0), float(seg.get("end", 0.0) or 0.0)):
            continue  # invented text over silence
        text = str(seg.get("text", "")).strip()
        if is_hint_echo(text, prompt) or is_word_loop(text):
            continue
        kept.append(text)
    return " ".join(t for t in kept if t).strip()


def whisper_language(settings: dict[str, str]) -> str | None:
    """None omits the field so Whisper auto-detects English + Hinglish."""
    mode = (settings.get("asr_language") or "auto").strip()
    if mode == "en":
        return "en"
    if mode == "hi":
        return "hi"
    return None


_WHISPER_ENGLISH_HINT = "Clear, natural English with correct spelling, capitalization and punctuation. Names and terms:"


def build_whisper_prompt(
    dictionary_words: Iterable[str] = (), priority_terms: Iterable[str] = (), english_only: bool = False
) -> str:
    """Compact hint (<= 480 chars): base phrases (Roman Hinglish, or plain English in English-only
    mode), then the user's own words, then the built-in top terms, each added whole until the cap."""
    prompt = _WHISPER_ENGLISH_HINT if english_only else _WHISPER_BASE_HINT
    for raw in (*dictionary_words, *priority_terms):
        # Phonetic rules are stored as "heard -> corrected"; Whisper needs the target.
        term = raw.split("->")[-1].strip()
        if not term or term.lower() in prompt.lower():
            continue
        if len(term) <= 4 and term.lower() == term:
            continue  # "cd", "ls", "node", "cat": too easy for Whisper to echo on noise
        candidate = f"{prompt} {term},"
        if len(candidate) > WHISPER_PROMPT_MAX:
            continue  # a long term may not fit; shorter ones still can
        prompt = candidate
    return prompt.rstrip(",")


def waveform_is_quiet(samples, sample_rate: int, threshold_dbfs: float = -42.0) -> bool:
    """True when the loudest 20 ms of raw audio is still under the noise floor."""
    x = np.asarray(samples, dtype=np.float32).flatten()
    if x.size and np.max(np.abs(x)) > 1.5:  # int16
        x = x / 32768.0
    frame = max(1, int(sample_rate * 0.02))
    count = x.size // frame
    if count == 0:
        return False
    rms = np.sqrt(np.mean(x[: count * frame].reshape(count, frame) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(float(np.max(rms)) + 1e-12) < threshold_dbfs


def drop_quiet_hallucination(text: str, *, quiet: bool) -> str:
    """Drop Okay / Mm-hmm only when the clip itself has no speech energy."""
    if not quiet:
        return text
    body = text.strip().lower().rstrip(".!?")
    if body in QUIET_HALLUCINATIONS:
        return ""
    return strip_phantom_phrases(text, tail_only_quiet=True)


def _clip_is_quiet(path: Path, threshold_dbfs: float = -45.0) -> bool:
    """True when the clip's loudest 20 ms frames are still quiet, i.e. mostly silence."""
    try:
        with wave.open(str(path), "rb") as wf:
            frames, rate = wf.readframes(wf.getnframes()), wf.getframerate()
        return waveform_is_quiet(np.frombuffer(frames, dtype=np.int16), rate, threshold_dbfs)
    except Exception:  # noqa: BLE001 - unknown audio: never strip
        return False


class TranscriberError(RuntimeError):
    """Raised when transcription fails (audio remains saved locally for Retry)."""


# asr_provider values: "auto" (default: Groq Whisper first, local Parakeet fallback),
# "parakeet_onnx" (local only, offline), "cloud_openai" (legacy name for auto),
# "parakeet_http" (self-hosted Parakeet server).
ENGINE_GROQ = "Groq Whisper (Cloud)"
ENGINE_LOCAL = "Local Parakeet (CPU)"
ENGINE_HTTP = "Parakeet HTTP server"


def groq_asr_key(settings: dict[str, str]) -> str:
    """Dedicated ASR key, else the saved Groq cleanup key (never logged)."""
    key = settings.get("asr_cloud_api_key", "").strip()
    url = settings.get("asr_cloud_url", "https://api.groq.com/openai/v1/audio/transcriptions")
    if not key and "groq" in url and "groq" in (settings.get("llm_base_url", "") or "groq"):
        key = settings.get("llm_api_key", "").strip()
    return key


def effective_asr_provider(settings: dict[str, str]) -> str:
    """Which engine runs first: "cloud" whenever a Groq key exists (unless local-only), else "local"."""
    provider = settings.get("asr_provider", "auto").strip().lower() or "auto"
    if provider == "parakeet_http":
        return "http"
    if provider == "parakeet_onnx":
        return "local"
    return "cloud" if groq_asr_key(settings) else "local"


def quietest_cut(samples: np.ndarray, rate: int, start_s: float, end_s: float) -> int:
    """Index of the quietest 20 ms frame between ``start_s`` and ``end_s`` (a word gap)."""
    frame = int(rate * 0.02)
    lo, hi = int(start_s * rate), min(samples.size, int(end_s * rate))
    if hi - lo < frame * 2:
        return min(samples.size, hi)
    seg = samples[lo:hi].astype(np.float32)
    count = seg.size // frame
    energy = np.mean(seg[: count * frame].reshape(count, frame) ** 2, axis=1)
    return lo + int(np.argmin(energy)) * frame + frame // 2


WHISPER_WINDOW_S = 28.0  # Whisper hears 30 s per pass; cut at a word gap before that
_NON_LATIN = re.compile(r"[^\x00-\u024F\u2000-\u206F\u20A0-\u20CF]")
_DEVANAGARI_RUN = re.compile(r"[\u0900-\u097F]+")
# Any script that is neither Latin nor Hindi (Urdu, Korean, Japanese...): never pasted.
_FOREIGN_SCRIPT = re.compile(r"[^\x00-\u024F\u0900-\u097F\u2000-\u206F\u20A0-\u20CF]")
# Common words the letter rules spell badly ("naheen", "lagata"). The Groq transliteration
# in the cleaner does the real work; this keeps the no-key fallback readable.
_DEV_WORDS = {
    "है": "hai", "हैं": "hain", "नहीं": "nahi", "नही": "nahi", "की": "ki", "कि": "ki",
    "के": "ke", "का": "ka", "को": "ko", "में": "mein", "मैं": "main", "भाई": "bhai",
    "तो": "to", "वो": "vo", "क्या": "kya", "हाँ": "haan", "हां": "haan", "ठीक": "theek",
    "अच्छा": "achha", "और": "aur", "भी": "bhi", "ये": "ye", "यह": "yeh", "हम": "hum",
    "आप": "aap", "मुझे": "mujhe", "था": "tha", "थी": "thi", "लगता": "lagta",
    "उसका": "uska", "उसकी": "uski", "बॉस": "boss", "देखते": "dekhte",
}
# Roman Hinglish spelling, mirrored from the iOS app (ios/Cadence/Services/Devanagari.swift).
_DEV_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_DEV_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}
_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ऋ": "ri",
}
_DEV_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "े": "e", "ै": "ai", "ो": "o",
    "ौ": "au", "ृ": "ri",
}
_DEV_MARKS = {"ं": "n", "ँ": "n", "ः": "h", "।": ".", "॥": ".", "ॉ": "o", "ॅ": "e", "ऑ": "o"}
_VIRAMA, _NUKTA = "्", "़"


def _romanize_word(word: str) -> str:
    if word in _DEV_WORDS:
        return _DEV_WORDS[word]
    out: list[str] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in _DEV_CONSONANTS:
            roman = _DEV_CONSONANTS[ch]
            if i + 1 < len(word) and word[i + 1] == _NUKTA:
                roman, i = _DEV_NUKTA.get(ch, roman), i + 1
            out.append(roman)
            nxt = word[i + 1] if i + 1 < len(word) else ""
            # Hindi drops the inherent "a" before a vowel sign, a virama, and at the word end.
            if nxt and nxt not in _DEV_MATRAS and nxt != _VIRAMA and nxt not in "ंँः":
                out.append("a")
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
        elif ch in ("ॉ", "ॅ"):
            out.append(_DEV_MARKS[ch])
        elif ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
        elif ch in _DEV_MARKS:
            out.append(_DEV_MARKS[ch])
        elif "०" <= ch <= "९":
            out.append(str(ord(ch) - ord("०")))
        elif ch not in (_VIRAMA, _NUKTA):
            out.append(ch)
        i += 1
    return "".join(out)


def romanize_devanagari(text: str) -> str:
    """Hindi script -> Roman Hinglish ("कल मीटिंग है" -> "kal meeting hai"). Latin text is untouched."""
    return _DEVANAGARI_RUN.sub(lambda m: _romanize_word(m.group(0)), text)


def _recognize_local(model, samples: np.ndarray, rate: int, settings: dict[str, str]) -> str:
    """One path for every local model (live samples and saved files).

    Whisper models: split at word gaps into <= 28 s windows (Whisper drops audio past 30 s) and
    pass the Language mode. Auto lets Whisper detect the language (forcing "en" translated
    Hinglish into English). A window in Urdu script is retried as Hindi (same spoken language);
    one still in another script (a Korean/Japanese hallucination) is dropped. Hindi script is
    kept: the cleaner turns it into natural Roman Hinglish.
    """
    if settings.get("parakeet_model_name", "") != "whisper":
        return _flatten_result(model.recognize(samples, sample_rate=rate))
    language = whisper_language(settings)
    parts: list[str] = []
    rest = samples
    while rest.size:
        cut = rest.size if rest.size <= rate * WHISPER_WINDOW_S else quietest_cut(rest, rate, WHISPER_WINDOW_S - 6, WHISPER_WINDOW_S)
        kwargs = {"language": language} if language else {}
        if speech_fraction(rest[:cut], rate) < MIN_SPEECH_FRACTION:
            rest = rest[cut:]
            continue
        text = _flatten_result(model.recognize(rest[:cut], sample_rate=rate, **kwargs))
        if _FOREIGN_SCRIPT.search(text) and not language:
            text = _flatten_result(model.recognize(rest[:cut], sample_rate=rate, language="hi"))
        if text and not _FOREIGN_SCRIPT.search(text):
            parts.append(text)
        elif text:
            _LOG.info("local Whisper returned non-Latin text; dropped one window")
        rest = rest[cut:]
    return " ".join(parts).strip()


def local_engine_label(settings: dict[str, str]) -> str:
    """Name of the local model that will run, plus GPU/CPU (falls back to the Parakeet default)."""
    from cadence.core import gpu
    from cadence.core.models import MODEL_REGISTRY

    spec = MODEL_REGISTRY.get((settings.get("asr_model_id") or "").strip())
    if spec is None:
        return ENGINE_LOCAL
    return f"Local {spec.name} · {'GPU' if gpu.ACTIVE else 'CPU'}"


def active_engine_label(settings: dict[str, str]) -> str:
    """User-facing name of the engine that will transcribe the next dictation."""
    kind = effective_asr_provider(settings)
    if kind == "cloud":
        model = settings.get("asr_cloud_model", WHISPER_MODELS[0]) or WHISPER_MODELS[0]
        return f"{ENGINE_GROQ} · {model}"
    if kind == "http":
        return ENGINE_HTTP
    return local_engine_label(settings)


def _load_onnx_model(model_name: str, model_dir: str, quantization: str | None):
    """Load Parakeet with onnxruntime's CPU provider (slim build, no CUDA)."""
    import onnx_asr

    from cadence.core.gpu import providers as _gpu_providers  # CUDA when the GPU pack is active

    kwargs: dict[str, object] = {"path": model_dir, "providers": _gpu_providers()}
    if quantization:
        kwargs["quantization"] = quantization
    model = onnx_asr.load_model(model_name, **kwargs)
    asr = getattr(model, "asr", None)
    sessions = [getattr(asr, name, None) for name in ("_encoder", "_decoder_joint")] if asr else []
    loaded = [s.get_providers() for s in sessions if s is not None and hasattr(s, "get_providers")]
    _LOG.info("local model %s execution providers: %s", model_name, loaded or "unknown")
    if loaded:
        record_execution_providers(loaded)
    return model


class Transcriber:
    """Supports local Parakeet v3 (onnx-asr), local Parakeet HTTP server, or cloud OpenAI-compatible ASR."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._onnx_model: Any = None
        self._loaded_model_key: tuple[str, str, str | None] | None = None
        self._warmup_done = False
        self._groq_blocked: dict[str, float] = {}  # Groq model -> time it hit its limit; retried after 15 min
        # Engine that produced the most recent transcript (for the UI indicator).
        self.last_engine = ""

    @property
    def model_loaded(self) -> bool:
        return self._onnx_model is not None

    def warmup(self, settings: dict[str, str]) -> None:
        """Pre-load Parakeet v3 and run a dummy inference so the first dictation is fast.

        Always called from a background thread (never the UI thread).
        """
        if self._warmup_done:
            return
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir or not Path(model_dir).is_dir():
            return
        try:
            model = self._ensure_model(settings)
            _ = _flatten_result(model.recognize(np.zeros(8000, dtype=np.float32), sample_rate=16000))
            self._warmup_done = True
            _LOG.info("local model warmup complete: %s", local_engine_label(settings))
        except Exception as exc:
            _LOG.warning("local model warmup failed (will lazy-load on first use): %s", exc)
            self.reset()

    def reset(self) -> None:
        """Drop the cached model so a newly downloaded/activated model is used."""
        with self._lock:
            self._onnx_model = None
            self._loaded_model_key = None
            self._warmup_done = False

    def _ensure_model(self, settings: dict[str, str]):
        """Return the loaded onnx-asr model, loading it once under the lock."""
        model_name = settings.get("parakeet_model_name", "nemo-parakeet-tdt-0.6b-v3").strip()
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir:
            raise TranscriberError(
                "Local speech model folder is not configured. Download a model in Models."
            )
        if not Path(model_dir).is_dir():
            raise TranscriberError("Local speech model folder not found.")
        quantization = "int8" if (Path(model_dir) / "encoder-model.int8.onnx").is_file() else None
        key = (model_name, model_dir, quantization)

        with self._lock:
            if self._onnx_model is not None and self._loaded_model_key == key:
                return self._onnx_model
            try:
                import onnx_asr  # noqa: F401
            except ImportError as exc:
                raise TranscriberError(
                    "onnx-asr is not installed. Run install_windows.bat first."
                ) from exc
            try:
                self._onnx_model = _load_onnx_model(model_name, model_dir, quantization)
                self._loaded_model_key = key
            except Exception as exc:
                raise TranscriberError(f"Failed to load local speech model: {exc}") from exc
            return self._onnx_model

    def transcribe_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        settings: dict[str, str],
        *,
        prompt: str = "",
    ) -> str:
        """Recognize a float32 numpy waveform directly from RAM — no WAV roundtrip."""
        waveform = np.asarray(samples, dtype=np.float32).flatten()
        # Keep single words ("Figma", "Yes"): only sub-0.25 s key taps are ignored.
        if waveform.size < int(sample_rate * MIN_CLIP_SECONDS):
            return ""
        if sample_rate != TARGET_RATE:
            waveform = resample(np.clip(waveform * 32767, -32768, 32767).astype(np.int16), sample_rate).astype(np.float32) / 32768.0
            sample_rate = TARGET_RATE
        if speech_fraction(waveform, sample_rate, RAW_SPEECH_DBFS) < MIN_SPEECH_FRACTION:
            return ""  # a silent slice: Whisper would invent a sentence from it
        # High-pass + noise gate + trim + soft-voice gain before any engine sees it.
        cleaned = preprocess_for_asr(waveform, sample_rate)
        if cleaned.size < sample_rate * 0.05:
            return ""  # nothing but silence
        if effective_asr_provider(settings) != "local":
            # HTTP providers need a file; write one in a temp location.
            fd, name = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            path = Path(name)
            try:
                from cadence.core.audio import save_pcm16_wav

                save_pcm16_wav(path, np.clip(cleaned * 32767, -32768, 32767).astype(np.int16), sample_rate)
                return self.transcribe(path, settings, prompt=prompt, preprocessed=True)
            finally:
                path.unlink(missing_ok=True)

        model = self._ensure_model(settings)
        self.last_engine = local_engine_label(settings)
        normalized = pad_for_local(cleaned, sample_rate)
        try:
            return _recognize_local(model, normalized, sample_rate, settings)
        except Exception as exc:
            raise TranscriberError(f"Local model failed to transcribe: {exc}") from exc

    def transcribe(
        self,
        audio_path: Path,
        settings: dict[str, str],
        *,
        prompt: str = "",
        preprocessed: bool = False,
    ) -> str:
        if not audio_path.exists():
            raise TranscriberError(f"Audio file not found: {audio_path}")

        provider = effective_asr_provider(settings)
        if provider == "local":
            return self._transcribe_parakeet_onnx(audio_path, settings)
        if provider == "http":
            self.last_engine = ENGINE_HTTP
            return self._transcribe_http(
                audio_path,
                url=settings.get("parakeet_http_url", "http://127.0.0.1:8000/v1/audio/transcriptions"),
                model=settings.get("parakeet_model_name", "nvidia/parakeet-tdt-0.6b-v3"),
                api_key="",
            )
        return self._transcribe_cloud(audio_path, settings, prompt, preprocessed)

    def _transcribe_cloud(
        self, audio_path: Path, settings: dict[str, str], prompt: str, preprocessed: bool = False
    ) -> str:
        """Groq Whisper with a Hinglish prompt; falls back to local CPU Parakeet on any failure."""
        url = settings.get("asr_cloud_url", "https://api.groq.com/openai/v1/audio/transcriptions")
        api_key = groq_asr_key(settings)
        cleaned_path: Path | None = None
        try:
            if not api_key:
                raise TranscriberError("Cloud ASR API key is missing in Engine settings.")
            prompt = prompt or build_whisper_prompt()
            if not preprocessed:  # vault/Retry files: same cleanup as live audio
                cleaned_path = _normalize_and_trim(audio_path)
            # Groq's free tier counts requests PER MODEL per day (100 for large-v3, 100 more for turbo):
            # when the chosen model is used up, the other one answers before falling back to local.
            chosen = settings.get("asr_cloud_model", WHISPER_MODELS[0])
            now = time.monotonic()
            models = [m for m in (chosen, *WHISPER_MODELS) if now - self._groq_blocked.get(m, -1e9) > 900]
            if not models:
                models = [chosen]
            text, last_error = "", None
            for model in dict.fromkeys(models):
                try:
                    text = self._transcribe_http(
                        cleaned_path or audio_path,
                        url=url,
                        model=model,
                        api_key=api_key,
                        prompt=prompt,
                        language=whisper_language(settings),
                    )
                    settings = {**settings, "asr_cloud_model": model}  # the Urdu retry below uses the same model
                    last_error = None
                    break
                except TranscriberError as exc:
                    last_error = exc
                    if "429" not in str(exc):
                        raise
                    self._groq_blocked[model] = time.monotonic()
                    _LOG.warning("Groq %s is rate limited; trying the other Groq model", model)
            if last_error is not None:
                raise last_error
            # Whisper sometimes echoes the prompt back on silence.
            if len(text) > 20 and text.rstrip(".") in prompt:
                text = ""
            # Outro hallucinations: whole-transcript or tail-of-quiet-clip only.
            quiet = _clip_is_quiet(cleaned_path or audio_path)
            if _FOREIGN_SCRIPT.search(text) and whisper_language(settings) is None:
                # Spoken Hindi and Urdu sound the same; Whisper sometimes writes Urdu script.
                _LOG.info("Groq returned Urdu/other script; retrying as Hindi")
                text = self._transcribe_http(
                    cleaned_path or audio_path,
                    url=url,
                    model=settings.get("asr_cloud_model", WHISPER_MODELS[0]),
                    api_key=api_key,
                    prompt=prompt,
                    language="hi",
                )
            if _FOREIGN_SCRIPT.search(text):
                _LOG.info("Groq transcript still in a foreign script; dropped")
                text = ""
            text = strip_nonspeech(strip_phantom_phrases(text, tail_only_quiet=quiet))
            text = drop_quiet_hallucination(text, quiet=quiet)
            self.last_engine = ENGINE_GROQ
            return text
        except TranscriberError as exc:
            if not settings.get("parakeet_model_dir", "").strip():
                raise
            # Lazy: the local model is only loaded now, on the first fallback.
            _LOG.warning("cloud ASR failed (%s) — falling back to %s", exc, local_engine_label(settings))
            text = self._transcribe_parakeet_onnx(audio_path, settings)
            self.last_engine = f"{local_engine_label(settings)} (fallback)"
            return text
        finally:
            if cleaned_path is not None and cleaned_path != audio_path:
                cleaned_path.unlink(missing_ok=True)

    def _transcribe_parakeet_onnx(self, audio_path: Path, settings: dict[str, str]) -> str:
        model_dir = settings.get("parakeet_model_dir", "").strip()
        if not model_dir:
            raise TranscriberError(
                "No local model is set up. Download one in Models."
            )
        if not Path(model_dir).is_dir():
            raise TranscriberError(f"Local model folder not found: {model_dir}")
        model = self._ensure_model(settings)
        self.last_engine = local_engine_label(settings)

        # High-pass + noise gate + trim + soft-voice gain (resampled to 16 kHz if needed)
        normalized_path = _normalize_and_trim(audio_path)
        try:
            with wave.open(str(normalized_path), "rb") as src:
                rate = src.getframerate()
                pcm = np.frombuffer(src.readframes(src.getnframes()), dtype=np.int16)
                if src.getnchannels() > 1:
                    pcm = pcm.reshape(-1, src.getnchannels()).mean(axis=1)
            return _recognize_local(model, pcm.astype(np.float32) / 32768.0, rate, settings)
        except Exception as exc:
            raise TranscriberError(f"Local model failed to transcribe: {exc}") from exc
        finally:
            if normalized_path != audio_path:
                normalized_path.unlink(missing_ok=True)

    @staticmethod
    def _transcribe_http(audio_path: Path, *, url: str, model: str, api_key: str, prompt: str = "", language: str | None = None) -> str:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        data = {"model": model, "response_format": "verbose_json", "temperature": 0.0}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt[:WHISPER_PROMPT_MAX]
        try:
            with audio_path.open("rb") as fh:
                files = {"file": (audio_path.name, fh, "audio/wav")}
                resp = _http_client().post(url, headers=headers, files=files, data=data, timeout=45.0)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                return ""
            return text_from_verbose(payload, data.get("prompt", ""), quiet_span_checker(audio_path))
        except httpx.HTTPError as exc:
            # Covers timeouts, connection errors and HTTP 429/5xx.
            raise TranscriberError(f"ASR network error: {exc}") from exc
        except Exception as exc:
            raise TranscriberError(f"ASR response parse error: {exc}") from exc


def normalize_waveform(waveform: np.ndarray, target_peak: float = 0.75, max_gain: float = 6.0) -> np.ndarray:
    """Peak-normalize a float32 waveform in RAM for soft-voice sensitivity."""
    array = np.asarray(waveform, dtype=np.float32).flatten()
    if array.size == 0:
        return array
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-6:
        return array
    gain = min(target_peak / peak, max_gain)
    return np.clip(array * gain, -1.0, 1.0).astype(np.float32)


_HTTP: httpx.Client | None = None
_HTTP_LOCK = threading.Lock()


def _http_client() -> httpx.Client:
    """One kept-alive connection pool for Groq ASR: no TLS handshake on every dictation."""
    global _HTTP
    with _HTTP_LOCK:
        if _HTTP is None:
            _HTTP = httpx.Client(timeout=45.0, limits=httpx.Limits(max_keepalive_connections=4))
        return _HTTP


def _flatten_result(result: object) -> str:
    """Normalize onnx-asr string/list results to a single transcript string (sound captions dropped)."""
    if isinstance(result, (list, tuple)):
        return strip_nonspeech(" ".join(str(x).strip() for x in result if str(x).strip()))
    return strip_nonspeech(str(result))


def _trim_silence(audio_path: Path, padding_ms: int = 150) -> Path:
    """Trim leading/trailing silence while preserving at least `padding_ms` around speech."""
    try:
        import numpy as np
        with wave.open(str(audio_path), "rb") as src:
            frames, rate, channels = src.readframes(src.getnframes()), src.getframerate(), src.getnchannels()
            samples = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            active = np.flatnonzero(np.abs(samples) > 500)
            if not len(active):
                return audio_path
            pad = int(rate * padding_ms / 1000)
            start = max(0, active[0] - pad)
            end = min(len(samples), active[-1] + pad)
            if start == 0 and end == len(samples):
                return audio_path
            fd, name = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            out_path = Path(name)
            with wave.open(str(out_path), "wb") as out:
                out.setnchannels(channels)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(frames[start * channels * 2:end * channels * 2])
            return out_path
    except Exception:
        return audio_path


def _normalize_and_trim(audio_path: Path) -> Path:
    """Run the pre-ASR DSP chain on a WAV file; returns a temp 16 kHz WAV (or the input on error)."""
    try:
        with wave.open(str(audio_path), "rb") as src:
            frames, rate, channels = src.readframes(src.getnframes()), src.getframerate(), src.getnchannels()
        samples = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
        if rate != TARGET_RATE:
            samples = resample(samples, rate)
        cleaned = preprocess_for_asr(samples, TARGET_RATE)
        if cleaned.size == 0:
            return audio_path
        pcm = np.clip(cleaned * 32767.0, -32768, 32767).astype(np.int16)
        fd, name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        out_path = Path(name)
        with wave.open(str(out_path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(TARGET_RATE)
            out.writeframes(pcm.tobytes())
        return out_path
    except Exception:  # noqa: BLE001 - fall back to the original trimming
        return _trim_silence(audio_path, padding_ms=150)
