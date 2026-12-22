"""Meeting transcription stitching + structured notes (100% local storage).

Chunks are transcribed sequentially via the existing Transcriber (Groq Whisper,
local Parakeet fallback), stitched with ``[MM:SS]`` timestamp markers at chunk
boundaries, and summarised through the Cadence cleanup chain
(Groq -> NVIDIA NIM -> OpenRouter -> Gemini). With no provider configured an
extractive fallback still produces a clean Overview + Full Transcript.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from cadence.core.cleaner import TranscriptCleaner, build_providers
from cadence.core.transcriber import Transcriber, romanize_devanagari

OVERVIEW_SECTIONS = (
    "Executive Summary",
    "Key Discussion Points",
    "Pricing / Numbers / Commitments",
    "Decisions Made",
    "Action Items",
)

_NOTES_SYSTEM = """You are Cadence's meeting notetaker. From the timestamped transcript inside <transcript>...</transcript>, write structured notes with EXACTLY these five headings, in this order, each on its own line:
## Executive Summary
## Key Discussion Points
## Pricing / Numbers / Commitments
## Decisions Made
## Action Items
Be faithful: only include numbers, names and commitments that appear in the transcript. Use short bullet lines starting with "- " under Key Discussion Points, Decisions Made and Action Items. If a section has nothing, write "- None mentioned." Return only the five sections, no preamble."""


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def stitch_transcripts(chunks: Iterable[tuple[float, str]]) -> str:
    """Join ``(start_sec, text)`` chunk transcripts with [MM:SS] boundary markers."""
    parts: list[str] = []
    for start_sec, text in chunks:
        clean = " ".join((text or "").split())
        if not clean:
            continue
        parts.append(f"[{format_timestamp(start_sec)}] {clean}")
    return "\n\n".join(parts)


def _sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    flat = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", flat)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]


def extractive_overview(transcript: str) -> str:
    """Offline fallback. Casual meetings still get a real summary and discussion points."""
    sentences = _sentences(transcript)
    summary = " ".join(sentences[:3]) or "No clear speech was transcribed."
    points = sentences[:8]
    numbered = [s for s in sentences if re.search(r"\d", s)][:8]
    actions = [s for s in sentences if re.search(r"\b(will|need to|shall|should|by \w+day)\b", s.lower())][:8]

    def bullets(items: list[str], fallback: str) -> str:
        return "\n".join(f"- {i}" for i in items) if items else f"- {fallback}"

    return (
        "## Executive Summary\n" + summary + "\n\n"
        "## Key Discussion Points\n" + bullets(points, "No clear speech was transcribed.") + "\n\n"
        "## Pricing / Numbers / Commitments\n" + bullets(numbered, "None mentioned.") + "\n\n"
        "## Decisions Made\n" + bullets(actions[:4], "None mentioned.") + "\n\n"
        "## Action Items\n" + bullets(actions, "None mentioned.")
    )


def normalize_overview(raw: str) -> str:
    """Keep the five required sections; fill any missing ones from the extractive fallback."""
    found: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in raw.splitlines():
        heading = line.strip().lstrip("#").strip()
        matched = next((s for s in OVERVIEW_SECTIONS if heading.lower() == s.lower()), None)
        if matched:
            if current:
                found[current] = "\n".join(buf).strip()
            current, buf = matched, []
        elif current:
            buf.append(line)
    if current:
        found[current] = "\n".join(buf).strip()
    if not found:
        return raw.strip()
    return "\n\n".join(f"## {s}\n{found.get(s) or '- None mentioned.'}" for s in OVERVIEW_SECTIONS)


_EMPTY_NOTE = re.compile(r"^-?\s*none mentioned\.?\s*$", re.IGNORECASE)


def _notes_have_substance(text: str) -> bool:
    """True when Executive Summary or Key Discussion Points actually say something."""
    found: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        heading = line.strip().lstrip("#").strip()
        matched = next((s for s in OVERVIEW_SECTIONS if heading.lower() == s.lower()), None)
        if matched:
            if current:
                found[current] = "\n".join(buf).strip()
            current, buf = matched, []
        elif current:
            buf.append(line)
    if current:
        found[current] = "\n".join(buf).strip()
    for name in ("Executive Summary", "Key Discussion Points"):
        body = found.get(name, "")
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if lines and not all(_EMPTY_NOTE.match(ln) for ln in lines):
            return True
    return False


def overview_to_html(text: str) -> str:
    """Bold spaced headings instead of raw ## markers."""
    import html

    parts: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            parts.append(f"<p style='margin:16px 0 6px 0'><b>{html.escape(title)}</b></p>")
        elif stripped:
            parts.append(f"<p style='margin:0 0 4px 0'>{html.escape(line)}</p>")
    return "".join(parts)


def generate_overview(transcript: str, settings: dict[str, str], cleaner: TranscriptCleaner | None = None) -> str:
    """Structured notes via the provider chain (Groq -> NVIDIA NIM -> OpenRouter -> Gemini)."""
    if not transcript.strip():
        return extractive_overview(transcript)
    providers = build_providers(settings) if settings else []
    last_error = "" if providers else "no LLM provider configured"
    cleaner = cleaner or TranscriptCleaner()
    user = f"<transcript>\n{transcript}\n</transcript>"
    for provider in providers:
        try:
            content = cleaner._complete(provider, _NOTES_SYSTEM, user, 1200 + len(transcript) // 3, timeout=10.0)
        except Exception as exc:  # noqa: BLE001 - fail over to next provider / extractive
            last_error = f"{provider.name}: {exc}"
            continue
        if content and content.strip():
            notes = normalize_overview(content)
            if _notes_have_substance(notes):
                return notes
            last_error = f"{provider.name}: model returned no summary"
            continue
        last_error = f"{provider.name}: empty response"
    fallback = extractive_overview(transcript)
    if last_error:
        return (
            f"Summary unavailable: {last_error} — click Regenerate Summary to retry\n\n{fallback}"
        )
    return fallback


def transcribe_meeting(
    folder: Path,
    settings: dict[str, str],
    *,
    transcriber: Transcriber | None = None,
    cleaner: TranscriptCleaner | None = None,
    chunk_seconds: float = 300.0,
    on_progress=None,
) -> tuple[str, str]:
    """Transcribe every chunk WAV in order; return (overview, full_transcript)."""
    paths = sorted(Path(folder).glob("chunk_*.wav"))
    total = len(paths)
    transcriber = transcriber or Transcriber()
    chunks: list[tuple[float, str]] = []
    for path in paths:
        match = re.search(r"chunk_(\d+)", path.name)
        index = int(match.group(1)) if match else len(chunks)
        try:
            text = romanize_devanagari(transcriber.transcribe(path, settings))
        except Exception:  # noqa: BLE001 - one bad chunk must not lose the meeting
            text = ""
        chunks.append((index * chunk_seconds, text))
        if on_progress:
            on_progress(len(chunks), total, "transcribe")
    if on_progress:
        on_progress(total, total, "summary")
    transcript = stitch_transcripts(chunks)
    overview = generate_overview(transcript, settings, cleaner=cleaner)
    return overview, transcript


def meeting_to_markdown(title: str, overview: str, transcript: str) -> str:
    return (
        f"# {title or 'Untitled Meeting'}\n\n"
        f"## Overview\n\n{overview.strip()}\n\n"
        f"## Full Transcript\n\n{transcript.strip()}\n"
    )
