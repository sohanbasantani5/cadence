# Cadence (Windows v1)

Fast, local-first Windows voice dictation built around **local NVIDIA Parakeet TDT 0.6B v3**, a fast **LLM self-correction & auto-dictionary pass**, and a **Warm Obsidian** minimalist dark UI.

## Key Features
- **Local Parakeet v3 + Fast LLM Polish:** Instant local transcription with automatic punctuation, piped into an OpenAI-compatible fast LLM (Groq, Gemini, OpenAI, or local Ollama) to resolve mid-sentence self-corrections and enforce your custom dictionary.
- **48-Hour Rolling Vault & Crash-Safe Retry:** Every recording is saved locally in `%APPDATA%\Cadence` (SQLite + WAV) and auto-purged after 48 hours. Even if you press **Escape** by mistake or your internet drops, click **⋯ → Retry Transcription** to recover it.
- **Auto-Learning Custom Dictionary:** Add names manually or let Cadence automatically capture new uncommon names and technical terms (`Claude Code`, `Codex`, etc.).
- **Global Windows Shortcuts:** Bind **Hold to Talk**, **Single Toggle**, **Cancel (Escape)**, **Copy Last Transcription**, and **Open Cadence** — including `Win+1/2/3` and `Alt+1/2` via native Win32 hooks.
- **Terminal-Aware & Focus-Safe Paste:** Works across Chrome, ChatGPT, WhatsApp, Notepad, and Windows Terminal (`Ctrl+Shift+V` in terminals, `Ctrl+V` elsewhere). If no text box is focused, Cadence stops instead of pasting randomly and leaves the transcript ready to copy.

## Quickstart on Windows
1. Extract `cadence-windows-v1.zip` to a folder (e.g., `C:\Apps\Cadence`).
2. Double-click `install_windows.bat` (or paste `AGENT_INSTALL_PROMPT.md` into **Codex**, **Google Antigravity**, or **OpenCode**).
3. Double-click `run_cadence.bat` to launch Cadence.
4. Open **Engine & AI** to point to your existing local Parakeet v3 model folder (optional) and paste your fast LLM API key (e.g., Groq or Gemini).
