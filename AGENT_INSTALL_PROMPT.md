# Agent Install & Wiring Prompt (Codex / Google Antigravity / OpenCode)

Extract `cadence-windows-v1.zip` into a folder on your Windows PC, open that folder in **Codex**, **Google Antigravity**, or **OpenCode**, and paste the prompt below:

---

Set up, wire, and verify the **Cadence** Windows voice dictation app in this workspace:

1. **Environment & Dependencies**
   - Verify Python 3.11+ is installed. Create `.venv` in this directory and install `requirements.txt`.
   - Run `python -m unittest discover -s tests -v` and confirm all unit tests pass.

2. **Connect My Existing Local Parakeet v3 Model**
   - Search my PC (including Handy's model cache under `%APPDATA%` / `%LOCALAPPDATA%`, Hugging Face cache `%USERPROFILE%\.cache\huggingface`, and common model folders) for my existing **NVIDIA Parakeet TDT 0.6B v3** model files (`.onnx` / `.nemo`).
   - If it is in ONNX format compatible with `onnx-asr`, configure `parakeet_model_dir` in `%APPDATA%\Cadence\cadence.db` (table `settings`) so Cadence reuses my existing weights without redownloading.
   - If my Parakeet v3 installation uses `sherpa-onnx` or a local Python runtime instead of `onnx-asr`, add a clean adapter inside `cadence/core/transcriber.py` so Cadence calls it directly with zero extra download.

3. **Verify Fast LLM Cleanup & Auto-Dictionary**
   - Ask me which fast LLM API key I want to use (Groq `llama-3.3-70b-versatile`, Gemini OpenAI-compatible endpoint, OpenAI `gpt-4o-mini`, or local Ollama) and store it in Cadence's settings.
   - Add my name (`Sohan Basantani`) and initial technical terms (`Claude Code`, `Codex`) to the `dictionary` table.

4. **Live Windows Smoke Test**
   - Launch Cadence with `.venv\Scripts\python.exe -m cadence` and verify:
     - The Warm Obsidian main window and bottom-center floating waveform pill render cleanly with no console errors.
     - Both **Hold to Talk** and **Single Toggle** shortcuts trigger recording and save to `%APPDATA%\Cadence\audio_cache`.
     - Pressing **Escape** during recording cancels cleanly and keeps the audio in **Recent** with **⋯ → Retry Transcription** working.
     - Pasting works inside **Windows Terminal** (`Ctrl+Shift+V`), **Chrome / ChatGPT**, **WhatsApp**, and **Notepad**, and **stops cleanly without pasting** when no text box is focused.

5. **Optional Standalone EXE**
   - Once everything works smoothly, offer to run `build_exe.bat` and create a Windows Start Menu / Startup shortcut so Cadence launches automatically when I log in.
