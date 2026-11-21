# Cadence v2.0 — Master Design, UX & Engineering Specification (Windows)

> **Purpose:** Complete, self-contained overnight implementation blueprint for upgrading **Cadence** (`E:\Sohan - Code\Wispr Flow REA - Sohan\cadence-windows-v1\cadence`) from a functional v1 utility into a studio-grade, ultra-smooth Windows desktop application—while **strictly preserving** every working v1 engine capability.

---

## 0. Non-Negotiable Preservation Rules (Zero Regression Contract)

Before modifying any file, lock in these working v1 systems—**do not break, replace, or degrade any of them**:
1. **Local RTX 4060 GPU ASR:** `cadence/core/transcriber.py` must continue loading INT8 **NVIDIA Parakeet TDT 0.6B v3** from `%APPDATA%\Cadence\models\parakeet-v3-onnx` with `CUDAExecutionProvider` active, CUDA/cuDNN DLL directories preloaded, startup GPU warmup in a background thread, and soft-voice gain normalization (`normalize_gain`, 150 ms silence padding).
2. **Groq Fast Cleanup & Auto-Dictionary:** Keep `llm_base_url = https://api.groq.com/openai/v1`, `llm_model = openai/gpt-oss-20b`, persistent `httpx.Client`, and **NEVER print, log, or overwrite `llm_api_key`** in `%APPDATA%\Cadence\cadence.db`.
3. **40-Byte Win32 `SendInput` & Focus-Safe Pasting:** Keep `ctypes.sizeof(INPUT) == 40`, modifier release (`Alt/Ctrl/Shift/Win`), clipboard verification/restore, and `WS_EX_NOACTIVATE` on the floating pill.
4. **48-Hour Local SQLite Vault & 3-Dot Retry:** Keep `%APPDATA%\Cadence\cadence.db` (WAL) + `%APPDATA%\Cadence\audio_cache\` with 48-hour auto-purge and full recovery on accidental `Esc` or offline failures.
5. **Explicitly Excluded:** Do **NOT** implement a "Styles" feature (Formal / Casual / Very Casual). Keep the app focused, fast, and uncluttered.

---

## 1. Original Visual Identity & Design System ("Studio Obsidian" + Optional "Warm Ivory")

Cadence must look like an original, high-craft boutique desktop product—**inspired by the calm editorial clarity of modern voice tools, without copying Wispr Flow's colors, fonts, or layout**.

### 1.1 Color Architecture (Zero Gradients, Zero Neon)

| Role | Studio Obsidian (Default Dark) | Warm Ivory (Optional Light) | Usage |
| :--- | :--- | :--- | :--- |
| **Window Frame / Sidebar** | `#0A0B0E` | `#F4F3EF` | Outer shell & left navigation rail |
| **Main Sheet Canvas** | `#101216` | `#FFFFFF` | Rounded inner content sheet (`14px` top-left radius, subtle `1px` border) |
| **Card / Metric Surface** | `#15181F` | `#F8F7F4` | Stat cards, settings groups, modals |
| **Row Hover Surface** | `#1A1E27` | `#F3F1EC` | Smooth hover highlight on dictation & dictionary rows |
| **Active Pill / Nav** | `#1F2430` | `#ECEAE3` | Selected navigation item & pressed state |
| **Hairline Border** | `#222631` | `#E6E4DD` | Crisp `1px` dividers and card outlines |
| **Strong Border** | `#313746` | `#D2CFC6` | Focus outlines, keycaps, hover borders |
| **Primary Ink** | `#F3F2EE` | `#16171A` | Headlines, transcripts, primary labels |
| **Secondary Ink** | `#949BA8` | `#5E626C` | Timestamps, subtitles, descriptions |
| **Muted Ink** | `#5D6472` | `#9195A0` | Section eyebrows, placeholders |
| **Signature Accent** | `#D8A85A` (hover `#E5B96F`) | `#B88635` (hover `#A37428`) | Primary buttons, active waveform, toggles, brand mark |
| **Accent Ink** | `#0A0B0E` | `#FFFFFF` | Text on accent buttons |
| **Recording Crimson** | `#E05A5A` | `#D14343` | Recording dot, error badges, destructive hover |
| **Success Sage** | `#4FA87B` | `#2E8B5B` | Pasted pill border, saved confirmation |

### 1.2 Typography System

* **Display / Greeting & Big Metric Numbers:** `"Segoe UI Variable Display", "Georgia", "Newsreader", serif` — gives the `"Welcome back, Sohan"` header and stat numerals (`44.6K`, `156 wpm`) an unmistakable editorial, human-crafted feel.
* **UI & Transcript Body:** `"Segoe UI Variable Text", "Inter", "Plus Jakarta Sans", "Segoe UI", sans-serif` — clean, high legibility at `13.5px–14px` with generous `1.5` line height.
* **Tabular Mono (Timestamps, Keycaps, Latency):** `"JetBrains Mono", "Cascadia Mono", "Consolas", monospace` at `11.5px–12px`.
* **Spacing Scale:** `4 / 8 / 12 / 16 / 24 / 32 px`. Never crowd controls against borders; give main views `36px` horizontal padding and `28px` top padding.

### 1.3 Custom Vector Icon System (`cadence/ui/icons.py`)

Replace all plain-text or Unicode icons with crisp, resolution-independent **SVG / `QPainter` 1.5px rounded-stroke vector icons** rendered dynamically in the active theme's ink color:
* **Top-Left Brand Mark:** Custom geometric **5-bar acoustic cadence emblem** (rounded vertical capsules in `#D8A85A` inside a `#161920` squircle) + `Cadence` wordmark + compact `LOCAL` pill badge.
* **Navigation Icons (16×16px, 1.5px stroke):**
  * `Home` (minimal grid/feed), `Dictionary` (open book), `Shortcuts` (command/keycap), `Settings` (sliders), `Account` (user circle).
* **Row Hover Action Icons (15×15px):**
  * `Play / Stop Audio` (rounded triangle / square), `Copy` (overlapping sheets), `Check` (after copy), `More` (three crisp dots `⋯`), `Search` (magnifier), `Import` (upload arrow into tray), `Plus` (add), `Trash` (delete).

---

## 2. Layout & View Specifications

### 2.1 Application Shell (Frameless-Feel Crisp Layout)
* **Left Navigation Rail (`220px` fixed width):**
  * **Top:** Cadence logo mark + `Cadence` title + subtle `LOCAL` badge.
  * **Primary Nav:** `Home`, `Dictionary`, `Shortcuts`.
  * **Spacer**
  * **Bottom Utility Nav:** `Settings` (opens clean Settings modal/view), `Account` (user name pill), and a subtle GPU status indicator dot (`RTX 4060 · Ready`).
* **Main Rounded Content Sheet:** Sits inside the window with subtle top-left corner rounding (`14px`) and crisp `1px` border separating it from the sidebar.

### 2.2 Home View (Welcome + Editorial Dictation Feed + Live Metrics)
* **Two-Column Asymmetric Grid:**
  * **Left Primary Column (flex `1`, max-width `760px`):**
    * Greeting header: **`Welcome back, {user_name}`** (Display font, `26px`).
    * Sub-header bar: `TODAY'S DICTATIONS` (uppercase `11px` tracked eyebrow) on the left + expandable minimal **Search** icon/input on the right.
    * **Grouped Dictation Feed (`TODAY` / `YESTERDAY`):**
      * Single unified rounded surface (`#15181F` dark / `#FFFFFF` light) with subtle `1px` internal row dividers (cleaner and more editorial than heavy separate boxes).
      * Each row has:
        * Left column (`74px` fixed): crisp mono timestamp (`2:56 AM`) + tiny app tag underneath (`chrome`, `terminal`).
        * Center column (flex `1`): clean readable transcript text (`13.5px`, `1.5` line height), plus subtle amber/crimson inline pill only if `cancelled`, `failed`, or `raw_only`.
        * **Right Hover-Reveal Action Bar:** Hidden when idle so the page breathes; smoothly fades in on row mouse-hover (`enterEvent`/`leaveEvent`) showing:
          1. **Play Audio (`▶`)** — plays the saved local `.wav` via `sounddevice` (toggles to `■` while playing).
          2. **Copy (`⧉`)** — copies cleaned text and flashes `✓` for 1.2s.
          3. **Three-Dot Menu (`⋯`)** — **Retry Transcription**, **Copy Cleaned**, **Copy Raw Parakeet Output**, **Delete Entry**.
  * **Right Compact Metrics Column (`240px` fixed width):**
    * **Productivity Card** (clean surface, generous `20px` padding):
      * **Total Words** (e.g., `12.4K` `total words`) — persisted in a `lifetime_stats` SQLite table so totals never reset when 48-hour entries expire!
      * **Average Pace** (e.g., `152` `wpm`) — calculated from `(word_count / (duration_ms / 60000))` across valid dictations.
      * **Active Streak** (e.g., `3` `day streak`) — consecutive calendar days with at least one dictation.
    * **Quick Engine Status Card:** Shows `Parakeet v3 · RTX 4060` + `Groq Cleanup · Active` + one-click **Start Dictation** button.

### 2.3 Dictionary View (Manual + Auto-Learned + File Import)
* **Header:** `Dictionary` title on the left; **`Import`** (secondary button) and **`Add new`** (primary accent button) on the top right.
* **Filter Tabs:** `All` · `Custom` · `Auto-Learned` with crisp underline active indicator + inline search box.
* **File Import Dialog (`Import` button):**
  * Supports **`.txt`** (one word/phrase per line or comma-separated), **`.csv`** (reads first column or `word` header), and **`.json`** (list of strings or objects with `word` key).
  * Deduplicates case-insensitively, preserves casing, shows a crisp confirmation toast (`Imported 24 words · 3 duplicates skipped`), and refreshes immediately.
* **Clean Divided Word List:**
  * Shows each word with a subtle gold sparkle glyph (`✦`) next to `Auto-Learned` entries.
  * Hovering a row reveals **Pin to Custom** (for auto-learned words) and **Delete** icon buttons.

### 2.4 Settings Modal / View (Clean Two-Pane Modal with Smooth Animated Toggle Switches)
Build a custom **`SmoothToggleSwitch(QAbstractButton)`** using `QPainter` + `QPropertyAnimation` (pill track + sliding circular thumb, 160 ms ease-out) so every setting feels tactile and native.

Left Settings Sidebar sections:
1. **General:**
   * **Shortcuts:** Summary row + `Change` button opening the clean **Shortcuts** panel (our core 4–5 bindings: **Hold to Talk**, **Single Toggle**, **Cancel Recording (`Esc`)**, **Copy Last Transcription**, **Open Cadence**, plus **Reset to defaults**).
   * **Microphone:** Live dropdown / selector listing every Windows input device (headsets, USB mics, array mics) + `Auto-detect (System Default)` — switching applies immediately without restarting Cadence!
   * **Theme:** `Studio Obsidian (Dark)` / `Warm Ivory (Light)` — switches the entire app live.
2. **System:**
   * **Launch app at login:** `SmoothToggleSwitch` (**default ON**). Writes/removes `Cadence` in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` pointing to `run_cadence.bat` (or `Cadence.exe` when compiled).
   * **Dictation & notification sounds:** `SmoothToggleSwitch` (**default ON**). Plays a gentle, pleasant synthesized acoustic cue (`cadence/core/sounds.py` — soft 140 ms sine-envelope marimba-like pop via `sounddevice`, low-moderate volume `0.18`, never harsh):
     * *Start listening:* soft rising two-note pop (`520 Hz -> 680 Hz`).
     * *Done / Pasted:* crisp subtle warm chime (`660 Hz -> 880 Hz`).
     * *Cancel / Error:* soft muted low tap (`320 Hz`).
   * **Floating pill mode:** Toggle between **Dynamic Live Wave** (moves with voice) and **Static Flat Bar** (calm minimal flat capsule while recording/idle).
   * **Restore clipboard after paste:** `SmoothToggleSwitch` (**default ON**).
3. **Engine & AI:**
   * Local Parakeet v3 folder & live GPU status (`CUDAExecutionProvider` indicator).
   * Groq Base URL, Model (`openai/gpt-oss-20b`), masked **API Key** input (`EchoMode.Password`), Auto-learn dictionary toggle, and 48-hour retention spinner.
4. **Account:**
   * **Display Name** (e.g. `Sohan`) — immediately updates `"Welcome back, {name}"` on Home.
   * **First-Run Onboarding:** If `user_name` is blank on a brand-new install, show a minimal 1-field modal (`"What should Cadence call you?"`) so future users get a personalized welcome automatically.
5. **Team & Plans / Billing:**
   * Clean, minimal card reading:
     * **Cadence Personal — Free for Everything**
     * *"100% local GPU transcription, unlimited dictations, zero subscriptions."*
     * Secondary quiet card: *"Team & Cloud Sync — Future Edition (Currently Disabled)"* (clean placeholder ready if ever commercialized later).

---

## 3. Floating Capsule Pill Upgrade (`cadence/ui/pill.py`)

* Compact matte obsidian capsule (`248×42px` in recording mode, `260×44px` for brief status toasts) anchored cleanly at bottom-center (`24px` above taskbar) with `WS_EX_NOACTIVATE` so it **never** steals focus.
* **Interactive Controls on the Pill:**
  * Left: subtle circular `×` button (cancels recording, saves audio to Recent for 3-dot Retry).
  * Center:
    * In **Dynamic Wave** mode: 16 silky smooth, center-weighted rounded bars animated at 60 FPS with exponential smoothing (`#F3F2EE` / `#D8A85A` glow-free matte bars).
    * In **Static Flat** mode: sleek flat horizontal bar / subtle progress pulse with zero jitter.
  * Right: subtle circular `✓` button (in Toggle mode, clicking `✓` stops & transcribes immediately).
* **Smooth Transitions:** `140ms` `OutCubic` opacity fade-in and fade-out. Auto-hides completely when idle (unless user enables "Always show subtle static bar").

---

## 4. Performance, Startup & Terminal Polish

1. **Instant Perceived Startup:**
   * Defer heavy imports (`onnx_asr`, `onnxruntime`) inside the background warmup thread so the Qt window, tray icon, and Win32 hotkey hook appear in **under 1 second** on launch.
2. **Faster Cleanup & End-to-End Pipeline:**
   * In `cadence/core/cleaner.py`, pass `"reasoning_effort": "low"` when calling `openai/gpt-oss-20b` (with automatic retry without that field if the endpoint ever rejects it) to keep Groq cleanup under ~0.3–0.5s.
   * Write the 48-hour `.wav` backup asynchronously while passing the in-memory `float32` audio array directly to Parakeet v3 so disk I/O never blocks transcription.
3. **Terminal Pasting Verification:**
   * Verify `cadence/core/injector.py` cleanly detects `WindowsTerminal.exe`, `powershell.exe`, `pwsh.exe`, `cmd.exe`, `Code.exe`, and `Cursor.exe`, sends `Ctrl+Shift+V` (with `Shift+Insert` option if needed), and logs `send_input_sent` cleanly.

---

## 5. Automated Verification Checklist (Must All Pass Before Finishing)

1. `python -m py_compile` passes across all modules in `cadence/` and `tests/`.
2. `python -m unittest discover -s tests -v` passes **all existing 7 tests + new tests** covering:
   * Lifetime stats (`total_words`, `avg_wpm`, `day_streak`) surviving 48-hour transcript purge.
   * Dictionary file importer (`.txt`, `.csv`, `.json`) with case-insensitive deduplication.
   * Synthesized sound generator (`sounds.py`) producing valid low-amplitude audio buffers without crashing.
   * Windows startup registry helper (mocked/verified cleanly).
   * Theme switching (Dark Obsidian & Warm Ivory QSS generation).
3. Launch Cadence cleanly, confirm `cadence.log` shows:
   * `keyboard hook installed` (nonzero `hook_id`),
   * `CUDAExecutionProvider` active after background warmup,
   * zero Qt stylesheet warnings or unhandled exceptions,
   * saved `llm_api_key` untouched.
