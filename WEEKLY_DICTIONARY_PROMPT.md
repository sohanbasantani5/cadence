# Weekly dictionary update for Cadence

Once a week, give the prompt below to an AI agent that **can search the web** (Muse AI, a coding agent with
search, Perplexity, ChatGPT or Gemini with browsing). It writes one text file. In Cadence open
**Dictionary > Import**, pick that file and press Import. Done in about a minute.

Why not automatic with an OpenRouter or NVIDIA key? Those models only know what they were trained on. They cannot
see this week's launches and they invent plausible-sounding names. A wrong name in your dictionary makes dictation
worse, so the weekly list must come from an agent that reads the web and gives sources.

How the file is read: one term per line. A line `heard -> written` becomes a spelling correction. No commas inside
a term (a comma splits it into two). Terms already in the dictionary are skipped, so importing every week is safe.

---

## The prompt (copy everything below this line)

You are building a vocabulary list for a voice-dictation app. Today's date is [TODAY]. Search the web and collect
terms that appeared or became popular in roughly the last 7 days. Use only terms you found on a real page; if you
cannot confirm a name or its exact spelling, leave it out. Never guess.

Cover these areas:
1. New AI models and versions (open-weight and hosted): exact names, with version numbers as the maker writes them.
2. Local-AI tooling: runtimes, quantization formats, GPU and NVIDIA releases, inference servers, UIs.
3. AI products, apps, agents and coding tools, and the companies behind them.
4. AI image, video and audio tools, and filmmaking and editing software features (effect names, plugins, codecs).
5. Developer tools, frameworks, libraries and commands released or updated this week.
6. Indian tech, startups and public figures in the news this week.
7. Words in these areas that speech recognition usually mishears. For those, add a correction line.

Output rules, strictly:
- Plain text, one term per line. Nothing else: no numbering, no bullets, no headings, no commentary.
- Write each term exactly as its maker spells and capitalises it (DeepSeek, GitHub, LoRA, gpt-oss, FP16).
- For a likely mishearing, write `how it sounds -> correct spelling`, for example `deep seek -> DeepSeek`.
- No commas inside a term. 40 to 120 lines. No duplicates. Skip generic English words.
- Do not include sources in the list.

Return only the list.

---

Tip: save the result as `dictionary_YYYY-MM-DD.txt` and import it. If you want the sources for your own checking,
ask for them in a separate message, not in the file.
