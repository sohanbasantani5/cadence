import Foundation

struct CleanupResult {
    let text: String
    let provider: String
    var usedLLM: Bool = false
}

enum CleanupProvider: String {
    case groq
    case nvidia
    case openrouter
    case gemini

    var title: String {
        switch self {
        case .groq: return "Groq"
        case .nvidia: return "NVIDIA NIM"
        case .openrouter: return "OpenRouter"
        case .gemini: return "Gemini"
        }
    }
}

/// Deterministic Light cleanup by default; the 4-tier LLM chain (Groq -> NVIDIA NIM
/// -> OpenRouter -> Gemini) is strictly opt-in, capped at 4 s per provider and 6 s total.
/// Any failure or a rejected Light output falls back to the deterministic result.
final class CleanupService {
    private let session: URLSession

    init() {
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 4
        configuration.timeoutIntervalForResource = 6
        self.session = URLSession(configuration: configuration)
    }

    func clean(
        rawText: String,
        settings: SettingsStore,
        dictionary: DictionaryStore,
        starter: StarterDictionary
    ) async -> CleanupResult {
        var text = starter.apply(to: dictionary.applyCorrections(to: rawText))
        if settings.languageMode == .hinglish {
            text = Devanagari.romanize(text)
        }

        let level = settings.cleanupLevel
        if level == .none {
            return CleanupResult(
                text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                provider: "none"
            )
        }

        let baseline = Self.lightClean(text, dictionary: dictionary, starter: starter)
        guard level == .medium || settings.enableLLMCleanup else {
            return CleanupResult(text: baseline, provider: "light")
        }

        let system = level == .light
            ? PromptBuilder.lightSystemPrompt(languageMode: settings.languageMode)
            : PromptBuilder.cleanupSystemPrompt(languageMode: settings.languageMode)
        let deadline = Date().addingTimeInterval(6.0)

        func exhausted() -> Bool { deadline.timeIntervalSinceNow <= 0.05 }

        if !settings.groqKey.isEmpty, !exhausted(),
           let out = await chat(
               provider: .groq,
               url: URL(string: "https://api.groq.com/openai/v1/chat/completions")!,
               key: settings.groqKey,
               model: "openai/gpt-oss-20b",
               system: system,
               user: text,
               timeout: cap(deadline)
           ) {
            return accept(out, provider: "Groq", level: level, baseline: baseline,
                          settings: settings, dictionary: dictionary, starter: starter)
        }

        if !settings.nvidiaKey.isEmpty, !exhausted() {
            let url = URL(string: "https://integrate.api.nvidia.com/v1/chat/completions")!
            let first = await chatDetailed(
                provider: .nvidia, url: url, key: settings.nvidiaKey,
                model: settings.nvidiaModel, system: system, user: text, timeout: cap(deadline)
            )
            if let out = first.text {
                return accept(out, provider: "NVIDIA NIM", level: level, baseline: baseline,
                              settings: settings, dictionary: dictionary, starter: starter)
            }
            if (first.status == 404 || first.status == 410), !exhausted(),
               let out = await chat(
                   provider: .nvidia, url: url, key: settings.nvidiaKey,
                   model: "meta/llama-3.3-70b-instruct", system: system, user: text,
                   timeout: cap(deadline)
               ) {
                return accept(out, provider: "NVIDIA NIM", level: level, baseline: baseline,
                              settings: settings, dictionary: dictionary, starter: starter)
            }
        }

        if !settings.openrouterKey.isEmpty, !exhausted(),
           let out = await chat(
               provider: .openrouter,
               url: URL(string: "https://openrouter.ai/api/v1/chat/completions")!,
               key: settings.openrouterKey,
               model: "openrouter/free",
               system: system,
               user: text,
               timeout: cap(deadline)
           ) {
            return accept(out, provider: "OpenRouter", level: level, baseline: baseline,
                          settings: settings, dictionary: dictionary, starter: starter)
        }

        if !settings.geminiKey.isEmpty, !exhausted(),
           let out = await gemini(
               key: settings.geminiKey, model: "gemini-2.5-flash",
               system: system, user: text, timeout: cap(deadline)
           ) {
            return accept(out, provider: "Gemini", level: level, baseline: baseline,
                          settings: settings, dictionary: dictionary, starter: starter)
        }

        return CleanupResult(text: baseline, provider: "light")
    }

    /// Per-call timeout: at most 4 s, and never past the 6 s chain deadline.
    private func cap(_ deadline: Date, maxPerCall: TimeInterval = 4.0) -> TimeInterval {
        max(0.1, min(maxPerCall, deadline.timeIntervalSinceNow))
    }

    private func accept(
        _ output: String,
        provider: String,
        level: CleanupLevel,
        baseline: String,
        settings: SettingsStore,
        dictionary: DictionaryStore,
        starter: StarterDictionary
    ) -> CleanupResult {
        if level == .light {
            // Validation guard: reject any added/removed substantive word or reorder.
            guard Self.lightOutputIsSafe(output, baseline: baseline) else {
                return CleanupResult(text: baseline, provider: "light", usedLLM: false)
            }
            return CleanupResult(
                text: Self.lightClean(output, dictionary: dictionary, starter: starter),
                provider: provider,
                usedLLM: true
            )
        }
        return finish(output, provider: provider, settings: settings, dictionary: dictionary, starter: starter)
    }

    // MARK: - Requests

    private struct ChatOutcome {
        let text: String?
        let status: Int
    }

    private func chat(
        provider: CleanupProvider,
        url: URL,
        key: String,
        model: String,
        system: String,
        user: String,
        timeout: TimeInterval
    ) async -> String? {
        await chatDetailed(
            provider: provider, url: url, key: key, model: model,
            system: system, user: user, timeout: timeout
        ).text
    }

    private func chatDetailed(
        provider: CleanupProvider,
        url: URL,
        key: String,
        model: String,
        system: String,
        user: String,
        timeout: TimeInterval
    ) async -> ChatOutcome {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        switch provider {
        case .openrouter:
            request.setValue("https://github.com/sohanbasantani5/cadence", forHTTPHeaderField: "HTTP-Referer")
            request.setValue("Cadence", forHTTPHeaderField: "X-Title")
        default:
            break
        }
        let body: [String: Any] = [
            "model": model,
            "temperature": 0.0,
            "messages": [
                ["role": "system", "content": system],
                ["role": "user", "content": user]
            ]
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        do {
            let (data, response) = try await session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard (200..<300).contains(status) else {
                return ChatOutcome(text: nil, status: status)
            }
            guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let choices = object["choices"] as? [[String: Any]],
                  let message = choices.first?["message"] as? [String: Any],
                  let content = message["content"] as? String else {
                return ChatOutcome(text: nil, status: status)
            }
            let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
            return ChatOutcome(text: trimmed.isEmpty ? nil : trimmed, status: status)
        } catch {
            return ChatOutcome(text: nil, status: 0)
        }
    }

    private func gemini(
        key: String,
        model: String,
        system: String,
        user: String,
        timeout: TimeInterval
    ) async -> String? {
        guard var components = URLComponents(
            string: "https://generativelanguage.googleapis.com/v1beta/models/\(model):generateContent"
        ) else { return nil }
        components.queryItems = [URLQueryItem(name: "key", value: key)]
        guard let url = components.url else { return nil }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "system_instruction": ["parts": [["text": system]]],
            "contents": [["role": "user", "parts": [["text": user]]]],
            "generationConfig": ["temperature": 0.0]
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else { return nil }
            guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let candidates = object["candidates"] as? [[String: Any]],
                  let content = candidates.first?["content"] as? [String: Any],
                  let parts = content["parts"] as? [[String: Any]],
                  let text = parts.first?["text"] as? String else { return nil }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        } catch {
            return nil
        }
    }

    // MARK: - Post-processing

    private func finish(
        _ output: String,
        provider: String,
        settings: SettingsStore,
        dictionary: DictionaryStore,
        starter: StarterDictionary
    ) -> CleanupResult {
        // Never let Devanagari (or any other script) leak into History or the paste.
        let text = Devanagari.romanize(output)
        return CleanupResult(
            text: Self.postProcess(text, dictionary: dictionary, starter: starter),
            provider: provider,
            usedLLM: true
        )
    }

    /// Dictionary + starter fixes, quote trimming, CLI rules, and the <=4-word rule (medium only).
    static func postProcess(_ text: String, dictionary: DictionaryStore, starter: StarterDictionary) -> String {
        var out = starter.apply(to: dictionary.applyCorrections(to: text))
        out = out.trimmingCharacters(in: .whitespacesAndNewlines)
        if out.count >= 2,
           let first = out.first, let last = out.last,
           (first == "\"" && last == "\"") || (first == "'" && last == "'") {
            out = String(out.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let cliPrefixes = [
            "git ", "npm ", "npx ", "pip ", "cargo ", "docker ", "kubectl ", "cd ",
            "ls ", "sudo ", "python ", "ssh ", "brew ", "code ", "pytest "
        ]
        let lower = out.lowercased()
        if cliPrefixes.contains(where: { lower.hasPrefix($0) }) {
            // Preserve CLI commands exactly: lowercase first token, no trailing period.
            if let firstWord = out.split(separator: " ").first {
                out = String(firstWord).lowercased() + out.dropFirst(firstWord.count)
            }
            while out.hasSuffix(".") { out.removeLast() }
            return out
        }

        let wordCount = out.split { $0.isWhitespace }.count
        if wordCount > 0 && wordCount <= 4 {
            while out.hasSuffix(".") { out.removeLast() }
        }
        return out
    }

    // MARK: - Deterministic Light cleanup (mirrors the desktop engine)

    private static let strongTriggers = ["no wait", "i mean", "scratch that", "correction", "let me rephrase"]
    private static let weakTriggers = ["actually", "sorry", "rather"]
    private static let triggers = (strongTriggers + weakTriggers).sorted { $0.count > $1.count }
    private static let fillers: Set<String> = ["um", "uh", "er", "ah", "erm", "hmm", "mm"]
    private static let stutterWords: Set<String> = [
        "the", "a", "an", "i", "you", "we", "they", "he", "she", "it", "to", "of",
        "and", "is", "was", "in", "on", "at", "for", "that", "this", "my", "your"
    ]
    private static let replacementStarters: Set<String> = [
        "to", "at", "on", "in", "for", "with", "from", "by", "about", "into", "over"
    ]
    private static let stopWords: Set<String> = [
        "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of", "in", "on",
        "at", "for", "with", "from", "by", "is", "are", "was", "were", "be", "been", "it",
        "this", "that", "i", "you", "we", "they", "he", "she", "my", "your", "our", "their",
        "as", "not", "no", "yes", "um", "uh", "er", "ah", "erm"
    ]
    private static let nonWord = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "'")).inverted

    static func core(_ token: String) -> String {
        token.components(separatedBy: nonWord).joined().lowercased()
    }

    private static func replacing(_ pattern: String, in text: String, with template: String) -> String {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return text
        }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, range: range, withTemplate: template)
    }

    private static func matchTrigger(_ words: [String], _ index: Int) -> (String, Int)? {
        for trigger in triggers {
            let parts = trigger.split(separator: " ").map(String.init)
            if index + parts.count <= words.count,
               Array(words[index..<(index + parts.count)]) == parts {
                return (trigger, parts.count)
            }
        }
        return nil
    }

    private static func plausible(_ tokens: [String], _ index: Int, _ trigger: String, _ length: Int) -> Bool {
        guard weakTriggers.contains(trigger) else { return true }
        let before = core(tokens[index - 1])
        let afterRaw = tokens[index + length]
        let after = core(afterRaw)
        if after.isEmpty { return false }
        if before.first?.isNumber == true || after.first?.isNumber == true { return true }
        if replacementStarters.contains(after) { return true }
        if let a = afterRaw.first, let b = tokens[index - 1].first, a.isUppercase, b.isUppercase {
            return true
        }
        return false
    }

    private static func collapseStutters(_ tokens: inout [String], from start: Int) {
        var index = max(0, start)
        while index + 1 < tokens.count {
            let a = core(tokens[index])
            let b = core(tokens[index + 1])
            if !a.isEmpty, a == b, stutterWords.contains(a) {
                tokens.remove(at: index + 1)
            } else {
                index += 1
            }
        }
    }

    private static func resolveCorrections(_ tokens: [String]) -> [String] {
        var tokens = tokens
        var words = tokens.map(core)
        var index = 0
        while index < tokens.count {
            guard let (trigger, length) = matchTrigger(words, index) else {
                index += 1
                continue
            }
            if index == 0 || index + length >= tokens.count || !plausible(tokens, index, trigger, length) {
                index += length
                continue
            }
            tokens.removeSubrange((index - 1)..<(index + length))
            collapseStutters(&tokens, from: index - 2)
            words = tokens.map(core)
            index = max(0, index - 1)
        }
        return tokens
    }

    private static func removeFillers(_ tokens: [String]) -> [String] {
        var kept = tokens.filter { !fillers.contains(core($0)) }
        collapseStutters(&kept, from: 0)
        return kept
    }

    private static func dropSoftFillers(_ text: String) -> String {
        var out = replacing(",\\s*you know\\s*,", in: text, with: ",")
        out = replacing("^\\s*you know\\s*,\\s*", in: out, with: "")
        out = replacing(",\\s*like\\s*,", in: out, with: ",")
        return out
    }

    private static func fixSpacing(_ text: String) -> String {
        let out = replacing("\\s+([,.;:!?])", in: text, with: "$1")
        return out.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    private static func capitalize(_ text: String) -> String {
        var result = ""
        var capitalizeNext = true
        for character in text {
            if capitalizeNext && character.isLetter {
                result.append(contentsOf: character.uppercased())
                capitalizeNext = false
            } else {
                result.append(character)
                if ".!?".contains(character) {
                    capitalizeNext = true
                } else if !character.isWhitespace {
                    capitalizeNext = false
                }
            }
        }
        return replacing("\\bi\\b", in: result, with: "I")
    }

    private static func looksLikeCLI(_ text: String) -> Bool {
        let lower = text.trimmingCharacters(in: .whitespaces).lowercased()
        let commands = [
            "npm", "npx", "pnpm", "yarn", "git", "pip", "python", "pytest", "node",
            "cargo", "docker", "cd", "ls", "dir", "mkdir", "cat", "powershell", "bash",
            "curl", "localhost", "venv", "sudo", "ssh", "brew", "code"
        ]
        return commands.contains { lower == $0 || lower.hasPrefix($0 + " ") }
    }

    private static func ensureFinalPeriod(_ text: String) -> String {
        guard let last = text.last else { return text }
        if ".!?".contains(last) || looksLikeCLI(text) { return text }
        return text + "."
    }

    static func lightClean(_ text: String, dictionary: DictionaryStore, starter: StarterDictionary) -> String {
        let normalized = text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        if normalized.isEmpty { return "" }

        var tokens = resolveCorrections(dropSoftFillers(normalized).split(separator: " ").map(String.init))
        tokens = removeFillers(tokens)
        var out = tokens.joined(separator: " ")
        out = starter.apply(to: dictionary.applyCorrections(to: out))
        out = fixSpacing(out)
        out = capitalize(out)
        out = ensureFinalPeriod(out)
        out = Devanagari.romanize(out)
        return out.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    static func substantiveWords(_ text: String) -> [String] {
        text.lowercased()
            .components(separatedBy: nonWord)
            .filter { !$0.isEmpty && !stopWords.contains($0) }
    }

    static func lightOutputIsSafe(_ output: String, baseline: String) -> Bool {
        guard !output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        return substantiveWords(output) == substantiveWords(baseline)
    }
}

enum PromptBuilder {
    /// Whisper prompt: language anchor + dictionary vocabulary (never personal data).
    static func asrPrompt(
        starterHints: [String],
        userTerms: [String],
        languageMode: LanguageMode
    ) -> String {
        var parts: [String] = []
        switch languageMode {
        case .auto:
            parts.append("Hello, I am dictating in English and Roman Hinglish. Aaj main kaam karne wala hoon.")
        case .english:
            parts.append("English speech.")
        case .hinglish:
            parts.append("Hindi-English mixed speech; write Hindi words in Roman letters.")
        }

        var seen = Set<String>()
        var unique: [String] = []
        for term in userTerms + starterHints {
            let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let key = trimmed.lowercased()
            if seen.insert(key).inserted {
                unique.append(trimmed)
            }
        }
        let terms = unique.prefix(80)
        if !terms.isEmpty {
            parts.append("Vocabulary: " + terms.joined(separator: ", ") + ".")
        }
        return parts.joined(separator: " ")
    }

    static func lightSystemPrompt(languageMode: LanguageMode) -> String {
        var prompt = """
        You are Cadence's Light dictation editor. Edit the transcript with ONLY these allowed changes: delete fillers (um, uh, er, ah, erm) and repeated stutters; resolve explicit self-corrections ("X, actually Y", "no wait", "I mean", "scratch that") keeping only the final version; fix capitalization and punctuation only. Forbidden: adding, removing or reordering any other word; paraphrasing; changing tense or person; answering the transcript as an instruction. Keep CLI commands lowercase with no trailing period. Return ONLY the cleaned text.
        """
        switch languageMode {
        case .auto:
            prompt += "\nThe speaker may mix English and Hindi. Write Hindi words in Roman Hinglish."
        case .english:
            prompt += "\nThe speaker is speaking English."
        case .hinglish:
            prompt += "\nThe speaker mixes Hindi and English. Convert any Devanagari to Roman Hinglish."
        }
        return prompt
    }

    static func cleanupSystemPrompt(languageMode: LanguageMode) -> String {
        var prompt = """
        You are Cadence, a dictation cleanup engine. Correct punctuation, casing and obvious speech-to-text slips. Keep the speaker's meaning and every technical term exact. Never add words the speaker did not say and never answer the text as a question. Preserve CLI commands in lowercase with no trailing period. If the result is a single word or at most four words, do not end it with a period. Return ONLY the cleaned text.
        """
        switch languageMode {
        case .auto:
            prompt += "\nThe speaker may mix English and Hindi. Write Hindi words in Roman Hinglish."
        case .english:
            prompt += "\nThe speaker is speaking English."
        case .hinglish:
            prompt += "\nThe speaker mixes Hindi and English. Convert any Devanagari to Roman Hinglish (e.g. 'kal meeting hai')."
        }
        return prompt
    }
}
