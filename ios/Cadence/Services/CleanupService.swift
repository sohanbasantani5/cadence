import Foundation

struct CleanupResult {
    let text: String
    let provider: String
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

/// 4-tier fallback cleanup: Groq -> NVIDIA NIM -> OpenRouter -> Gemini.
/// Each call is capped at 10 s, temperature 0, and a failure falls through
/// silently to the next provider. If all fail the locally corrected text ships.
final class CleanupService {
    private let session: URLSession

    init() {
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 10
        configuration.timeoutIntervalForResource = 10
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

        guard settings.cleanupEnabled else {
            return CleanupResult(
                text: Self.postProcess(text, dictionary: dictionary, starter: starter),
                provider: "off"
            )
        }

        let system = PromptBuilder.cleanupSystemPrompt(languageMode: settings.languageMode)

        if !settings.groqKey.isEmpty,
           let out = await chat(
               provider: .groq,
               url: URL(string: "https://api.groq.com/openai/v1/chat/completions")!,
               key: settings.groqKey,
               model: "openai/gpt-oss-20b",
               system: system,
               user: text
           ) {
            return finish(out, provider: "Groq", settings: settings, dictionary: dictionary, starter: starter)
        }

        if !settings.nvidiaKey.isEmpty {
            let url = URL(string: "https://integrate.api.nvidia.com/v1/chat/completions")!
            let first = await chatDetailed(
                provider: .nvidia, url: url, key: settings.nvidiaKey,
                model: settings.nvidiaModel, system: system, user: text
            )
            if let out = first.text {
                return finish(out, provider: "NVIDIA NIM", settings: settings, dictionary: dictionary, starter: starter)
            }
            if first.status == 404 || first.status == 410 {
                for fallbackModel in ["meta/llama-3.3-70b-instruct"] {
                    if let out = await chat(
                        provider: .nvidia, url: url, key: settings.nvidiaKey,
                        model: fallbackModel, system: system, user: text
                    ) {
                        return finish(out, provider: "NVIDIA NIM", settings: settings, dictionary: dictionary, starter: starter)
                    }
                }
            }
        }

        if !settings.openrouterKey.isEmpty,
           let out = await chat(
               provider: .openrouter,
               url: URL(string: "https://openrouter.ai/api/v1/chat/completions")!,
               key: settings.openrouterKey,
               model: "openrouter/free",
               system: system,
               user: text
           ) {
            return finish(out, provider: "OpenRouter", settings: settings, dictionary: dictionary, starter: starter)
        }

        if !settings.geminiKey.isEmpty,
           let out = await gemini(key: settings.geminiKey, model: "gemini-2.5-flash", system: system, user: text) {
            return finish(out, provider: "Gemini", settings: settings, dictionary: dictionary, starter: starter)
        }

        return finish(text, provider: "local", settings: settings, dictionary: dictionary, starter: starter)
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
        user: String
    ) async -> String? {
        await chatDetailed(provider: provider, url: url, key: key, model: model, system: system, user: user).text
    }

    private func chatDetailed(
        provider: CleanupProvider,
        url: URL,
        key: String,
        model: String,
        system: String,
        user: String
    ) async -> ChatOutcome {
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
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

    private func gemini(key: String, model: String, system: String, user: String) async -> String? {
        guard var components = URLComponents(
            string: "https://generativelanguage.googleapis.com/v1beta/models/\(model):generateContent"
        ) else { return nil }
        components.queryItems = [URLQueryItem(name: "key", value: key)]
        guard let url = components.url else { return nil }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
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
        var text = output
        if settings.languageMode == .hinglish {
            text = Devanagari.romanize(text)
        }
        return CleanupResult(
            text: Self.postProcess(text, dictionary: dictionary, starter: starter),
            provider: provider
        )
    }

    /// Dictionary + starter fixes, quote trimming, CLI rules, and the <=4-word rule.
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
            parts.append("The speaker may mix English with Hindi (Hinglish) written in Roman letters.")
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
