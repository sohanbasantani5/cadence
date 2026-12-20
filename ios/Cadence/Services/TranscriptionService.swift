import Foundation

enum TranscriptionError: LocalizedError {
    case missingKey
    case server(String)
    case empty
    case noSpeech

    var errorDescription: String? {
        switch self {
        case .missingKey: return "Add your Groq API key in Settings first."
        case .server(let message): return "Transcription failed: \(message)"
        case .empty: return "No speech detected."
        case .noSpeech: return TranscriptionService.noSpeechDetected
        }
    }
}

/// Groq Whisper transcription with verbose_json segment filtering, script
/// sanitizing (Korean/Chinese/Cyrillic/... hallucinations) and a 429 retry on
/// the faster turbo model.
struct TranscriptionService {
    static let noSpeechDetected = "Didn't catch that — try speaking closer to the mic"
    static let turboModel = "whisper-large-v3-turbo"

    private let endpoint = URL(string: "https://api.groq.com/openai/v1/audio/transcriptions")!
    private let session: URLSession

    init() {
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 120
        configuration.timeoutIntervalForResource = 180
        self.session = URLSession(configuration: configuration)
    }

    func transcribe(
        audioURL: URL,
        apiKey: String,
        model: String,
        languageMode: LanguageMode,
        prompt: String
    ) async throws -> String {
        guard !apiKey.isEmpty else { throw TranscriptionError.missingKey }
        guard let audio = try? Data(contentsOf: audioURL), !audio.isEmpty else {
            throw TranscriptionError.empty
        }

        var (data, status) = try await perform(
            audio: audio, apiKey: apiKey, model: model,
            languageMode: languageMode, prompt: prompt
        )
        // 429 rate limit: retry once with the faster turbo model before erroring.
        if status == 429 && model != Self.turboModel {
            (data, status) = try await perform(
                audio: audio, apiKey: apiKey, model: Self.turboModel,
                languageMode: languageMode, prompt: prompt
            )
        }
        guard (200..<300).contains(status) else {
            let message = String(data: data, encoding: .utf8) ?? "HTTP error"
            throw TranscriptionError.server(Self.shortMessage(message))
        }

        let decoded = try JSONDecoder().decode(VerboseResponse.self, from: data)
        let filtered = SilenceHallucinations.strip(Self.filterSegments(decoded))
        // Zero Devanagari ever leaves this service.
        let romanized = Devanagari.romanize(filtered)
        if romanized.isEmpty || ScriptSanitizer.isDominatedByUnexpectedScript(romanized) {
            return Self.noSpeechDetected
        }
        return romanized
    }

    // MARK: - Request

    private func perform(
        audio: Data,
        apiKey: String,
        model: String,
        languageMode: LanguageMode,
        prompt: String
    ) async throws -> (Data, Int) {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        let boundary = "Cadence-\(UUID().uuidString)"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        func field(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n")
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n")
            body.append("\(value)\r\n")
        }

        field("model", model)
        field("temperature", "0.0")
        field("response_format", "verbose_json")
        if let language = languageMode.groqLanguage {
            field("language", language)
        }
        let trimmedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedPrompt.isEmpty {
            field("prompt", trimmedPrompt)
        }

        body.append("--\(boundary)\r\n")
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n")
        body.append("Content-Type: audio/wav\r\n\r\n")
        body.append(audio)
        body.append("\r\n--\(boundary)--\r\n")
        request.httpBody = body

        let (data, response) = try await session.data(for: request)
        return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
    }

    // MARK: - Segment filtering

    private static func filterSegments(_ response: VerboseResponse) -> String {
        guard let segments = response.segments else { return response.text }
        let kept = segments.compactMap { segment -> String? in
            if let noSpeech = segment.no_speech_prob, noSpeech > 0.50 { return nil }
            if let logProb = segment.avg_logprob, logProb < -0.90 { return nil }
            return segment.text
        }
        return kept.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func shortMessage(_ raw: String) -> String {
        if let data = raw.data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let error = object["error"] as? [String: Any],
           let message = error["message"] as? String {
            return message
        }
        return String(raw.prefix(160))
    }
}

private struct VerboseResponse: Decodable {
    let text: String
    let segments: [Segment]?

    struct Segment: Decodable {
        let text: String
        let no_speech_prob: Double?
        let avg_logprob: Double?
    }
}

/// Rejects outputs dominated by scripts Cadence never asks for (Whisper
/// hallucinations on silence). Devanagari is handled by romanization instead.
enum ScriptSanitizer {
    private static let unexpectedRanges: [ClosedRange<UInt32>] = [
        0x1100...0x11FF, 0x3130...0x318F, 0xAC00...0xD7A3, // Hangul
        0x3400...0x4DBF, 0x4E00...0x9FFF,                  // Han
        0x3040...0x309F,                                  // Hiragana
        0x30A0...0x30FF,                                  // Katakana
        0x0400...0x04FF,                                  // Cyrillic
        0x0590...0x05FF,                                  // Hebrew
        0x0600...0x06FF, 0x0750...0x077F,                  // Arabic
        0x0E00...0x0E7F                                   // Thai
    ]

    static func isUnexpected(_ scalar: Unicode.Scalar) -> Bool {
        unexpectedRanges.contains { $0.contains(scalar.value) }
    }

    /// True when more than 15 % of the letters are from an unexpected script.
    static func isDominatedByUnexpectedScript(_ text: String) -> Bool {
        let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        guard !letters.isEmpty else { return false }
        let unexpected = letters.filter(isUnexpected).count
        return Double(unexpected) / Double(letters.count) > 0.15
    }
}

/// Strip the classic silence-outro hallucinations Whisper emits on quiet audio.
enum SilenceHallucinations {
    private static let exactMatches: Set<String> = [
        "you", "...", "thank you.", "thanks.", "thank you for watching.",
        "thanks for watching!", "please subscribe.", "subtitles by the amara.org community"
    ]

    private static let suffixes = [
        "thank you for watching.",
        "thanks for watching.",
        "please subscribe.",
        "subtitles by the amara.org community"
    ]

    static func strip(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if exactMatches.contains(lower) { return "" }
        for suffix in suffixes where lower.hasSuffix(suffix) {
            let cut = trimmed.dropLast(suffix.count)
            return cut.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return trimmed
    }
}

extension Data {
    mutating func append(_ string: String) {
        if let data = string.data(using: .utf8) {
            append(data)
        }
    }
}
