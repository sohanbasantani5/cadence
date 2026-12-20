import Foundation

enum TranscriptionError: LocalizedError {
    case missingKey
    case server(String)
    case empty

    var errorDescription: String? {
        switch self {
        case .missingKey: return "Add your Groq API key in Settings first."
        case .server(let message): return "Transcription failed: \(message)"
        case .empty: return "No speech detected."
        }
    }
}

/// Groq Whisper transcription with verbose_json segment filtering.
struct TranscriptionService {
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
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let message = String(data: data, encoding: .utf8) ?? "HTTP error"
            throw TranscriptionError.server(Self.shortMessage(message))
        }

        let decoded = try JSONDecoder().decode(VerboseResponse.self, from: data)
        let text = Self.filterSegments(decoded)
        let cleaned = SilenceHallucinations.strip(text)
        guard !cleaned.isEmpty else { throw TranscriptionError.empty }
        return cleaned
    }

    // MARK: - Segment filtering

    private static func filterSegments(_ response: VerboseResponse) -> String {
        guard let segments = response.segments else { return response.text }
        let kept = segments.compactMap { segment -> String? in
            if let noSpeech = segment.no_speech_prob, noSpeech > 0.65 { return nil }
            if let logProb = segment.avg_logprob, logProb < -1.0 { return nil }
            return segment.text
        }
        let joined = kept.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        return joined.isEmpty ? "" : joined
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
