import Foundation

/// One finished dictation waiting for the keyboard to insert it at the cursor.
struct PendingDictation: Codable, Identifiable {
    var id: UUID = UUID()
    var text: String
    var createdAt: Date = Date()
}

/// The language handling modes from Cadence v3 desktop.
enum LanguageMode: String, CaseIterable, Codable, Identifiable {
    case auto = "English + Hinglish (Auto)"
    case english = "English only"
    case hinglish = "Hinglish priority"

    var id: String { rawValue }

    /// Value sent as the Groq `language` form field (nil = omit for auto-detect).
    var groqLanguage: String? {
        switch self {
        case .auto: return nil
        case .english: return "en"
        case .hinglish: return "hi"
        }
    }
}

/// A saved dictation shown in History.
struct TranscriptEntry: Codable, Identifiable, Equatable {
    var id: UUID = UUID()
    var text: String
    var date: Date = Date()
    var duration: Double = 0
    var audioPath: String?
    var engine: String = "Groq Whisper"
}
