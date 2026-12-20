import Combine
import Foundation

/// One user dictionary row. Two modes mirror the desktop:
/// `Single Word` or `Correct a Spelling` (`When heard -> Write as`).
struct DictionaryEntry: Codable, Identifiable, Equatable {
    enum Kind: String, Codable, CaseIterable, Identifiable {
        case singleWord = "Single Word"
        case spelling = "Correct a Spelling"

        var id: String { rawValue }
    }

    var id: UUID = UUID()
    var kind: Kind = .singleWord
    var word: String
    var heard: String = ""
    var createdAt: Date = Date()

    /// What the ASR is expected to produce for this row.
    var heardValue: String {
        kind == .spelling ? heard : word
    }

    var display: String {
        kind == .spelling ? "\(heard) → \(word)" : word
    }
}

/// User dictionary persisted in the App Group so the keyboard could read it
/// too, plus the 6 generic starter words seeded on a fresh install.
final class DictionaryStore: ObservableObject {
    static let starterWords = ["Cadence", "GitHub", "Figma", "WhatsApp", "Google Meet", "YouTube"]

    @Published private(set) var entries: [DictionaryEntry] = []

    private let defaults: UserDefaults
    private let storageKey = "user_dictionary_v1"
    private let seededKey = "starter_words_seeded_v1"

    init() {
        self.defaults = UserDefaults(suiteName: SharedStore.appGroupID) ?? .standard
        if let data = defaults.data(forKey: storageKey),
           let saved = try? JSONDecoder().decode([DictionaryEntry].self, from: data) {
            self.entries = saved
        }
        seedStarterWordsIfNeeded()
    }

    private func seedStarterWordsIfNeeded() {
        guard !defaults.bool(forKey: seededKey) else { return }
        let existing = Set(entries.map { $0.word.lowercased() })
        for word in Self.starterWords where !existing.contains(word.lowercased()) {
            entries.append(DictionaryEntry(kind: .singleWord, word: word))
        }
        defaults.set(true, forKey: seededKey)
        save()
    }

    func add(word: String, kind: DictionaryEntry.Kind, heard: String = "") {
        let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let entry = DictionaryEntry(
            kind: kind,
            word: trimmed,
            heard: kind == .spelling ? heard.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
        )
        entries.append(entry)
        save()
    }

    func update(_ entry: DictionaryEntry) {
        guard let index = entries.firstIndex(where: { $0.id == entry.id }) else { return }
        entries[index] = entry
        save()
    }

    func delete(_ entry: DictionaryEntry) {
        entries.removeAll { $0.id == entry.id }
        save()
    }

    /// Apply user corrections (longest phrase first) before and after LLM cleanup.
    func applyCorrections(to text: String) -> String {
        var out = text
        for entry in entries.sorted(by: { $0.heardValue.count > $1.heardValue.count }) {
            let heard = entry.heardValue.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !heard.isEmpty else { continue }
            out = out.replacingOccurrences(of: heard, with: entry.word, options: [.caseInsensitive])
        }
        return out
    }

    var promptTerms: [String] {
        entries.map { $0.word }.filter { !$0.isEmpty }
    }

    private func save() {
        if let data = try? JSONEncoder().encode(entries) {
            defaults.set(data, forKey: storageKey)
            defaults.synchronize()
        }
    }
}
