import Combine
import Foundation

/// Recent dictations, persisted in the App Group container (max 50).
final class HistoryStore: ObservableObject {
    @Published private(set) var entries: [TranscriptEntry] = []

    private let defaults: UserDefaults
    private let storageKey = "transcript_history_v1"
    private let limit = 50

    init() {
        self.defaults = UserDefaults(suiteName: SharedStore.appGroupID) ?? .standard
        if let data = defaults.data(forKey: storageKey),
           let saved = try? JSONDecoder().decode([TranscriptEntry].self, from: data) {
            self.entries = saved
        }
    }

    func add(_ entry: TranscriptEntry) {
        entries.insert(entry, at: 0)
        if entries.count > limit {
            entries = Array(entries.prefix(limit))
        }
        save()
    }

    func delete(_ entry: TranscriptEntry) {
        entries.removeAll { $0.id == entry.id }
        if let path = entry.audioPath {
            try? FileManager.default.removeItem(atPath: path)
        }
        save()
    }

    func clear() {
        for entry in entries {
            if let path = entry.audioPath {
                try? FileManager.default.removeItem(atPath: path)
            }
        }
        entries = []
        save()
    }

    private func save() {
        if let data = try? JSONEncoder().encode(entries) {
            defaults.set(data, forKey: storageKey)
            defaults.synchronize()
        }
    }
}
