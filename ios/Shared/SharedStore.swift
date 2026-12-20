import Foundation
import UIKit

/// Cross-process hand-off between the Cadence app and its keyboard extension.
///
/// Primary channel: the App Group container (`group.com.cadence.voice`) via
/// `UserDefaults(suiteName:)` plus a JSON file. Free Apple IDs re-signed by
/// Sideloadly can strip custom App Groups, so a `UIPasteboard` marker is written
/// too and read as a graceful fallback. Nothing here is ever sent off-device.
final class SharedStore {
    static let shared = SharedStore()

    static let appGroupID = "group.com.cadence.voice"
    static let pendingKey = "pending_dictation"
    static let lastKey = "last_transcript"

    private let marker = "CADENCE_PENDING:"
    private let defaults: UserDefaults
    private let containerURL: URL?

    var hasAppGroup: Bool { containerURL != nil }

    private init() {
        self.defaults = UserDefaults(suiteName: Self.appGroupID) ?? .standard
        self.containerURL = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: Self.appGroupID
        )
    }

    private var pendingFileURL: URL? {
        containerURL?.appendingPathComponent("pending_dictation.json")
    }

    private var lastFileURL: URL? {
        containerURL?.appendingPathComponent("last_transcript.txt")
    }

    // MARK: - Pending dictation (app -> keyboard)

    func writePending(text: String) {
        let pending = PendingDictation(text: text)
        if let data = try? JSONEncoder().encode(pending) {
            defaults.set(data, forKey: Self.pendingKey)
            defaults.synchronize()
            if let url = pendingFileURL {
                try? data.write(to: url, options: .atomic)
            }
        }
        // Fallback channel if the App Group is unavailable after Sideloadly re-signs.
        UIPasteboard.general.string = marker + text
    }

    func readPending() -> PendingDictation? {
        if let data = defaults.data(forKey: Self.pendingKey),
           let pending = try? JSONDecoder().decode(PendingDictation.self, from: data) {
            return pending
        }
        if let url = pendingFileURL,
           let data = try? Data(contentsOf: url),
           let pending = try? JSONDecoder().decode(PendingDictation.self, from: data) {
            return pending
        }
        if let clip = UIPasteboard.general.string, clip.hasPrefix(marker) {
            let text = String(clip.dropFirst(marker.count))
            if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return PendingDictation(text: text)
            }
        }
        return nil
    }

    func clearPending() {
        defaults.removeObject(forKey: Self.pendingKey)
        defaults.synchronize()
        if let url = pendingFileURL {
            try? FileManager.default.removeItem(at: url)
        }
        if let clip = UIPasteboard.general.string, clip.hasPrefix(marker) {
            UIPasteboard.general.string = ""
        }
    }

    // MARK: - Last transcript (for the "Paste last" chip)

    func writeLast(_ text: String) {
        defaults.set(text, forKey: Self.lastKey)
        defaults.synchronize()
        if let url = lastFileURL {
            try? text.write(to: url, atomically: true, encoding: .utf8)
        }
    }

    func readLast() -> String? {
        if let text = defaults.string(forKey: Self.lastKey), !text.isEmpty {
            return text
        }
        if let url = lastFileURL, let text = try? String(contentsOf: url, encoding: .utf8), !text.isEmpty {
            return text
        }
        if let clip = UIPasteboard.general.string, clip.hasPrefix(marker) {
            let text = String(clip.dropFirst(marker.count))
            if !text.isEmpty { return text }
        }
        return nil
    }
}
