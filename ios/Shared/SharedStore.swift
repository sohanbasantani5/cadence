import Foundation
import UIKit

/// Darwin notification names shared by the app and the keyboard extension.
enum DarwinNotification {
    static let start = "com.cadence.voice.cmd.start"
    static let stop = "com.cadence.voice.cmd.stop"
    static let cancel = "com.cadence.voice.cmd.cancel"
    static let stateChanged = "com.cadence.voice.state.changed"
}

/// Live background-listening status written by the app, read by the keyboard.
struct BackgroundState {
    let status: String
    let timestamp: Date
    let startedAt: Date?
    let levels: [Float]
    let active: Bool

    var age: TimeInterval { Date().timeIntervalSince(timestamp) }
}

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

    private enum Keys {
        static let backgroundStatus = "background_status"
        static let backgroundStatusAt = "background_status_at"
        static let backgroundStartedAt = "background_started_at"
        static let backgroundLevels = "background_levels"
        static let backgroundActive = "background_active"
        static let lastAlive = "last_alive_timestamp"
        static let consumedPending = "consumed_pending_ids"
    }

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

    private var backgroundFileURL: URL? {
        containerURL?.appendingPathComponent("background_state.json")
    }

    // MARK: - Darwin notifications

    static func postDarwin(_ name: String) {
        CFNotificationCenterPostNotification(
            CFNotificationCenterGetDarwinNotifyCenter(),
            CFNotificationName(name as CFString),
            nil,
            nil,
            true
        )
    }

    // MARK: - Pending dictation (app -> keyboard)

    @discardableResult
    func writePending(text: String) -> PendingDictation {
        let pending = PendingDictation(text: text)
        if let data = try? JSONEncoder().encode(pending) {
            defaults.set(data, forKey: Self.pendingKey)
            defaults.synchronize()
            if let url = pendingFileURL {
                try? data.write(to: url, options: .atomic)
            }
        }
        // Fallback channel if the App Group is unavailable after Sideloadly re-signs.
        // The id travels with the text so the keyboard can de-duplicate it.
        UIPasteboard.general.string = marker + pending.id.uuidString + "|" + text
        return pending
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
            let payload = String(clip.dropFirst(marker.count))
            let parts = payload.split(separator: "|", maxSplits: 1).map(String.init)
            if parts.count == 2, let id = UUID(uuidString: parts[0]) {
                return PendingDictation(id: id, text: parts[1])
            }
            if !payload.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return PendingDictation(text: payload)
            }
        }
        return nil
    }

    /// True when this exact transcript was already inserted by the keyboard.
    func wasConsumed(_ pending: PendingDictation) -> Bool {
        let ids = defaults.stringArray(forKey: Keys.consumedPending) ?? []
        return ids.contains(pending.id.uuidString)
    }

    /// Mark a transcript as inserted (UUID de-dup) and clear the pending slot.
    func consumePending(_ pending: PendingDictation) {
        if readPending()?.id == pending.id {
            clearPending()
        }
        var ids = defaults.stringArray(forKey: Keys.consumedPending) ?? []
        ids.append(pending.id.uuidString)
        defaults.set(Array(ids.suffix(20)), forKey: Keys.consumedPending)
        defaults.synchronize()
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
            let payload = String(clip.dropFirst(marker.count))
            let parts = payload.split(separator: "|", maxSplits: 1).map(String.init)
            let text = parts.count == 2 ? parts[1] : payload
            if !text.isEmpty { return text }
        }
        return nil
    }

    // MARK: - Background listening state (app -> keyboard)

    func setBackgroundActive(_ active: Bool) {
        defaults.set(active, forKey: Keys.backgroundActive)
        defaults.synchronize()
        if active {
            writeHeartbeat()
        } else {
            writeBackground(status: "idle", levels: [], startedAt: nil)
        }
    }

    func isBackgroundActive() -> Bool {
        defaults.bool(forKey: Keys.backgroundActive)
    }

    func writeHeartbeat() {
        defaults.set(Date().timeIntervalSince1970, forKey: Keys.lastAlive)
        defaults.synchronize()
    }

    func lastAlive() -> Date? {
        if let stamp = defaults.object(forKey: Keys.lastAlive) as? Double {
            return Date(timeIntervalSince1970: stamp)
        }
        if let url = backgroundFileURL,
           let data = try? Data(contentsOf: url),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let stamp = object["last_alive"] as? Double {
            return Date(timeIntervalSince1970: stamp)
        }
        return nil
    }

    /// True when the app wrote a heartbeat recently enough to accept a command.
    func hasRecentHeartbeat(maxAge: TimeInterval = 10) -> Bool {
        guard let alive = lastAlive() else { return false }
        return Date().timeIntervalSince(alive) < maxAge
    }

    func writeBackground(status: String, levels: [Float], startedAt: Date?) {
        let now = Date()
        defaults.set(status, forKey: Keys.backgroundStatus)
        defaults.set(now.timeIntervalSince1970, forKey: Keys.backgroundStatusAt)
        defaults.set(now.timeIntervalSince1970, forKey: Keys.lastAlive)
        defaults.set(levels.map { Double($0) }, forKey: Keys.backgroundLevels)
        if let startedAt {
            defaults.set(startedAt.timeIntervalSince1970, forKey: Keys.backgroundStartedAt)
        } else {
            defaults.removeObject(forKey: Keys.backgroundStartedAt)
        }
        defaults.synchronize()
        if let url = backgroundFileURL {
            let payload: [String: Any] = [
                "status": status,
                "at": now.timeIntervalSince1970,
                "last_alive": now.timeIntervalSince1970,
                "levels": levels.map { Double($0) }
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload) {
                try? data.write(to: url, options: .atomic)
            }
        }
        Self.postDarwin(DarwinNotification.stateChanged)
    }

    func writeLevels(_ levels: [Float]) {
        defaults.set(levels.map { Double($0) }, forKey: Keys.backgroundLevels)
        defaults.synchronize()
    }

    func readBackgroundState() -> BackgroundState? {
        guard let status = defaults.string(forKey: Keys.backgroundStatus) else { return nil }
        let at = defaults.object(forKey: Keys.backgroundStatusAt) as? Double ?? 0
        let started = defaults.object(forKey: Keys.backgroundStartedAt) as? Double
        let numbers = defaults.array(forKey: Keys.backgroundLevels) as? [NSNumber] ?? []
        return BackgroundState(
            status: status,
            timestamp: Date(timeIntervalSince1970: at),
            startedAt: started.map { Date(timeIntervalSince1970: $0) },
            levels: numbers.map { Float($0.doubleValue) },
            active: defaults.bool(forKey: Keys.backgroundActive)
        )
    }
}

/// Retains a Darwin notification observer for the lifetime of the process.
final class DarwinObserver {
    private static var retained: [String: DarwinObserver] = [:]

    private let handlerBox: HandlerBox

    private init(handler: @escaping () -> Void) {
        self.handlerBox = HandlerBox(handler)
    }

    @discardableResult
    static func observe(_ name: String, handler: @escaping () -> Void) -> DarwinObserver {
        if let existing = retained[name] {
            existing.handlerBox.handler = handler
            return existing
        }
        let observer = DarwinObserver(handler: handler)
        retained[name] = observer
        let pointer = Unmanaged.passUnretained(observer).toOpaque()
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDarwinNotifyCenter(),
            pointer,
            { _, observer, _, _, _ in
                guard let observer else { return }
                let observed = Unmanaged<DarwinObserver>
                    .fromOpaque(UnsafeRawPointer(observer))
                    .takeUnretainedValue()
                DispatchQueue.main.async { observed.handlerBox.handler() }
            },
            CFNotificationName(name as CFString),
            nil,
            .deliverImmediately
        )
        return observer
    }
}

/// Mutable handler so a re-created view can replace the callback of the single
/// registered Darwin observer without leaving a dangling pointer.
final class HandlerBox {
    var handler: () -> Void

    init(_ handler: @escaping () -> Void) {
        self.handler = handler
    }
}
