import AVFoundation
import Foundation

/// Keeps an idle-armed audio session alive so the keyboard can dictate without
/// leaving WhatsApp / Instagram, dispatches Darwin commands from the keyboard,
/// and writes live status + heartbeat + levels into the shared store.
///
/// Audio stops after 30 minutes of inactivity (reset by every dictation) and
/// can be stopped manually from Settings.
@MainActor
final class BackgroundSessionBridge {
    enum Status: String {
        case idle
        case listening
        case processing
        case ready
        case error
    }

    static let idleTimeout: TimeInterval = 1800

    private let onStart: @MainActor () -> Void
    private let onStop: @MainActor () -> Void
    private let onCancel: @MainActor () -> Void
    private let onActiveChanged: @MainActor (Bool) -> Void
    private let levelsProvider: @MainActor () -> [Float]

    private var heartbeatTimer: Timer?
    private var status: Status = .idle
    private var startedAt: Date?
    private var lastActivity = Date()
    private(set) var isActive = false

    init(
        onStart: @escaping @MainActor () -> Void,
        onStop: @escaping @MainActor () -> Void,
        onCancel: @escaping @MainActor () -> Void,
        onActiveChanged: @escaping @MainActor (Bool) -> Void = { _ in },
        levelsProvider: @escaping @MainActor () -> [Float]
    ) {
        self.onStart = onStart
        self.onStop = onStop
        self.onCancel = onCancel
        self.onActiveChanged = onActiveChanged
        self.levelsProvider = levelsProvider
    }

    /// Arm (idle) or stop the background audio session.
    func setActive(_ active: Bool) {
        if active {
            guard !isActive else { return }
            let session = AVAudioSession.sharedInstance()
            try? session.setCategory(
                .playAndRecord,
                mode: .default,
                options: [.defaultToSpeaker, .allowBluetooth, .mixWithOthers]
            )
            try? session.setActive(true)
            isActive = true
            status = .idle
            startedAt = nil
            lastActivity = Date()
            SharedStore.shared.setBackgroundActive(true)
            SharedStore.shared.writeBackground(status: Status.idle.rawValue, levels: [], startedAt: nil)
            startHeartbeat()
            onActiveChanged(true)
        } else {
            guard isActive else { return }
            isActive = false
            stopHeartbeat()
            status = .idle
            startedAt = nil
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            SharedStore.shared.setBackgroundActive(false)
            onActiveChanged(false)
        }
    }

    /// Register the Darwin command listeners (start / stop / cancel).
    func observeCommands() {
        DarwinObserver.observe(DarwinNotification.start) { [weak self] in
            Task { @MainActor in self?.handleStart() }
        }
        DarwinObserver.observe(DarwinNotification.stop) { [weak self] in
            Task { @MainActor in self?.handleStop() }
        }
        DarwinObserver.observe(DarwinNotification.cancel) { [weak self] in
            Task { @MainActor in self?.handleCancel() }
        }
    }

    /// Publish the pipeline state for the keyboard and reset the idle clock.
    func mark(_ status: Status, startedAt: Date? = nil) {
        guard isActive else { return }
        self.status = status
        if let startedAt { self.startedAt = startedAt }
        if status == .ready || status == .error || status == .idle {
            self.startedAt = nil
        }
        lastActivity = Date()
        SharedStore.shared.writeBackground(
            status: status.rawValue,
            levels: levelsProvider(),
            startedAt: self.startedAt
        )
    }

    // MARK: - Commands

    private func handleStart() {
        guard isActive else { return }
        lastActivity = Date()
        startedAt = Date()
        onStart()
    }

    private func handleStop() {
        guard isActive else { return }
        lastActivity = Date()
        onStop()
    }

    private func handleCancel() {
        guard isActive else { return }
        onCancel()
        mark(.idle)
    }

    // MARK: - Heartbeat + 30-minute idle shutdown

    private func startHeartbeat() {
        stopHeartbeat()
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
        RunLoop.main.add(timer, forMode: .common)
        heartbeatTimer = timer
    }

    private func stopHeartbeat() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = nil
    }

    private func tick() {
        guard isActive else { return }
        SharedStore.shared.writeHeartbeat()
        if status == .listening {
            SharedStore.shared.writeLevels(levelsProvider())
        }
        if Date().timeIntervalSince(lastActivity) >= Self.idleTimeout {
            setActive(false)
        }
    }
}
