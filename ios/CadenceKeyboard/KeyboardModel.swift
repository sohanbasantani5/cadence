import Combine
import UIKit

/// Bridges the SwiftUI keyboard UI to the `UIInputViewController` text proxy,
/// and mirrors the app's background-listening state inside the keyboard.
@MainActor
final class KeyboardModel: ObservableObject {
    enum Panel: Equatable {
        case normal
        case listening
        case processing
    }

    weak var controller: UIInputViewController?

    @Published var isNumberPad = false
    @Published var isShifted = false
    @Published var pasteChip: String?
    @Published var hasFullAccess = true

    /// What the keyboard panel is showing: keys, in-place listening, or processing.
    @Published var panel: Panel = .normal
    @Published var levels: [Float] = Array(repeating: 0.08, count: 16)
    @Published var elapsed: TimeInterval = 0

    private var pollTimer: Timer?
    private var listeningStartedAt: Date?

    init(controller: UIInputViewController) {
        self.controller = controller
    }

    // MARK: - Editing

    func insert(_ text: String) {
        let value = isShifted ? text.uppercased() : text
        controller?.textDocumentProxy.insertText(value)
        if isShifted { isShifted = false }
    }

    func backspace() {
        controller?.textDocumentProxy.deleteBackward()
    }

    func returnKey() {
        controller?.textDocumentProxy.insertText("\n")
    }

    func space() {
        controller?.textDocumentProxy.insertText(" ")
    }

    func globe() {
        controller?.advanceToNextInputMode()
    }

    func dismissKeyboard() {
        controller?.dismissKeyboard()
    }

    func insertPasteChip() {
        guard let text = pasteChip else { return }
        controller?.textDocumentProxy.insertText(text)
        pasteChip = nil
    }

    // MARK: - In-keyboard dictation

    /// Mic: listen in place when the background session is alive, else bounce to the app.
    func startCadence() {
        if SharedStore.shared.hasRecentHeartbeat() {
            SharedStore.postDarwin(DarwinNotification.start)
            listeningStartedAt = Date()
            elapsed = 0
            panel = .listening
            startPolling()
        } else {
            open(URL(string: "cadence://record")!)
        }
    }

    /// Done: ask the app to stop, show Processing, then auto-insert when ready.
    func finishCadence() {
        guard panel == .listening else { return }
        SharedStore.postDarwin(DarwinNotification.stop)
        panel = .processing
    }

    /// Cancel: tell the app to discard and return to the keys immediately.
    func cancelCadence() {
        SharedStore.postDarwin(DarwinNotification.cancel)
        panel = .normal
        stopPolling()
    }

    /// Called on Darwin `state.changed`.
    func handleStateChanged() {
        pollBackground()
        checkPending()
    }

    private func startPolling() {
        stopPolling()
        let timer = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.pollBackground() }
        }
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    private func stopPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    private func pollBackground() {
        guard panel != .normal else {
            stopPolling()
            return
        }
        guard let state = SharedStore.shared.readBackgroundState() else { return }

        var buckets = state.levels
        while buckets.count < 16 { buckets.append(0.08) }
        levels = Array(buckets.suffix(16))

        if let started = state.startedAt ?? listeningStartedAt {
            elapsed = Date().timeIntervalSince(started)
        }

        switch panel {
        case .processing:
            if state.status == "ready" {
                insertPendingAutomatically()
                panel = .normal
                stopPolling()
            } else if state.status == "error" {
                panel = .normal
                stopPolling()
            }
        case .listening:
            if state.status == "error" {
                panel = .normal
                stopPolling()
            }
        case .normal:
            break
        }
    }

    /// Insert the finished transcript exactly once (UUID de-dup), keeping it for Paste last.
    private func insertPendingAutomatically() {
        guard let pending = SharedStore.shared.readPending(),
              !SharedStore.shared.wasConsumed(pending) else { return }
        controller?.textDocumentProxy.insertText(pending.text)
        SharedStore.shared.consumePending(pending)
        pasteChip = pending.text
    }

    // MARK: - Pending transcripts

    /// Insert a finished dictation at the cursor, then clear the shared buffer.
    func checkPending() {
        hasFullAccess = controller?.hasFullAccess ?? false
        // While the in-keyboard listening/processing panel is up, the poll handles insertion.
        guard panel == .normal else { return }
        if let pending = SharedStore.shared.readPending(), !SharedStore.shared.wasConsumed(pending) {
            controller?.textDocumentProxy.insertText(pending.text)
            SharedStore.shared.consumePending(pending)
            pasteChip = pending.text
            return
        }
        if let last = SharedStore.shared.readLast() {
            pasteChip = last
        } else if let clip = UIPasteboard.general.string,
                  !clip.isEmpty,
                  !clip.hasPrefix("CADENCE_PENDING:") {
            pasteChip = clip
        }
    }

    /// Open Cadence's Settings tab from the keyboard toolbar.
    func openSettings() {
        open(URL(string: "cadence://settings")!)
    }

    /// Open a deep link through the keyboard controller's modern responder-chain call.
    private func open(_ url: URL) {
        (controller as? KeyboardViewController)?.openCadenceURL(url)
    }
}
