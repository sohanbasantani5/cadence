import Combine
import UIKit

/// Bridges the SwiftUI keyboard UI to the `UIInputViewController` text proxy.
@MainActor
final class KeyboardModel: ObservableObject {
    weak var controller: UIInputViewController?

    @Published var isNumberPad = false
    @Published var isShifted = false
    @Published var pasteChip: String?
    @Published var hasFullAccess = true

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

    // MARK: - Dictation hand-off

    func startCadence() {
        open(URL(string: "cadence://record")!)
    }

    func openSettings() {
        open(URL(string: "cadence://settings")!)
    }

    /// Insert a finished dictation at the cursor, then clear the shared buffer.
    func checkPending() {
        hasFullAccess = controller?.hasFullAccess ?? false
        if let pending = SharedStore.shared.readPending() {
            controller?.textDocumentProxy.insertText(pending.text)
            SharedStore.shared.clearPending()
            pasteChip = nil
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

    /// Walk the responder chain to `openURL:` (keyboard extensions cannot use UIApplication directly).
    private func open(_ url: URL) {
        let selector = NSSelectorFromString("openURL:")
        var responder: UIResponder? = controller
        while let current = responder {
            if current.responds(to: selector) {
                _ = current.perform(selector, with: url)
                return
            }
            responder = current.next
        }
    }
}
