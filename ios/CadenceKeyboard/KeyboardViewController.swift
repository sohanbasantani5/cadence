import SwiftUI
import UIKit

/// Custom keyboard extension. Hosts the SwiftUI keyboard and inserts the
/// finished dictation into the focused text field through `textDocumentProxy`.
final class KeyboardViewController: UIInputViewController {
    private var model: KeyboardModel!
    private var hosting: UIHostingController<KeyboardView>!
    private var pendingTimer: Timer?
    private var stateObserver: DarwinObserver?

    private typealias OpenURLOptionsFunction =
        @convention(c) (NSObject, Selector, NSURL, NSDictionary, UnsafeMutableRawPointer?) -> Void

    override func viewDidLoad() {
        super.viewDidLoad()

        let model = KeyboardModel(controller: self)
        model.hasFullAccess = hasFullAccess
        self.model = model

        let hosting = UIHostingController(rootView: KeyboardView(model: model))
        self.hosting = hosting
        addChild(hosting)
        view.addSubview(hosting.view)
        hosting.didMove(toParent: self)

        hosting.view.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            hosting.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            hosting.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            hosting.view.topAnchor.constraint(equalTo: view.topAnchor),
            hosting.view.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])

        // 48 toolbar + 4 x 44 keys + 4 x 9 spacing + 12 padding = 272.
        let height = view.heightAnchor.constraint(equalToConstant: 272)
        height.priority = .defaultHigh
        height.isActive = true

        hosting.view.backgroundColor = UIColor(red: 28 / 255, green: 26 / 255, blue: 24 / 255, alpha: 1)
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        model.checkPending()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        model.checkPending()

        // Lightweight pending-transcript poll while the keyboard is visible.
        let timer = Timer(timeInterval: 0.4, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.model.checkPending() }
        }
        RunLoop.main.add(timer, forMode: .common)
        pendingTimer = timer

        stateObserver = DarwinObserver.observe(DarwinNotification.stateChanged) { [weak self] in
            Task { @MainActor in self?.model.handleStateChanged() }
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        pendingTimer?.invalidate()
        pendingTimer = nil
        super.viewWillDisappear(animated)
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        model.hasFullAccess = hasFullAccess
    }

    /// Open a `cadence://` deep link from the keyboard on iOS 18+.
    ///
    /// The old one-argument `openURL:` selector is ignored on modern iOS. The
    /// options/completionHandler variant still works through the responder chain:
    /// the keyboard extension cannot link UIApplication, but the host application
    /// object is reachable and responds to the selector.
    func openCadenceURL(_ url: URL) {
        let selector = sel_registerName("openURL:options:completionHandler:")
        var responder: UIResponder? = self
        while let current = responder {
            if let application = current as? UIApplication, application.responds(to: selector) {
                let implementation = application.method(for: selector)
                let openURL = unsafeBitCast(implementation, to: OpenURLOptionsFunction.self)
                openURL(application, selector, url as NSURL, [:] as NSDictionary, nil)
                return
            }
            responder = current.next
        }
        // Last resort: extension context (works when the host allows it).
        extensionContext?.open(url, completionHandler: nil)
    }
}
