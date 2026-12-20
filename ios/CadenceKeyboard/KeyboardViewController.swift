import SwiftUI
import UIKit

/// Custom keyboard extension. Hosts the SwiftUI keyboard and inserts the
/// finished dictation into the focused text field through `textDocumentProxy`.
final class KeyboardViewController: UIInputViewController {
    private var model: KeyboardModel!
    private var hosting: UIHostingController<KeyboardView>!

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

        let height = view.heightAnchor.constraint(equalToConstant: 300)
        height.priority = .defaultHigh
        height.isActive = true

        hosting.view.backgroundColor = UIColor(red: 20 / 255, green: 18 / 255, blue: 16 / 255, alpha: 1)
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        model.checkPending()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        model.checkPending()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        model.hasFullAccess = hasFullAccess
    }
}
