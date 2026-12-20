import SwiftUI

@main
struct CadenceApp: App {
    @StateObject private var settings: SettingsStore
    @StateObject private var model: AppModel

    init() {
        let settings = SettingsStore()
        let model = AppModel(
            settings: settings,
            dictionary: DictionaryStore(),
            history: HistoryStore(),
            starter: StarterDictionary()
        )
        _settings = StateObject(wrappedValue: settings)
        _model = StateObject(wrappedValue: model)
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(model)
                .environmentObject(settings)
                .environmentObject(model.history)
                .environmentObject(model.dictionary)
                .onOpenURL { url in
                    model.handle(url: url)
                }
        }
    }
}
