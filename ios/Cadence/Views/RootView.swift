import SwiftUI

struct RootView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var settings: SettingsStore

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        ZStack {
            palette.canvas.ignoresSafeArea()

            TabView(selection: $model.selectedTab) {
                HomeView()
                    .tabItem { Label("Home", systemImage: "house") }
                    .tag(AppTab.home)
                HistoryView()
                    .tabItem { Label("History", systemImage: "clock.arrow.circlepath") }
                    .tag(AppTab.history)
                DictionaryView()
                    .tabItem { Label("Dictionary", systemImage: "text.book.closed") }
                    .tag(AppTab.dictionary)
                SettingsView()
                    .tabItem { Label("Settings", systemImage: "gearshape") }
                    .tag(AppTab.settings)
            }
            .tint(palette.accent)

            if model.showOverlay {
                DictationOverlay()
                    .transition(.opacity)
                    .zIndex(2)
            }
        }
        .preferredColorScheme(settings.theme == .warmEspresso ? .dark : .light)
        .animation(.easeOut(duration: 0.18), value: model.showOverlay)
    }
}
