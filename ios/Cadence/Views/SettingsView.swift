import SwiftUI
import UIKit

struct SettingsView: View {
    @EnvironmentObject private var settings: SettingsStore
    @EnvironmentObject private var model: AppModel

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        NavigationStack {
            Form {
                Section {
                    ForEach(KeychainKey.allCases) { key in
                        SecureField(key.title, text: binding(for: key))
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                    }
                } header: {
                    Text("API Keys")
                } footer: {
                    Text("Stored only in the iOS Keychain. Groq is required for Whisper transcription.")
                        .font(.system(size: 11))
                }

                Section("Dictation") {
                    Picker("Language", selection: $settings.languageMode) {
                        ForEach(LanguageMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    Picker("Whisper model", selection: $settings.groqModel) {
                        ForEach(SettingsStore.whisperModels, id: \.self) { model in
                            Text(model).tag(model)
                        }
                    }
                    Toggle("Copy transcript to clipboard", isOn: $settings.copyToClipboard)
                }

                Section {
                    Picker("Cleanup level", selection: $settings.cleanupLevel) {
                        ForEach(CleanupLevel.allCases) { level in
                            Text(level.title).tag(level)
                        }
                    }
                    Toggle("Optional LLM cleanup", isOn: $settings.enableLLMCleanup)
                    TextField("NVIDIA NIM model", text: $settings.nvidiaModel)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("Cleanup")
                } footer: {
                    Text("Fallback chain: Groq → NVIDIA NIM → OpenRouter → Gemini. 4 s per provider, 6 s total; failures fall back instantly to Light.")
                        .font(.system(size: 11))
                }

                Section("Appearance") {
                    Picker("Theme", selection: $settings.theme) {
                        ForEach(CadenceTheme.allCases) { theme in
                            Text(theme.title).tag(theme)
                        }
                    }
                }

                Section {
                    Toggle("Background listening", isOn: Binding(
                        get: { model.backgroundModeActive },
                        set: { model.setBackgroundMode($0) }
                    ))
                    Text("Keeps an idle audio session alive so the keyboard can dictate without leaving the app you're typing in. Stops automatically after 30 minutes idle.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                } header: {
                    Text("Background")
                }

                Section {
                    Text("Settings → General → Keyboard → Keyboards → Add New Keyboard → Cadence, then tap Cadence and allow Full Access.")
                        .font(.system(size: 13))
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    }
                } header: {
                    Text("Keyboard")
                }

                Section("About") {
                    LabeledContent("Version", value: "3.1.0")
                    LabeledContent(
                        "App Group",
                        value: SharedStore.shared.hasAppGroup ? "Available" : "Clipboard fallback"
                    )
                }
            }
            .scrollContentBackground(.hidden)
            .background(palette.canvas.ignoresSafeArea())
            .navigationTitle("Settings")
        }
    }

    private func binding(for key: KeychainKey) -> Binding<String> {
        switch key {
        case .groq: return $settings.groqKey
        case .nvidia: return $settings.nvidiaKey
        case .openrouter: return $settings.openrouterKey
        case .gemini: return $settings.geminiKey
        }
    }
}
