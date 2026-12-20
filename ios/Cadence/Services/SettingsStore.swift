import Combine
import Foundation

/// User preferences. Non-secret values live in UserDefaults; every API key is
/// read from and written to the Keychain only.
final class SettingsStore: ObservableObject {
    static let whisperModels = ["whisper-large-v3", "whisper-large-v3-turbo"]

    @Published var theme: CadenceTheme = .warmCream {
        didSet { defaults.set(theme.rawValue, forKey: Keys.theme) }
    }
    @Published var languageMode: LanguageMode = .auto {
        didSet { defaults.set(languageMode.rawValue, forKey: Keys.languageMode) }
    }
    @Published var groqModel: String = "whisper-large-v3" {
        didSet { defaults.set(groqModel, forKey: Keys.groqModel) }
    }
    @Published var cleanupLevel: CleanupLevel = .light {
        didSet { defaults.set(cleanupLevel.rawValue, forKey: Keys.cleanupLevel) }
    }
    @Published var enableLLMCleanup: Bool = false {
        didSet { defaults.set(enableLLMCleanup, forKey: Keys.enableLLMCleanup) }
    }
    @Published var copyToClipboard: Bool = true {
        didSet { defaults.set(copyToClipboard, forKey: Keys.copyToClipboard) }
    }
    @Published var nvidiaModel: String = "nvidia/nemotron-3.5-lightning-30b-a3b" {
        didSet { defaults.set(nvidiaModel, forKey: Keys.nvidiaModel) }
    }
    @Published var backgroundListening: Bool = true {
        didSet { defaults.set(backgroundListening, forKey: Keys.backgroundListening) }
    }

    // API keys: the published copies exist for the UI only; disk is always Keychain.
    @Published var groqKey: String = "" {
        didSet { KeychainStore.save(groqKey, for: .groq) }
    }
    @Published var nvidiaKey: String = "" {
        didSet { KeychainStore.save(nvidiaKey, for: .nvidia) }
    }
    @Published var openrouterKey: String = "" {
        didSet { KeychainStore.save(openrouterKey, for: .openrouter) }
    }
    @Published var geminiKey: String = "" {
        didSet { KeychainStore.save(geminiKey, for: .gemini) }
    }

    private let defaults = UserDefaults.standard

    private enum Keys {
        static let theme = "theme"
        static let languageMode = "language_mode"
        static let groqModel = "groq_model"
        static let cleanupLevel = "cleanup_level"
        static let enableLLMCleanup = "enable_llm_cleanup"
        static let copyToClipboard = "copy_to_clipboard"
        static let nvidiaModel = "nvidia_model"
        static let backgroundListening = "background_listening"
    }

    init() {
        theme = CadenceTheme(rawValue: defaults.string(forKey: Keys.theme) ?? "") ?? .warmCream
        languageMode = LanguageMode(rawValue: defaults.string(forKey: Keys.languageMode) ?? "") ?? .auto
        groqModel = defaults.string(forKey: Keys.groqModel) ?? "whisper-large-v3"
        cleanupLevel = CleanupLevel(rawValue: defaults.string(forKey: Keys.cleanupLevel) ?? "") ?? .light
        enableLLMCleanup = defaults.object(forKey: Keys.enableLLMCleanup) as? Bool ?? false
        copyToClipboard = defaults.object(forKey: Keys.copyToClipboard) as? Bool ?? true
        nvidiaModel = defaults.string(forKey: Keys.nvidiaModel) ?? "nvidia/nemotron-3.5-lightning-30b-a3b"
        backgroundListening = defaults.object(forKey: Keys.backgroundListening) as? Bool ?? true

        groqKey = KeychainStore.load(.groq)
        nvidiaKey = KeychainStore.load(.nvidia)
        openrouterKey = KeychainStore.load(.openrouter)
        geminiKey = KeychainStore.load(.gemini)
    }
}
