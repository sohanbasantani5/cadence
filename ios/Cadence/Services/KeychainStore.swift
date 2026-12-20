import Foundation
import Security

/// Every API key lives in the iOS Keychain: never UserDefaults, never a source file.
enum KeychainKey: String, CaseIterable, Identifiable {
    case groq = "groq_api_key"
    case nvidia = "nvidia_api_key"
    case openrouter = "openrouter_api_key"
    case gemini = "gemini_api_key"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .groq: return "Groq (Whisper + Cleanup)"
        case .nvidia: return "NVIDIA NIM"
        case .openrouter: return "OpenRouter"
        case .gemini: return "Google Gemini"
        }
    }
}

enum KeychainStore {
    static let service = "com.cadence.voice.keys"

    @discardableResult
    static func save(_ value: String, for key: KeychainKey) -> Bool {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: key.rawValue
        ]
        SecItemDelete(query as CFDictionary)
        guard !value.isEmpty else { return true }
        var attributes = query
        attributes[kSecValueData as String] = Data(value.utf8)
        attributes[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
        return SecItemAdd(attributes as CFDictionary, nil) == errSecSuccess
    }

    static func load(_ key: KeychainKey) -> String {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: key.rawValue,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else {
            return ""
        }
        return String(data: data, encoding: .utf8) ?? ""
    }

    static func delete(_ key: KeychainKey) {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: key.rawValue
        ]
        SecItemDelete(query as CFDictionary)
    }
}
