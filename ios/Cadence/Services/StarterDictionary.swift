import Foundation

/// The bundled Cadence Brain: every term and phonetic fix from
/// `cadence/data/starter_dictionary.json` (2,069 terms, 158 fixes).
/// It is always active under the hood and deliberately never shown in the UI.
struct StarterDictionary {
    struct Payload: Decodable {
        let version: Int?
        let terms: [String: [String]]
        let phoneticCorrections: [String: String]

        enum CodingKeys: String, CodingKey {
            case version
            case terms
            case phoneticCorrections = "phonetic_corrections"
        }
    }

    let terms: [String]
    let corrections: [(heard: String, write: String)]

    init(bundle: Bundle = .main) {
        guard let url = bundle.url(forResource: "starter_dictionary", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode(Payload.self, from: data) else {
            self.terms = []
            self.corrections = []
            return
        }
        self.terms = decoded.terms.values.flatMap { $0 }
        self.corrections = decoded.phoneticCorrections
            .map { (heard: $0.key, write: $0.value) }
            .sorted { $0.heard.count > $1.heard.count }
    }

    /// Apply the 158 phonetic fixes ("npm rundeb" -> "npm run dev", ...).
    func apply(to text: String) -> String {
        var out = text
        for correction in corrections where !correction.heard.isEmpty {
            out = out.replacingOccurrences(
                of: correction.heard,
                with: correction.write,
                options: [.caseInsensitive]
            )
        }
        return out
    }

    /// Terms worth hinting to the ASR for this utterance (bounded so prompts stay short).
    func hints(for text: String, limit: Int = 40) -> [String] {
        let tokens = text
            .lowercased()
            .split { !$0.isLetter && !$0.isNumber }
            .map(String.init)
            .filter { $0.count > 2 }
        guard !tokens.isEmpty else { return Array(terms.prefix(limit)) }
        var out: [String] = []
        for term in terms {
            let lower = term.lowercased()
            if tokens.contains(where: { lower.contains($0) }) {
                out.append(term)
                if out.count >= limit { break }
            }
        }
        return out
    }
}
