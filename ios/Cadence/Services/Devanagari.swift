import Foundation

/// Approximate Devanagari -> Roman Hinglish transliteration.
/// Used only in "Hinglish priority" mode so the transcript reads naturally in
/// Roman letters (e.g. "कल मीटिंग है" -> "kal meeting hai").
enum Devanagari {
    private static let table: [(String, String)] = [
        // Independent vowels
        ("अ", "a"), ("आ", "aa"), ("इ", "i"), ("ई", "ee"), ("उ", "u"), ("ऊ", "oo"),
        ("ए", "e"), ("ऐ", "ai"), ("ओ", "o"), ("औ", "au"), ("ऋ", "ri"),
        // Consonants
        ("क", "k"), ("ख", "kh"), ("ग", "g"), ("घ", "gh"), ("ङ", "ng"),
        ("च", "ch"), ("छ", "chh"), ("ज", "j"), ("झ", "jh"), ("ञ", "n"),
        ("ट", "t"), ("ठ", "th"), ("ड", "d"), ("ढ", "dh"), ("ण", "n"),
        ("त", "t"), ("थ", "th"), ("द", "d"), ("ध", "dh"), ("न", "n"),
        ("प", "p"), ("फ", "ph"), ("ब", "b"), ("भ", "bh"), ("म", "m"),
        ("य", "y"), ("र", "r"), ("ल", "l"), ("व", "v"), ("श", "sh"),
        ("ष", "sh"), ("स", "s"), ("ह", "h"),
        ("क़", "q"), ("ख़", "kh"), ("ग़", "g"), ("ज़", "z"), ("ड़", "r"),
        ("ढ़", "rh"), ("फ़", "f"),
        // Matras / vowel signs
        ("ा", "a"), ("ि", "i"), ("ी", "ee"), ("ु", "u"), ("ू", "oo"),
        ("े", "e"), ("ै", "ai"), ("ो", "o"), ("ौ", "au"), ("ृ", "ri"),
        ("ं", "n"), ("ँ", "n"), ("ः", "h"), ("्", ""),
        // Digits
        ("०", "0"), ("१", "1"), ("२", "2"), ("३", "3"), ("४", "4"),
        ("५", "5"), ("६", "6"), ("७", "7"), ("८", "8"), ("९", "9")
    ].sorted { $0.0.count > $1.0.count }

    static func romanize(_ text: String) -> String {
        var output = ""
        var index = text.startIndex
        while index < text.endIndex {
            var matched = false
            for (devanagari, roman) in table {
                if text[index...].hasPrefix(devanagari) {
                    output += roman
                    index = text.index(index, offsetBy: devanagari.count)
                    matched = true
                    break
                }
            }
            if !matched {
                output.append(text[index])
                index = text.index(after: index)
            }
        }
        return output
    }
}
