import SwiftUI
import UIKit

/// Warm Cream (default) and Warm Espresso (dark) palettes matching desktop Cadence v3.
enum CadenceTheme: String, CaseIterable, Identifiable {
    case warmCream = "warm_cream"
    case warmEspresso = "warm_espresso"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .warmCream: return "Warm Cream"
        case .warmEspresso: return "Warm Espresso"
        }
    }
}

struct ThemePalette {
    let canvas: Color
    let surface: Color
    let rail: Color
    let border: Color
    let textPrimary: Color
    let textSecondary: Color
    let textMuted: Color
    let accent: Color
    let recording: Color
    let success: Color
    let warning: Color

    static func palette(for theme: CadenceTheme) -> ThemePalette {
        switch theme {
        case .warmCream:
            return ThemePalette(
                canvas: Color(hex: 0xFCFBF8),
                surface: Color(hex: 0xFFFFFF),
                rail: Color(hex: 0xF5F2EB),
                border: Color(hex: 0xE6E0D4),
                textPrimary: Color(hex: 0x1C1A17),
                textSecondary: Color(hex: 0x6E6A63),
                textMuted: Color(hex: 0x9C968C),
                accent: Color(hex: 0x6366F1),
                recording: Color(hex: 0xC84B4B),
                success: Color(hex: 0x2E7D4F),
                warning: Color(hex: 0xB98A3C)
            )
        case .warmEspresso:
            return ThemePalette(
                canvas: Color(hex: 0x111113),
                surface: Color(hex: 0x1E1E22),
                rail: Color(hex: 0x111113),
                border: Color(hex: 0x2A2A30),
                textPrimary: Color(hex: 0xF4F4F5),
                textSecondary: Color(hex: 0xA1A1AA),
                textMuted: Color(hex: 0x71717A),
                accent: Color(hex: 0x6366F1),
                recording: Color(hex: 0xD14343),
                success: Color(hex: 0x2E8B5B),
                warning: Color(hex: 0xD9AD62)
            )
        }
    }
}

extension Color {
    init(hex: UInt32) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            opacity: 1.0
        )
    }

    static let cadenceEspresso = Color(hex: 0x141210)
    static let cadenceIndigo = Color(hex: 0x6366F1)
    static let cadenceWarmWhite = Color(hex: 0xFAF8F5)
    static let cadenceMutedGray = Color(hex: 0x8C857D)

    /// Linear sRGB mix, used by the pill waveform (indigo centre -> warm white edges).
    func mixed(with other: Color, amount: Double) -> Color {
        let from = UIColor(self)
        let to = UIColor(other)
        var r1: CGFloat = 0, g1: CGFloat = 0, b1: CGFloat = 0, a1: CGFloat = 0
        var r2: CGFloat = 0, g2: CGFloat = 0, b2: CGFloat = 0, a2: CGFloat = 0
        from.getRed(&r1, green: &g1, blue: &b1, alpha: &a1)
        to.getRed(&r2, green: &g2, blue: &b2, alpha: &a2)
        let t = CGFloat(min(1, max(0, amount)))
        return Color(
            .sRGB,
            red: Double(r1 + (r2 - r1) * t),
            green: Double(g1 + (g2 - g1) * t),
            blue: Double(b1 + (b2 - b1) * t),
            opacity: Double(a1 + (a2 - a1) * t)
        )
    }
}
