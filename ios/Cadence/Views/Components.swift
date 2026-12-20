import SwiftUI

// MARK: - Card

struct CadenceCard<Content: View>: View {
    @EnvironmentObject private var settings: SettingsStore
    private let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(palette.surface)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .stroke(palette.border, lineWidth: 1)
            )
    }
}

// MARK: - Pill waveform

/// 11 thin bars: indigo-violet in the center fading to warm white at the edges.
struct PillWaveform: View {
    let levels: [Float]
    var muted: Bool = false

    private let barCount = 11
    private let barWidth: CGFloat = 2
    private let gap: CGFloat = 3

    var body: some View {
        GeometryReader { geometry in
            HStack(alignment: .center, spacing: gap) {
                ForEach(0..<barCount, id: \.self) { index in
                    Capsule()
                        .fill(color(for: index))
                        .frame(
                            width: barWidth,
                            height: max(3, level(for: index) * geometry.size.height)
                        )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func level(for index: Int) -> CGFloat {
        guard !levels.isEmpty else { return 0.08 }
        let low = Int(CGFloat(index) * CGFloat(levels.count) / CGFloat(barCount))
        let high = max(low + 1, Int(CGFloat(index + 1) * CGFloat(levels.count) / CGFloat(barCount)))
        let slice = levels[low..<min(high, levels.count)]
        let average = slice.reduce(0, +) / Float(max(1, slice.count))
        let envelope = 0.55 + 0.45 * sin(Double.pi * (Double(index) + 0.5) / Double(barCount))
        return CGFloat(min(1, max(0.08, Double(average) * envelope)))
    }

    private func color(for index: Int) -> Color {
        if muted { return .cadenceMutedGray }
        let center = CGFloat(barCount - 1) / 2
        let distance = abs(CGFloat(index) - center) / max(1, center)
        return Color.cadenceIndigo.mixed(with: .cadenceWarmWhite, amount: Double(distance))
    }
}

// MARK: - Spinner (8 spokes)

struct EightSpokeSpinner: View {
    @State private var spinning = false

    var body: some View {
        ZStack {
            ForEach(0..<8, id: \.self) { index in
                Capsule()
                    .fill(Color.cadenceWarmWhite.opacity(0.3 + 0.7 * Double(index) / 7))
                    .frame(width: 2, height: 6)
                    .offset(y: -7)
                    .rotationEffect(.degrees(Double(index) * 45))
            }
        }
        .frame(width: 22, height: 22)
        .rotationEffect(.degrees(spinning ? 360 : 0))
        .animation(.linear(duration: 0.8).repeatForever(autoreverses: false), value: spinning)
        .onAppear { spinning = true }
    }
}

// MARK: - Circular chip (cancel / confirm)

struct CircleChip: View {
    enum Style { case cancel, confirm }

    let style: Style
    var size: CGFloat = 26
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().fill(isCancel ? Color(hex: 0x4A4642) : Color(hex: 0xFAF8F5))
                Image(systemName: isCancel ? "xmark" : "checkmark")
                    .font(.system(size: max(10, size * 0.34), weight: .bold))
                    .foregroundStyle(isCancel ? Color(hex: 0xFAF8F5) : Color(hex: 0x141210))
            }
            .frame(width: size, height: size)
        }
        .buttonStyle(.plain)
    }

    private var isCancel: Bool {
        switch style {
        case .cancel: return true
        case .confirm: return false
        }
    }
}

// MARK: - Button style

struct CadencePrimaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(Color.cadenceWarmWhite)
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(
                Capsule().fill(Color.cadenceIndigo.opacity(configuration.isPressed ? 0.78 : 1))
            )
    }
}

// MARK: - Small helpers

struct SectionTitle: View {
    let text: String

    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 11, weight: .semibold))
            .tracking(0.8)
            .foregroundStyle(.secondary)
    }
}

func cadenceTimeString(_ seconds: TimeInterval) -> String {
    let total = max(0, Int(seconds))
    let minutes = total / 60
    let rest = total % 60
    return String(format: "%02d:%02d", minutes, rest)
}

func cadenceDateString(_ date: Date) -> String {
    let formatter = RelativeDateTimeFormatter()
    formatter.unitsStyle = .short
    return formatter.localizedString(for: date, relativeTo: Date())
}
