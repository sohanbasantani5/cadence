import SwiftUI

/// Full-screen dictation surface: espresso listening canvas, processing pill, result card.
struct DictationOverlay: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var settings: SettingsStore

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        Group {
            switch model.phase {
            case .listening:
                listeningScreen
            case .processing:
                processingScreen
            case .result:
                dimmed { resultCard(palette: palette) }
            case .error(let message):
                dimmed { errorCard(message, palette: palette) }
            case .idle:
                EmptyView()
            }
        }
    }

    // MARK: - Listening

    private var listeningScreen: some View {
        ZStack {
            Color.cadenceEspresso.ignoresSafeArea()

            VStack {
                HStack {
                    CircleChip(style: .cancel, size: 34) { model.cancelDictation() }
                    Spacer()
                    CircleChip(style: .confirm, size: 34) { model.finishDictation() }
                }
                .padding(.horizontal, 22)
                .padding(.top, 10)

                Spacer()

                VStack(spacing: 18) {
                    PillWaveform(levels: model.recorder.levels)
                        .frame(width: 220, height: 46)

                    VStack(spacing: 4) {
                        Text("Listening")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(Color.cadenceWarmWhite)
                        Text("iPhone Microphone")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(Color(hex: 0x9C968C))
                        Text(cadenceTimeString(model.recorder.elapsed))
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(Color(hex: 0x6E6A63))
                            .padding(.top, 2)
                    }
                }

                Spacer()
            }
        }
    }

    // MARK: - Processing

    private var processingScreen: some View {
        ZStack {
            Color.cadenceEspresso.ignoresSafeArea()
            HStack(spacing: 14) {
                PillWaveform(levels: model.recorder.levels, muted: true)
                    .frame(width: 110, height: 24)
                EightSpokeSpinner()
            }
        }
    }

    // MARK: - Cards

    private func dimmed<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        ZStack {
            Color.black.opacity(0.28).ignoresSafeArea()
            content().padding(20)
        }
    }

    private func resultCard(palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundStyle(palette.success)
                Text("Ready — swipe back to your app")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(palette.textPrimary)
            }

            Text(model.resultText)
                .font(.system(size: 14))
                .foregroundStyle(palette.textSecondary)
                .lineLimit(4)
                .frame(maxWidth: .infinity, alignment: .leading)

            Text(model.resultProvider.isEmpty ? "Cadence" : "Cleaned by \(model.resultProvider)")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(palette.textMuted)

            HStack(spacing: 8) {
                Button("Copy") { model.copyResult() }
                    .buttonStyle(CadencePrimaryButtonStyle())
                Button("Retry") { model.retryLast() }
                    .buttonStyle(.bordered)
                Spacer()
                Button("Done") { model.dismissResult() }
                    .foregroundStyle(palette.textSecondary)
            }
        }
        .padding(18)
        .frame(maxWidth: 380)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous).fill(palette.surface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(palette.border, lineWidth: 1)
        )
    }

    private func errorCard(_ message: String, palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Something went quiet")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(palette.textPrimary)
            Text(message)
                .font(.system(size: 13))
                .foregroundStyle(palette.textSecondary)
            HStack {
                Button("Retry") { model.retryLast() }
                    .buttonStyle(CadencePrimaryButtonStyle())
                Spacer()
                Button("Close") { model.dismissResult() }
                    .foregroundStyle(palette.textSecondary)
            }
        }
        .padding(18)
        .frame(maxWidth: 380)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous).fill(palette.surface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(palette.border, lineWidth: 1)
        )
    }
}
