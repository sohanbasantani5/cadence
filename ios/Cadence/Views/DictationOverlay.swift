import SwiftUI

/// Full-screen dictation surface: listening pill, processing pill, result card.
struct DictationOverlay: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var settings: SettingsStore

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        ZStack {
            Color.black.opacity(0.22).ignoresSafeArea()
            VStack {
                Spacer()
                content(palette: palette)
                Spacer()
            }
            .padding(20)
        }
    }

    @ViewBuilder
    private func content(palette: ThemePalette) -> some View {
        switch model.phase {
        case .listening:
            listening
        case .processing:
            processing
        case .result:
            resultCard(palette: palette)
        case .error(let message):
            errorCard(message, palette: palette)
        case .idle:
            EmptyView()
        }
    }

    // MARK: - Listening

    private var listening: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                CircleChip(style: .cancel) { model.cancelDictation() }
                PillWaveform(levels: model.recorder.levels)
                    .frame(height: 26)
                CircleChip(style: .confirm) { model.finishDictation() }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: 320)
            .background(Capsule().fill(Color.cadenceEspresso))

            Text(cadenceTimeString(model.recorder.elapsed))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Processing

    private var processing: some View {
        HStack(spacing: 12) {
            PillWaveform(levels: model.recorder.levels, muted: true)
                .frame(width: 90, height: 22)
            EightSpokeSpinner()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Capsule().fill(Color.cadenceEspresso))
    }

    // MARK: - Result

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

    // MARK: - Error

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
