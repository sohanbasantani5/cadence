import SwiftUI
import UIKit

struct HomeView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var settings: SettingsStore
    @EnvironmentObject private var history: HistoryStore

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    header(palette)
                    recordCard(palette)
                    if !history.entries.isEmpty {
                        recent(palette)
                    }
                    keyboardHint(palette)
                }
                .padding(20)
            }
            .background(palette.canvas.ignoresSafeArea())
            .navigationTitle("Cadence")
            .navigationBarTitleDisplayMode(.large)
        }
    }

    private func header(_ palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your voice, on your device.")
                .font(.system(size: 22, weight: .bold))
                .foregroundStyle(palette.textPrimary)
            HStack(spacing: 6) {
                Circle()
                    .fill(settings.groqKey.isEmpty ? palette.warning : palette.success)
                    .frame(width: 6, height: 6)
                Text("Groq Whisper · \(settings.groqModel)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(palette.textSecondary)
            }
        }
    }

    private func recordCard(_ palette: ThemePalette) -> some View {
        Button {
            model.startDictation()
        } label: {
            HStack(spacing: 14) {
                ZStack {
                    Circle().fill(palette.accent)
                    Image(systemName: "mic.fill")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(Color.cadenceWarmWhite)
                }
                .frame(width: 52, height: 52)

                VStack(alignment: .leading, spacing: 3) {
                    Text("Start Cadence")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(palette.textPrimary)
                    Text("Tap to dictate, then swipe back")
                        .font(.system(size: 12))
                        .foregroundStyle(palette.textSecondary)
                }
                Spacer()
                Image(systemName: "waveform")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(palette.accent)
            }
            .padding(16)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous).fill(palette.surface)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(palette.border, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    private func recent(_ palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle(text: "Recent")
            CadenceCard {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(0..<min(3, history.entries.count), id: \.self) { index in
                        let entry = history.entries[index]
                        HStack(alignment: .top, spacing: 10) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(entry.text)
                                    .font(.system(size: 13))
                                    .foregroundStyle(palette.textPrimary)
                                    .lineLimit(2)
                                Text(cadenceDateString(entry.date))
                                    .font(.system(size: 10))
                                    .foregroundStyle(palette.textMuted)
                            }
                            Spacer()
                            Button {
                                UIPasteboard.general.string = entry.text
                            } label: {
                                Image(systemName: "doc.on.doc")
                                    .font(.system(size: 13))
                                    .foregroundStyle(palette.textSecondary)
                            }
                            .buttonStyle(.plain)
                        }
                        if index < min(3, history.entries.count) - 1 {
                            Divider()
                        }
                    }
                }
            }
        }
    }

    private func keyboardHint(_ palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionTitle(text: "Keyboard")
            CadenceCard {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Add Cadence in Settings → General → Keyboard → Keyboards, allow Full Access, then tap Start Cadence in the keyboard toolbar.")
                        .font(.system(size: 13))
                        .foregroundStyle(palette.textSecondary)
                    Button("Open keyboard settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    }
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(palette.accent)
                }
            }
        }
    }
}
