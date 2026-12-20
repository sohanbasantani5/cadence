import SwiftUI
import UIKit

struct HistoryView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var settings: SettingsStore
    @EnvironmentObject private var history: HistoryStore

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        NavigationStack {
            Group {
                if history.entries.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "clock.arrow.circlepath")
                            .font(.system(size: 28))
                            .foregroundStyle(palette.textMuted)
                        Text("No dictations yet")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(palette.textSecondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    List {
                        ForEach(history.entries) { entry in
                            row(entry, palette: palette)
                                .listRowBackground(palette.surface)
                                .contextMenu {
                                    Button {
                                        UIPasteboard.general.string = entry.text
                                    } label: {
                                        Label("Copy", systemImage: "doc.on.doc")
                                    }
                                    ShareLink(item: entry.text) {
                                        Label("Share", systemImage: "square.and.arrow.up")
                                    }
                                    Button {
                                        model.retry(entry)
                                    } label: {
                                        Label("Retry", systemImage: "arrow.clockwise")
                                    }
                                    Button(role: .destructive) {
                                        history.delete(entry)
                                    } label: {
                                        Label("Delete", systemImage: "trash")
                                    }
                                }
                        }
                        .onDelete { indexSet in
                            for index in indexSet {
                                history.delete(history.entries[index])
                            }
                        }
                    }
                    .scrollContentBackground(.hidden)
                }
            }
            .background(palette.canvas.ignoresSafeArea())
            .navigationTitle("History")
            .toolbar {
                if !history.entries.isEmpty {
                    Button(role: .destructive) {
                        history.clear()
                    } label: {
                        Image(systemName: "trash")
                    }
                }
            }
        }
    }

    private func row(_ entry: TranscriptEntry, palette: ThemePalette) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(entry.text)
                .font(.system(size: 14))
                .foregroundStyle(palette.textPrimary)
                .lineLimit(3)
            HStack(spacing: 6) {
                Text(cadenceDateString(entry.date))
                Text("·")
                Text("\(entry.text.split { $0.isWhitespace }.count) words")
                Spacer()
                Text(entry.engine)
            }
            .font(.system(size: 10))
            .foregroundStyle(palette.textMuted)
        }
        .padding(.vertical, 4)
    }
}
