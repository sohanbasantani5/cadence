import SwiftUI

struct DictionaryView: View {
    @EnvironmentObject private var settings: SettingsStore
    @EnvironmentObject private var dictionary: DictionaryStore

    @State private var showingAdd = false
    @State private var editing: DictionaryEntry?

    var body: some View {
        let palette = ThemePalette.palette(for: settings.theme)
        NavigationStack {
            List {
                Section {
                    ForEach(dictionary.entries) { entry in
                        row(entry, palette: palette)
                            .contentShape(Rectangle())
                            .onTapGesture { editing = entry }
                            .listRowBackground(palette.surface)
                    }
                    .onDelete { indexSet in
                        for index in indexSet {
                            dictionary.delete(dictionary.entries[index])
                        }
                    }
                } footer: {
                    Text("Applied before and after cleanup on every new dictation.")
                        .font(.system(size: 11))
                        .foregroundStyle(palette.textMuted)
                }
            }
            .scrollContentBackground(.hidden)
            .background(palette.canvas.ignoresSafeArea())
            .navigationTitle("Dictionary")
            .toolbar {
                Button {
                    showingAdd = true
                } label: {
                    Image(systemName: "plus")
                }
            }
            .sheet(isPresented: $showingAdd) {
                DictionaryEditor(dictionary: dictionary, existing: nil)
            }
            .sheet(item: $editing) { entry in
                DictionaryEditor(dictionary: dictionary, existing: entry)
            }
        }
    }

    private func row(_ entry: DictionaryEntry, palette: ThemePalette) -> some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text(entry.word)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(palette.textPrimary)
                if entry.kind == .spelling {
                    Text("\(entry.heard) → \(entry.word)")
                        .font(.system(size: 11))
                        .foregroundStyle(palette.textSecondary)
                }
            }
            Spacer()
            Text(entry.kind == .spelling ? "Spelling" : "Word")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(palette.textMuted)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Capsule().fill(palette.rail))
        }
        .padding(.vertical, 2)
    }
}

struct DictionaryEditor: View {
    @ObservedObject var dictionary: DictionaryStore
    let existing: DictionaryEntry?

    @Environment(\.dismiss) private var dismiss
    @State private var kind: DictionaryEntry.Kind = .singleWord
    @State private var word = ""
    @State private var heard = ""

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Mode", selection: $kind) {
                        ForEach(DictionaryEntry.Kind.allCases) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                    .pickerStyle(.segmented)
                }

                if kind == .spelling {
                    Section("When heard") {
                        TextField("e.g. get hub", text: $heard)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                    }
                    Section("Write as") {
                        TextField("e.g. GitHub", text: $word)
                            .autocorrectionDisabled()
                    }
                } else {
                    Section("Word or phrase") {
                        TextField("e.g. Cadence", text: $word)
                            .autocorrectionDisabled()
                    }
                }
            }
            .navigationTitle(existing == nil ? "Add Word" : "Edit Word")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") { save() }
                        .disabled(word.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .onAppear {
                guard let existing else { return }
                kind = existing.kind
                word = existing.word
                heard = existing.heard
            }
        }
    }

    private func save() {
        let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if var existing {
            existing.kind = kind
            existing.word = trimmed
            existing.heard = kind == .spelling ? heard.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
            dictionary.update(existing)
        } else {
            dictionary.add(word: trimmed, kind: kind, heard: heard)
        }
        dismiss()
    }
}
