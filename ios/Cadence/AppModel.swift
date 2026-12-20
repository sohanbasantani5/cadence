import Combine
import Foundation
import UIKit

enum AppTab: Hashable {
    case home
    case history
    case dictionary
    case settings
}

/// Central state for the iOS app: the dictation pipeline, overlay phase and tabs.
@MainActor
final class AppModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case listening
        case processing
        case result
        case error(String)
    }

    @Published var phase: Phase = .idle
    @Published var resultText: String = ""
    @Published var resultProvider: String = ""
    @Published var showOverlay: Bool = false
    @Published var selectedTab: AppTab = .home
    @Published var toast: String?

    let settings: SettingsStore
    let dictionary: DictionaryStore
    let history: HistoryStore
    let starter: StarterDictionary
    let recorder = AudioRecorder()

    private let transcriber = TranscriptionService()
    private let cleaner = CleanupService()
    private var lastAudioURL: URL?
    private var busy = false

    init(
        settings: SettingsStore,
        dictionary: DictionaryStore,
        history: HistoryStore,
        starter: StarterDictionary
    ) {
        self.settings = settings
        self.dictionary = dictionary
        self.history = history
        self.starter = starter
    }

    // MARK: - Deep links

    func handle(url: URL) {
        guard url.scheme?.lowercased() == "cadence" else { return }
        switch url.host?.lowercased() {
        case "record":
            startDictation()
        case "settings":
            selectedTab = .settings
        default:
            break
        }
    }

    // MARK: - Dictation

    func startDictation() {
        guard !busy, !recorder.isRecording else { return }
        Task {
            do {
                try await recorder.start()
                phase = .listening
                showOverlay = true
            } catch {
                phase = .error(error.localizedDescription)
                showOverlay = true
            }
        }
    }

    func finishDictation() {
        guard recorder.isRecording, let url = recorder.stop() else { return }
        lastAudioURL = url
        phase = .processing
        Task { await process(audioURL: url) }
    }

    func cancelDictation() {
        recorder.cancel()
        phase = .idle
        showOverlay = false
    }

    func dismissResult() {
        phase = .idle
        showOverlay = false
    }

    func copyResult() {
        guard !resultText.isEmpty else { return }
        UIPasteboard.general.string = resultText
        toast = "Copied to clipboard"
    }

    func retryLast() {
        guard let url = lastAudioURL else { return }
        showOverlay = true
        phase = .processing
        Task { await process(audioURL: url) }
    }

    func retry(_ entry: TranscriptEntry) {
        guard let path = entry.audioPath, FileManager.default.fileExists(atPath: path) else {
            toast = "Audio for this entry is no longer on disk."
            return
        }
        showOverlay = true
        phase = .processing
        Task { await process(audioURL: URL(fileURLWithPath: path)) }
    }

    // MARK: - Pipeline

    private func process(audioURL: URL) async {
        busy = true
        defer { busy = false }
        do {
            let prompt = PromptBuilder.asrPrompt(
                starterHints: starter.hints(for: ""),
                userTerms: dictionary.promptTerms,
                languageMode: settings.languageMode
            )
            let raw = try await transcriber.transcribe(
                audioURL: audioURL,
                apiKey: settings.groqKey,
                model: settings.groqModel,
                languageMode: settings.languageMode,
                prompt: prompt
            )
            let cleaned = await cleaner.clean(
                rawText: raw,
                settings: settings,
                dictionary: dictionary,
                starter: starter
            )
            let finalText = cleaned.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !finalText.isEmpty else { throw TranscriptionError.empty }

            let entry = TranscriptEntry(
                text: finalText,
                duration: recorder.elapsed,
                audioPath: persistAudio(audioURL),
                engine: "Groq Whisper · \(settings.groqModel)"
            )
            history.add(entry)
            SharedStore.shared.writePending(text: finalText)
            SharedStore.shared.writeLast(finalText)
            if settings.copyToClipboard {
                UIPasteboard.general.string = finalText
            }

            resultText = finalText
            resultProvider = cleaned.provider
            phase = .result
        } catch {
            phase = .error(error.localizedDescription)
        }
    }

    /// Keep a copy of the WAV so History can Retry it later.
    private func persistAudio(_ url: URL) -> String? {
        let fileManager = FileManager.default
        guard let documents = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let directory = documents.appendingPathComponent("Recordings", isDirectory: true)
        try? fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        let destination = directory.appendingPathComponent("\(UUID().uuidString).wav")
        do {
            try fileManager.copyItem(at: url, to: destination)
            return destination.path
        } catch {
            return nil
        }
    }
}
