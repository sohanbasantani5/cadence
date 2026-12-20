import AVFoundation
import Combine
import Foundation

enum RecorderError: LocalizedError {
    case microphoneDenied
    case couldNotStart

    var errorDescription: String? {
        switch self {
        case .microphoneDenied: return "Microphone access is off. Enable it in Settings > Cadence."
        case .couldNotStart: return "Could not start the microphone."
        }
    }
}

/// 16 kHz mono WAV capture with live meter levels for the pill waveform.
@MainActor
final class AudioRecorder: ObservableObject {
    @Published private(set) var isRecording = false
    @Published private(set) var elapsed: TimeInterval = 0
    @Published private(set) var levels: [Float] = Array(repeating: 0.08, count: 16)

    private var recorder: AVAudioRecorder?
    private var timer: Timer?
    private var startedAt: Date?
    private(set) var currentURL: URL?

    func start() async throws {
        guard !isRecording else { return }
        let granted = await Self.requestPermission()
        guard granted else { throw RecorderError.microphoneDenied }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(
            .playAndRecord,
            mode: .default,
            options: [.defaultToSpeaker, .allowBluetoothHFP, .mixWithOthers]
        )
        try session.setActive(true, options: .notifyOthersOnDeactivation)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("cadence-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: Int(kAudioFormatLinearPCM),
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false
        ]
        let recorder = try AVAudioRecorder(url: url, settings: settings)
        recorder.isMeteringEnabled = true
        guard recorder.record() else { throw RecorderError.couldNotStart }

        self.recorder = recorder
        self.currentURL = url
        self.startedAt = Date()
        self.elapsed = 0
        self.isRecording = true
        self.levels = Array(repeating: 0.08, count: 16)

        let timer = Timer(timeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    private func tick() {
        guard let recorder else { return }
        recorder.updateMeters()
        let power = recorder.averagePower(forChannel: 0) // -160...0 dBFS
        let amplitude = pow(10.0, Double(power) / 20.0)
        let level = Float(max(0.06, min(1.0, sqrt(amplitude))))
        levels = Array(levels.dropFirst()) + [level]
        elapsed = Date().timeIntervalSince(startedAt ?? Date())
    }

    /// Stops and returns the recorded WAV, or nil if nothing was recorded.
    func stop() -> URL? {
        timer?.invalidate()
        timer = nil
        recorder?.stop()
        let url = currentURL
        recorder = nil
        currentURL = nil
        isRecording = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        return url
    }

    /// Discards the recording entirely.
    func cancel() {
        if let url = stop() {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private static func requestPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }
}
