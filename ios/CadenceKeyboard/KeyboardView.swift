import SwiftUI

/// The Cadence keyboard: espresso toolbar, dictation hand-off, QWERTY / numpad.
struct KeyboardView: View {
    @ObservedObject var model: KeyboardModel

    private let espresso = Color(hex: 0x141210)
    private let warmWhite = Color(hex: 0xFAF8F5)
    private let keyFill = Color(hex: 0x2A2724)
    private let specialFill = Color(hex: 0x3A3530)

    private let letters: [[String]] = [
        ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
        ["a", "s", "d", "f", "g", "h", "j", "k", "l"],
        ["z", "x", "c", "v", "b", "n", "m"]
    ]

    private let numbers: [[String]] = [
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
        ["-", "/", ":", ";", "(", ")", "$", "&", "@"],
        [".", ",", "?", "!", "'", "\"", "#", "%"]
    ]

    var body: some View {
        VStack(spacing: 6) {
            toolbar
            if !model.hasFullAccess {
                HStack {
                    Text("Allow Full Access for dictation")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(Color(hex: 0xD9AD62))
                    Spacer()
                }
                .padding(.horizontal, 8)
            }
            if let chip = model.pasteChip {
                HStack {
                    Button {
                        model.insertPasteChip()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "doc.on.clipboard")
                            Text("Paste last")
                                .lineLimit(1)
                        }
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(keyFill))
                        .foregroundStyle(warmWhite.opacity(0.9))
                    }
                    .buttonStyle(.plain)
                    Spacer()
                }
                .padding(.horizontal, 8)
            }
            if model.isNumberPad {
                numberPad
            } else {
                letterPad
            }
        }
        .padding(.horizontal, 5)
        .padding(.top, 6)
        .padding(.bottom, 4)
        .background(espresso)
    }

    // MARK: - Toolbar

    private var toolbar: some View {
        HStack(spacing: 10) {
            Button {
                model.openSettings()
            } label: {
                Image(systemName: "gearshape.fill")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(warmWhite.opacity(0.85))
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                model.startCadence()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "mic.fill")
                    Text("Start Cadence")
                }
                .font(.system(size: 13, weight: .semibold))
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(Capsule().fill(Color.cadenceIndigo))
                .foregroundStyle(warmWhite)
            }
            .buttonStyle(.plain)

            Spacer()

            Button {
                model.dismissKeyboard()
            } label: {
                Image(systemName: "keyboard.chevron.compact.down")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(warmWhite.opacity(0.85))
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 8)
    }

    // MARK: - Layouts

    private var letterPad: some View {
        VStack(spacing: 6) {
            keyRow(letters[0])
            keyRow(letters[1])
            HStack(spacing: 5) {
                iconKey(model.isShifted ? "shift.fill" : "shift") {
                    model.isShifted.toggle()
                }
                ForEach(letters[2], id: \.self) { character in
                    key(character) { model.insert(character) }
                }
                iconKey("delete.left") { model.backspace() }
            }
            HStack(spacing: 5) {
                key("123", special: true) { model.isNumberPad = true }
                iconKey("globe") { model.globe() }
                key("space") { model.space() }
                key("return", special: true) { model.returnKey() }
            }
        }
    }

    private var numberPad: some View {
        VStack(spacing: 6) {
            ForEach(numbers, id: \.self) { row in
                HStack(spacing: 5) {
                    ForEach(row, id: \.self) { character in
                        key(character) { model.insert(character) }
                    }
                }
            }
            HStack(spacing: 5) {
                key("ABC", special: true) { model.isNumberPad = false }
                iconKey("globe") { model.globe() }
                key("space") { model.space() }
                iconKey("delete.left") { model.backspace() }
                key("return", special: true) { model.returnKey() }
            }
        }
    }

    private func keyRow(_ row: [String]) -> some View {
        HStack(spacing: 5) {
            ForEach(row, id: \.self) { character in
                key(character) { model.insert(character) }
            }
        }
    }

    // MARK: - Key primitives

    private func key(_ label: String, special: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: 15, weight: .regular))
                .lineLimit(1)
                .minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity)
                .frame(height: 38)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(special ? specialFill : keyFill)
                )
                .foregroundStyle(warmWhite)
        }
        .buttonStyle(.plain)
    }

    private func iconKey(_ systemName: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 14, weight: .medium))
                .frame(maxWidth: .infinity)
                .frame(height: 38)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous).fill(specialFill)
                )
                .foregroundStyle(warmWhite)
        }
        .buttonStyle(.plain)
    }
}
