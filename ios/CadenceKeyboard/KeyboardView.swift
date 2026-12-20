import SwiftUI

/// Cadence keyboard: a single compact toolbar plus tactile QWERTY / 123 keycaps.
struct KeyboardView: View {
    @ObservedObject var model: KeyboardModel

    private let keyboardBackground = Color(hex: 0x1C1A18)
    private let keyFill = Color(hex: 0x3A3632)
    private let specialFill = Color(hex: 0x2C2926)
    private let pasteFill = Color(hex: 0x2E2B28)
    private let warmWhite = Color(hex: 0xFAF8F5)
    private let espresso = Color(hex: 0x141210)
    private let keyShadow = Color(hex: 0x0F0E0D)
    private let amber = Color(hex: 0xD9AD62)

    private let keyHeight: CGFloat = 44
    private let keyRadius: CGFloat = 6
    private let rowSpacing: CGFloat = 9
    private let keySpacing: CGFloat = 6
    private let sideKeyWidth: CGFloat = 46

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
        VStack(spacing: rowSpacing) {
            toolbar
            if model.isNumberPad {
                numberPad
            } else {
                letterPad
            }
        }
        .padding(.horizontal, 6)
        .padding(.top, 4)
        .padding(.bottom, 8)
        .background(keyboardBackground)
    }

    // MARK: - Single top toolbar (48pt)

    private var toolbar: some View {
        HStack(spacing: 8) {
            Button {
                model.openSettings()
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(warmWhite)
                    .frame(width: 38, height: 38)
            }
            .buttonStyle(.plain)

            if !model.hasFullAccess {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(amber)
            }

            Spacer(minLength: 4)

            if model.pasteChip != nil {
                Button {
                    model.insertPasteChip()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "doc.on.clipboard")
                            .font(.system(size: 10, weight: .semibold))
                        Text("Paste last")
                            .font(.system(size: 12, weight: .medium))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 12)
                    .frame(height: 28)
                    .background(Capsule().fill(pasteFill))
                    .foregroundStyle(warmWhite)
                }
                .buttonStyle(.plain)
            }

            Spacer(minLength: 4)

            Button {
                model.startCadence()
            } label: {
                ZStack {
                    Circle().fill(warmWhite)
                    Image(systemName: "mic.fill")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(espresso)
                }
                .frame(width: 38, height: 38)
            }
            .buttonStyle(.plain)
        }
        .frame(height: 48)
        .padding(.horizontal, 4)
    }

    // MARK: - Letter layout

    private var letterPad: some View {
        VStack(spacing: rowSpacing) {
            keyRow(letters[0])
            keyRow(letters[1])
                .padding(.horizontal, 18)
            HStack(spacing: keySpacing) {
                iconKey(model.isShifted ? "shift.fill" : "shift",
                        fill: model.isShifted ? warmWhite : specialFill,
                        tint: model.isShifted ? espresso : warmWhite) {
                    model.isShifted.toggle()
                }
                .frame(width: sideKeyWidth)
                ForEach(letters[2], id: \.self) { character in
                    key(character) { model.insert(character) }
                }
                iconKey("delete.left", fill: specialFill) { model.backspace() }
                    .frame(width: sideKeyWidth)
            }
            HStack(spacing: keySpacing) {
                key("123", fill: specialFill, fontSize: 16) { model.isNumberPad = true }
                    .frame(width: sideKeyWidth)
                spacebar
                iconKey("return", fill: specialFill) { model.returnKey() }
                    .frame(width: 52)
            }
        }
    }

    // MARK: - Number layout

    private var numberPad: some View {
        VStack(spacing: rowSpacing) {
            ForEach(numbers, id: \.self) { row in
                HStack(spacing: keySpacing) {
                    ForEach(row, id: \.self) { character in
                        key(character) { model.insert(character) }
                    }
                }
            }
            HStack(spacing: keySpacing) {
                key("ABC", fill: specialFill, fontSize: 16) { model.isNumberPad = false }
                    .frame(width: sideKeyWidth)
                spacebar
                iconKey("delete.left", fill: specialFill) { model.backspace() }
                    .frame(width: sideKeyWidth)
                iconKey("return", fill: specialFill) { model.returnKey() }
                    .frame(width: 52)
            }
        }
    }

    private func keyRow(_ row: [String]) -> some View {
        HStack(spacing: keySpacing) {
            ForEach(row, id: \.self) { character in
                key(character) { model.insert(character) }
            }
        }
    }

    private var spacebar: some View {
        Button {
            model.space()
        } label: {
            Text("Cadence")
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(warmWhite.opacity(0.92))
                .frame(maxWidth: .infinity)
                .frame(height: keyHeight)
                .background(keycap(keyFill))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Key primitives

    private func key(
        _ label: String,
        fill: Color? = nil,
        fontSize: CGFloat = 21,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: fontSize, weight: .regular))
                .foregroundStyle(warmWhite)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity)
                .frame(height: keyHeight)
                .background(keycap(fill ?? keyFill))
        }
        .buttonStyle(.plain)
    }

    private func iconKey(
        _ systemName: String,
        fill: Color? = nil,
        tint: Color? = nil,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(tint ?? warmWhite)
                .frame(maxWidth: .infinity)
                .frame(height: keyHeight)
                .background(keycap(fill ?? specialFill))
        }
        .buttonStyle(.plain)
    }

    private func keycap(_ fill: Color) -> some View {
        RoundedRectangle(cornerRadius: keyRadius, style: .continuous)
            .fill(fill)
            .shadow(color: keyShadow, radius: 0, x: 0, y: 1)
            .overlay(
                RoundedRectangle(cornerRadius: keyRadius, style: .continuous)
                    .stroke(Color.white.opacity(0.06), lineWidth: 0.5)
            )
    }
}
