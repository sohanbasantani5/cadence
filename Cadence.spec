# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

# cadence/data carries starter_dictionary.json (2,069 terms, 158 phonetic fixes);
# cadence/assets carries the Satoshi fonts, icons and logo. No user data, no DB,
# no API keys, no models/ or meetings/ are ever bundled.
datas = [('cadence/assets', 'cadence/assets'), ('cadence/data', 'cadence/data')]
binaries = []
hiddenimports = ['uiautomation', 'pynput.keyboard._win32', 'pynput.mouse._win32', 'cadence.ui.icons']
tmp_ret = collect_all('onnx_asr')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['cadence/__main__.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # CPU-only build: no PIL, no CUDA / NVIDIA runtime is ever collected.
    excludes=['PIL', 'torch', 'nvidia', 'cupy', 'tensorrt'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Cadence',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['cadence/assets/cadence.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Cadence',
)
