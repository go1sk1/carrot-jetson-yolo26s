"""Process-local support for Windows Python packaged with Codex."""
import os
import sys
from pathlib import Path

_dll_handles = []


def configure_runtime():
    if sys.platform != 'win32' or _dll_handles:
        return
    base = Path(sys.base_prefix).resolve()
    # Codex's Python and Node share the packaged Microsoft C++ runtime.
    # Explorer does not inherit Codex's PATH. Keep these handles alive so
    # dependent DLLs remain discoverable, without changing the system PATH.
    if not any(p.name.startswith('OpenAI.CodexPrimaryRuntime.') for p in base.parents):
        return
    runtime = base.parent / 'node' / 'bin'
    if (runtime / 'msvcp140.dll').is_file():
        _dll_handles.append(os.add_dll_directory(str(runtime)))
