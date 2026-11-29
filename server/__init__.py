"""Hum-tracker server package.

On ARM machines (e.g. an ARM VirtualBox VM), numba's compiler can crash with
"incomplete machine model ... UNREACHABLE executed" because it doesn't recognize
the virtual CPU. Compiling for a generic CPU avoids that. This must be set before
librosa/numba are imported, which is why it lives here.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
"""
import os
import platform

if platform.machine().lower() in ("aarch64", "arm64"):
    os.environ.setdefault("NUMBA_CPU_NAME", "generic")
