"""Full-duplex, 100% local Halo AI doorbell voice agent powered by AMD HRX Loom."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("home-voice-agent")
except PackageNotFoundError:
    __version__ = "0.1.0"
