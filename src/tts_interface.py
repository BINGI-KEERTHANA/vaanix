"""Common TTS engine interface for VaaniX.

Phase 1 introduces this interface to support future multi-language engines
without changing existing Telugu inference behavior.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class TTSEngineBase(ABC):
    """Minimal common interface for TTS engines."""

    language_code: str
    engine_id: str

    @abstractmethod
    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        """Synthesize text to (audio_float32_mono, sample_rate)."""
        raise NotImplementedError
