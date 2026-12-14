"""Fail-closed temporal filter for live micrometer readings."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class ReadingCandidate:
    value_mm: float
    confidence: float
    source: str
    geometry_error_mm: float = 0.0


@dataclass(frozen=True)
class ReadingDecision:
    value_mm: float
    confidence: float
    accepted: bool
    held: bool
    reason: str


class RobustReadingFilter:
    """Accept repeatable motion, but hold isolated/weak jumps for confirmation."""

    def __init__(
        self,
        initial_value_mm: float,
        *,
        minimum_confidence: float = 0.38,
        maximum_frame_step_mm: float = 0.12,
        confirmation_frames: int = 2,
    ) -> None:
        if not math.isfinite(initial_value_mm):
            raise ValueError("initial micrometer reading must be finite")
        self.minimum_confidence = float(minimum_confidence)
        self.maximum_frame_step_mm = float(maximum_frame_step_mm)
        self.confirmation_frames = max(2, int(confirmation_frames))
        self._value_mm = float(initial_value_mm)
        self._velocity_mm_s = 0.0
        self._last_time: float | None = None
        self._pending_value: float | None = None
        self._pending_count = 0

    @property
    def value_mm(self) -> float:
        return self._value_mm

    def reset(self, value_mm: float, *, now: float | None = None) -> ReadingDecision:
        if math.isfinite(value_mm):
            self._value_mm = float(value_mm)
            self._velocity_mm_s = 0.0
            self._last_time = time.monotonic() if now is None else float(now)
            self._clear_pending()
        return ReadingDecision(self._value_mm, 1.0, True, False, "verified-anchor")

    def update(
        self,
        candidates: list[ReadingCandidate] | tuple[ReadingCandidate, ...],
        *,
        image_confidence: float,
        motion_score: float,
        now: float | None = None,
    ) -> ReadingDecision:
        timestamp = time.monotonic() if now is None else float(now)
        dt = 1.0 / 30.0 if self._last_time is None else min(
            0.25, max(1.0 / 120.0, timestamp - self._last_time)
        )
        self._last_time = timestamp
        usable = [
            item for item in candidates
            if math.isfinite(item.value_mm) and math.isfinite(item.confidence)
        ]
        if not usable:
            return self._hold("no-candidate")

        image_confidence = _clip01(image_confidence)
        predicted = self._value_mm + self._velocity_mm_s * dt
        best = max(
            usable,
            key=lambda item: (
                _clip01(item.confidence) * (0.35 + 0.65 * image_confidence) * 2.35
                - abs(item.value_mm - predicted) / 0.018
                - abs(item.geometry_error_mm) / 0.020
            ),
        )
        confidence = _clip01(best.confidence) * (0.35 + 0.65 * image_confidence)
        jump = abs(float(best.value_mm) - self._value_mm)
        motion_level = _clip01(float(motion_score) / 1.5)
        expected_step = abs(self._velocity_mm_s) * dt
        continuity_limit = min(
            self.maximum_frame_step_mm,
            max(0.012, 0.014 + expected_step * 2.0 + motion_level * 0.012),
        )
        if confidence < self.minimum_confidence:
            self._clear_pending()
            return self._hold("low-confidence", confidence)
        if jump > self.maximum_frame_step_mm:
            self._clear_pending()
            return self._hold("implausible-jump", confidence)

        if jump > continuity_limit:
            tolerance = max(0.012, continuity_limit * 0.60)
            if self._pending_value is not None and abs(best.value_mm - self._pending_value) <= tolerance:
                self._pending_count += 1
                self._pending_value = (self._pending_value + float(best.value_mm)) * 0.5
            else:
                self._pending_value = float(best.value_mm)
                self._pending_count = 1
            if self._pending_count < self.confirmation_frames or confidence < 0.56:
                return self._hold("jump-awaiting-confirmation", confidence)
        else:
            self._clear_pending()

        previous = self._value_mm
        target = float(best.value_mm)
        alpha = 1.0 if jump <= 0.002 else (0.38 if jump <= 0.006 and motion_level < 0.5 else 0.78)
        self._value_mm = previous + alpha * (target - previous)
        observed_velocity = max(-3.0, min(3.0, (self._value_mm - previous) / dt))
        self._velocity_mm_s = 0.72 * self._velocity_mm_s + 0.28 * observed_velocity
        self._clear_pending()
        return ReadingDecision(self._value_mm, confidence, True, False, "accepted")

    def _clear_pending(self) -> None:
        self._pending_value = None
        self._pending_count = 0

    def _hold(self, reason: str, confidence: float = 0.0) -> ReadingDecision:
        self._velocity_mm_s *= 0.72
        return ReadingDecision(self._value_mm, _clip01(confidence), False, True, reason)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
