"""Absolute AI checks are distinct from a fast reading merely being still."""
import math


class AbsoluteReadingGuard:
    def __init__(self, tolerance=.006, lifetime=8.):
        self.tolerance = tolerance
        self.lifetime = lifetime
        self.reset()

    def reset(self):
        self.value = None
        self.hits = 0
        self.checked_at = -math.inf

    def observe(self, value, now):
        if not math.isfinite(value):
            self.reset()
            return
        agrees = (self.value is not None and now-self.checked_at<=self.lifetime
                  and abs(value-self.value)<=self.tolerance)
        self.hits = self.hits+1 if agrees else 1
        self.value, self.checked_at = value, now

    def confirms(self, value, now):
        return (self.hits>=2 and self.value is not None and math.isfinite(value)
                and now-self.checked_at<=self.lifetime
                and abs(value-self.value)<=self.tolerance)

    def needs_refresh(self, value, now, interval=3.):
        """Schedule real OCR before evidence expires, and after value changes."""
        return (not self.confirms(value, now)
                or now-self.checked_at >= min(interval, self.lifetime/2))
