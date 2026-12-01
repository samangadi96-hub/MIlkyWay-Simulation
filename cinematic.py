"""Small, data-driven guided-camera missions for the Milky Way simulation."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Caption:
    start: float
    end: float
    title: str
    body: str


class RideWithS2Mission:
    """A 72-second accelerated tour of S2's 16.05-year orbit."""

    title = "RIDE WITH S2"
    follow_s2 = True
    duration = 72.0
    orbit_years = 16.05
    captions = (
        Caption(0.0, 15.0, "RIDE WITH S2", "A 16-year orbit around Sagittarius A* begins."),
        Caption(15.0, 32.0, "THE GALACTIC CENTRE", "S2 traces an eccentric orbit around a 4-million-solar-mass black hole."),
        Caption(32.0, 50.0, "ACCELERATING", "Gravity makes S2 move fastest as it approaches periapsis."),
        Caption(50.0, 72.0, "RELATIVITY IN MOTION", "Its orbit is one of our clearest tests of gravity near a supermassive black hole."),
    )

    def __init__(self) -> None:
        self.active = False
        self.elapsed = 0.0

    def start(self) -> None:
        self.active = True
        self.elapsed = 0.0

    def stop(self) -> None:
        self.active = False

    def advance(self, dt: float) -> bool:
        """Advance the timeline. Returns true when the closing frame is reached."""
        self.elapsed = min(self.duration, self.elapsed + max(0.0, dt))
        return self.elapsed >= self.duration

    @property
    def progress(self) -> float:
        return self.elapsed / self.duration

    @property
    def sim_years(self) -> float:
        return self.progress * self.orbit_years

    def camera_pose(self) -> tuple[float, float, float]:
        """Return azimuth, inclination, distance for the current shot."""
        p = self.progress
        # Ease the opening approach, then orbit with the subject.
        ease = p * p * (3.0 - 2.0 * p)
        azimuth = -0.7 + 2.0 * math.pi * p
        inclination = math.radians(63.0 - 18.0 * math.sin(math.pi * p))
        distance = 1.45 - 0.55 * ease + 0.18 * math.sin(math.pi * p)
        return azimuth, inclination, distance

    def caption(self) -> Caption:
        for item in self.captions:
            if item.start <= self.elapsed < item.end:
                return item
        return self.captions[-1]


class FallTowardSgrAMission:
    """A close approach to the central black hole, from the nuclear cluster."""

    title = "FALL TOWARD SAGITTARIUS A*"
    follow_s2 = False
    duration = 52.0
    orbit_years = 1.2
    captions = (
        Caption(0.0, 12.0, "FALL TOWARD SAGITTARIUS A*", "Descending through the crowded nuclear star cluster."),
        Caption(12.0, 27.0, "THE EVENT-HORIZON ENVIRONMENT", "Sagittarius A* contains roughly four million Suns in a tiny volume."),
        Caption(27.0, 42.0, "CURVED LIGHT", "Strong gravity bends light from the accretion flow behind the black hole."),
        Caption(42.0, 52.0, "AT THE CENTRE", "The dark central shadow is larger than the event horizon itself."),
    )

    def __init__(self) -> None:
        self.active = False
        self.elapsed = 0.0

    def start(self) -> None:
        self.active = True
        self.elapsed = 0.0

    def stop(self) -> None:
        self.active = False

    def advance(self, dt: float) -> bool:
        self.elapsed = min(self.duration, self.elapsed + max(0.0, dt))
        return self.elapsed >= self.duration

    @property
    def progress(self) -> float:
        return self.elapsed / self.duration

    @property
    def sim_years(self) -> float:
        return self.progress * self.orbit_years

    def camera_pose(self) -> tuple[float, float, float]:
        p = self.progress
        ease = p * p * (3.0 - 2.0 * p)
        azimuth = 0.38 + 0.32 * math.sin(p * math.pi * 1.4)
        inclination = math.radians(72.0 - 23.0 * ease)
        # Exponential approach preserves a strong sense of scale in the final shot.
        distance = 9.5 * math.pow(0.045, ease) + 0.28
        return azimuth, inclination, distance

    def caption(self) -> Caption:
        for item in self.captions:
            if item.start <= self.elapsed < item.end:
                return item
        return self.captions[-1]
