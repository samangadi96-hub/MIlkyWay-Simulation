"""Data-driven cinematic missions; intentionally independent of ModernGL."""
from __future__ import annotations
from dataclasses import dataclass, field
import math


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Caption:
    start: float
    end: float
    title: str
    text: str


@dataclass(frozen=True)
class Keyframe:
    time: float
    azimuth: float
    inclination: float
    distance: float
    target: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class VisualCue:
    """Optional time-keyed shader uniform overrides for a mission."""
    time: float
    uniforms: dict[str, float | tuple[float, float, float]] = field(default_factory=dict)


def _lerp_cue_value(va, vb, t: float):
    if isinstance(va, (tuple, list)) and isinstance(vb, (tuple, list)):
        return tuple(float(a) + (float(b) - float(a)) * t for a, b in zip(va, vb))
    return float(va) + (float(vb) - float(va)) * t


@dataclass(frozen=True)
class Mission:
    id: str
    title: str
    description: str
    duration: float
    sim_years: float
    keyframes: tuple[Keyframe, ...]
    captions: tuple[Caption, ...]
    follow_s2: bool = False
    visual_cues: tuple[VisualCue, ...] = ()

    def get_visual_state(self, time: float) -> dict[str, float | tuple[float, float, float]]:
        """Return smoothstep-interpolated shader uniform overrides at *time*."""
        if not self.visual_cues:
            return {}
        cues = sorted(self.visual_cues, key=lambda c: c.time)
        if time <= cues[0].time:
            return dict(cues[0].uniforms)
        if time >= cues[-1].time:
            return dict(cues[-1].uniforms)
        a, b = next(
            ((x, y) for x, y in zip(cues, cues[1:]) if x.time <= time <= y.time),
            (cues[-2], cues[-1]),
        )
        t = _smoothstep((time - a.time) / max(b.time - a.time, 0.001))
        keys = set(a.uniforms) | set(b.uniforms)
        out: dict[str, float | tuple[float, float, float]] = {}
        for key in keys:
            if key in a.uniforms and key in b.uniforms:
                out[key] = _lerp_cue_value(a.uniforms[key], b.uniforms[key], t)
            elif key in a.uniforms:
                out[key] = a.uniforms[key]
            else:
                out[key] = b.uniforms[key]
        return out


# Peak Einstein Ring alignment camera pose at t = 22.0s in Mission 03:
# source sits directly behind Sgr A* (0, 0, 0) along -cam_pos(t=22s).
_LENSING_ALIGN_AZ = 1.25
_LENSING_ALIGN_INC = math.radians(76.0)
_LENSING_SOURCE_DIR = (
    -math.sin(_LENSING_ALIGN_INC) * math.sin(_LENSING_ALIGN_AZ),
    -math.cos(_LENSING_ALIGN_INC),
    -math.sin(_LENSING_ALIGN_INC) * math.cos(_LENSING_ALIGN_AZ),
)
_LENSING_BASE_CUES = {
    "u_lensedSourceDir": _LENSING_SOURCE_DIR,
    "u_lensedSourceRadius": 0.022,
    "u_lensedSourceColor": (1.0, 0.92, 0.78),
    "u_einsteinGuideWeight": 0.0,
}


def _k(*values):
    return tuple(Keyframe(*v) for v in values)


MISSIONS = (
    Mission(
        "sgr_a",
        "JOURNEY INTO SAGITTARIUS A*",
        "Descend from the nuclear cluster to the black-hole environment.",
        52.0,
        1.2,
        _k(
            (0.0, 0.38, 1.26, 9.8, (0.0, 0.0, 0.0)),
            (18.0, 0.52, 1.12, 3.7, (0.0, 0.0, 0.0)),
            (38.0, 0.67, 0.93, 1.05, (0.0, 0.0, 0.0)),
            (52.0, 0.70, 0.86, 0.55, (0.0, 0.0, 0.0)),
        ),
        (
            Caption(0.0, 14.0, "JOURNEY INTO SAGITTARIUS A*", "Descending through the crowded nuclear star cluster."),
            Caption(14.0, 29.0, "THE EVENT-HORIZON ENVIRONMENT", "Sagittarius A* contains roughly four million Suns in a tiny volume."),
            Caption(29.0, 42.0, "CURVED LIGHT", "Strong gravity bends light from the accretion flow behind the black hole."),
            Caption(42.0, 52.0, "AT THE CENTRE", "The dark central shadow is larger than the event horizon itself."),
        ),
        follow_s2=False,
    ),
    Mission(
        "s2",
        "RIDE WITH S2",
        "Follow S2 through one accelerated 16-year orbit.",
        90.0,
        16.05,
        _k(
            (0.0, -0.7, 1.10, 2.4),
            (25.0, 0.8, 0.84, 1.25),
            (55.0, 3.2, 0.72, 0.9),
            (90.0, 5.58, 1.10, 2.0),
        ),
        (
            Caption(0.0, 22.0, "RIDE WITH S2", "S2 completes an eccentric orbit around Sagittarius A* every 16 years."),
            Caption(22.0, 55.0, "PERIAPSIS", "S2 accelerates dramatically near its closest approach."),
            Caption(55.0, 90.0, "A WEIGHABLE BLACK HOLE", "Its orbit reveals a black hole of about four million solar masses."),
        ),
        follow_s2=True,
    ),
    Mission(
        "lensing",
        "GRAVITATIONAL LENSING",
        "Observe spacetime curvature, Einstein rings, and warped accretion light.",
        55.0,
        2.5,
        _k(
            (0.0, 0.20, math.radians(66.0), 6.2, (0.0, 0.0, 0.0)),
            (14.0, 0.85, math.radians(73.0), 2.1, (0.0, 0.0, 0.0)),
            (22.0, 1.25, math.radians(76.0), 1.65, (0.0, 0.0, 0.0)),
            (30.0, 1.65, math.radians(75.0), 1.70, (0.0, 0.0, 0.0)),
            (44.0, 2.35, math.radians(84.5), 1.05, (0.0, 0.0, 0.0)),
            (55.0, 3.10, math.radians(70.0), 2.40, (0.0, 0.0, 0.0)),
        ),
        (
            Caption(0.0, 14.0, "SPACETIME CURVATURE", "Massive objects curve spacetime, deflecting starlight passing near Sagittarius A*."),
            Caption(14.0, 30.0, "THE EINSTEIN RING", "When a distant star aligns behind the black hole, its light stretches into arcs and an Einstein ring."),
            Caption(30.0, 44.0, "WARPED ACCRETION & PHOTON RING", "Light from the far side of the accretion disk bends over and under the shadow, framing the photon ring."),
            Caption(44.0, 55.0, "GRAVITATIONAL MAGNIFICATION", "Lensing magnifies distant background light - an illustrative distant star shown against Sgr A*."),
        ),
        follow_s2=False,
        visual_cues=(
            VisualCue(0.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 0.0, "u_diskIntensityScale": 0.45}),
            VisualCue(2.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 0.45}),
            VisualCue(12.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 0.45}),
            VisualCue(16.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 0.15}),
            VisualCue(28.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 0.15}),
            VisualCue(34.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 1.00}),
            VisualCue(52.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 1.0, "u_diskIntensityScale": 1.00}),
            VisualCue(55.0, {**_LENSING_BASE_CUES, "u_lensingMissionWeight": 0.0, "u_diskIntensityScale": 1.00}),
        ),
    ),
    Mission(
        "horizon",
        "EVENT HORIZON EXPLORER",
        "Skim past the ISCO (3 Rs) and photon sphere (1.5 Rs).",
        50.0,
        0.8,
        _k(
            (0.0, -0.35, math.radians(58.0), 2.80, (0.0, 0.0, 0.0)),
            (12.0, 0.35, math.radians(75.0), 0.55, (0.0, 0.0, 0.0)),
            (25.0, 1.45, math.radians(83.0), 0.30, (0.14 * math.cos(1.45), 0.03, -0.14 * math.sin(1.45))),
            (38.0, 2.55, math.radians(86.0), 0.24, (0.17 * math.cos(2.55), 0.03, -0.17 * math.sin(2.55))),
            (50.0, 3.40, math.radians(62.0), 1.35, (0.0, 0.0, 0.0)),
        ),
        (
            Caption(0.0, 12.0, "APPROACHING THE EVENT HORIZON", "Descending toward Sagittarius A* (4.15 million solar masses, Rs ~ 12.3 million km)."),
            Caption(12.0, 25.0, "INNERMOST STABLE ORBIT (3 Rs)", "No circular orbit can survive inside 3 Rs; Doppler beaming brightens approaching plasma."),
            Caption(25.0, 38.0, "PHOTON SPHERE & SHADOW", "At 1.5 Rs, photons orbit the black hole; the dark shadow spans 2.6 Rs across."),
            Caption(38.0, 50.0, "GRAVITATIONAL REDSHIFT", "Extreme spacetime curvature redshifts escaping light as we pull back from the horizon."),
        ),
        follow_s2=False,
        visual_cues=(
            VisualCue(0.0, {"u_horizonMissionWeight": 0.0, "u_horizonGuideWeight": 0.0}),
            VisualCue(2.0, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 0.0}),
            VisualCue(10.0, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 0.0}),
            VisualCue(14.0, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 1.0}),
            VisualCue(40.0, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 1.0}),
            VisualCue(45.0, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 0.0}),
            VisualCue(47.5, {"u_horizonMissionWeight": 1.0, "u_horizonGuideWeight": 0.0}),
            VisualCue(50.0, {"u_horizonMissionWeight": 0.0, "u_horizonGuideWeight": 0.0}),
        ),
    ),
    Mission(
        "dust_lane",
        "CROSS A GALACTIC DUST LANE",
        "Travel through a spiral arm's obscuring interstellar medium.",
        62.0,
        0.0,
        _k((0.0, 0.2, 0.55, 55.0), (22.0, 1.2, 0.82, 30.0), (43.0, 2.5, 1.05, 16.0), (62.0, 3.1, 0.68, 42.0)),
        (
            Caption(0.0, 22.0, "ABOVE THE DISK", "Spiral arms contain stars, gas, and dust."),
            Caption(22.0, 45.0, "INTERSTELLAR DUST", "Dust absorbs and scatters visible light."),
            Caption(45.0, 62.0, "STELLAR NURSERIES", "Dense molecular clouds provide the raw material for star formation."),
        ),
    ),
    Mission(
        "andromeda",
        "MILKY WAY FROM ANDROMEDA",
        "Pull back to a Local Group perspective.",
        70.0,
        0.0,
        _k((0.0, 0.0, 0.9, 35.0), (24.0, 0.5, 0.72, 120.0), (48.0, 1.5, 0.52, 520.0), (70.0, 2.4, 0.40, 1500.0)),
        (
            Caption(0.0, 22.0, "OUR GALAXY", "The Milky Way is a barred spiral galaxy."),
            Caption(22.0, 48.0, "THE LOCAL GROUP", "The Milky Way and Andromeda are the two largest nearby galaxies."),
            Caption(48.0, 70.0, "APPROACHING NEIGHBOURS", "They are approaching one another and will interact in the distant future."),
        ),
    ),
)


class MissionController:
    def __init__(self, missions=MISSIONS):
        self.missions = {m.id: m for m in missions}
        self.mission: Mission | None = None
        self.time = 0.0
        self.paused = False

    @property
    def active(self) -> bool:
        return self.mission is not None

    def start_mission(self, mission_id: str) -> None:
        self.mission = self.missions[mission_id]
        self.time = 0.0
        self.paused = False

    def stop_mission(self) -> None:
        self.mission = None
        self.time = 0.0
        self.paused = False

    def pause_mission(self) -> None:
        self.paused = True

    def resume_mission(self) -> None:
        self.paused = False

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def restart_mission(self) -> None:
        self.seek_mission(0.0)

    def seek_mission(self, time: float) -> None:
        self.time = max(0.0, min(time, self.mission.duration)) if self.mission else 0.0

    def skip_forward(self, seconds: float = 5.0) -> None:
        self.seek_mission(self.time + seconds)

    def skip_backward(self, seconds: float = 5.0) -> None:
        self.seek_mission(self.time - seconds)

    def update(self, dt: float) -> None:
        if self.mission and not self.paused:
            self.seek_mission(self.time + max(0.0, dt))

    def is_finished(self) -> bool:
        return bool(self.mission and self.time >= self.mission.duration)

    def get_progress(self) -> float:
        return self.time / self.mission.duration if self.mission else 0.0

    def get_current_caption(self) -> Caption | None:
        if not self.mission:
            return None
        return next(
            (c for c in self.mission.captions if c.start <= self.time < c.end),
            self.mission.captions[-1],
        )

    def _bracketing_keyframes(self) -> tuple[Keyframe, Keyframe, float]:
        assert self.mission is not None
        kfs = self.mission.keyframes
        a, b = next(
            ((x, y) for x, y in zip(kfs, kfs[1:]) if x.time <= self.time <= y.time),
            (kfs[-2], kfs[-1]),
        )
        t = _smoothstep((self.time - a.time) / max(b.time - a.time, 0.001))
        return a, b, t

    def apply_camera(self) -> tuple[float, float, float] | None:
        if not self.mission:
            return None
        a, b, t = self._bracketing_keyframes()
        return tuple(
            x + (y - x) * t
            for x, y in zip(
                (a.azimuth, a.inclination, a.distance),
                (b.azimuth, b.inclination, b.distance),
            )
        )

    def apply_target(self) -> tuple[float, float, float] | None:
        """Return interpolated look-at target for non-S2-following missions."""
        if not self.mission or self.mission.follow_s2:
            return None
        a, b, t = self._bracketing_keyframes()
        ta = a.target if a.target is not None else (0.0, 0.0, 0.0)
        tb = b.target if b.target is not None else (0.0, 0.0, 0.0)
        return tuple(x + (y - x) * t for x, y in zip(ta, tb))

    def get_visual_state(self) -> dict[str, float]:
        if not self.mission:
            return {}
        return self.mission.get_visual_state(self.time)

    @property
    def sim_years(self) -> float:
        return self.get_progress() * self.mission.sim_years if self.mission else 0.0
