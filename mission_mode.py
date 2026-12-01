"""Data-driven cinematic missions; intentionally independent of ModernGL."""
from __future__ import annotations
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Caption: start: float; end: float; title: str; text: str
@dataclass(frozen=True)
class Keyframe: time: float; azimuth: float; inclination: float; distance: float
@dataclass(frozen=True)
class Mission:
    id: str; title: str; description: str; duration: float; sim_years: float
    keyframes: tuple[Keyframe, ...]; captions: tuple[Caption, ...]; follow_s2: bool = False

def _k(*values): return tuple(Keyframe(*v) for v in values)

MISSIONS = (
    Mission("s2", "RIDE WITH S2", "Follow S2 through one accelerated 16-year orbit.", 90., 16.05,
        _k((0,-.7,1.10,2.4),(25,.8,.84,1.25),(55,3.2,.72,.9),(90,5.58,1.10,2.0)),
        (Caption(0,22,"RIDE WITH S2","S2 completes an eccentric orbit around Sagittarius A* every 16 years."), Caption(22,55,"PERIAPSIS","S2 accelerates dramatically near its closest approach."), Caption(55,90,"A WEIGHABLE BLACK HOLE","Its orbit reveals a black hole of about four million solar masses.")), True),
    Mission("sgr_a", "FALL TOWARD SAGITTARIUS A*", "Descend from the nuclear cluster to the black-hole environment.", 52., 1.2,
        _k((0,.38,1.26,9.8),(18,.52,1.12,3.7),(38,.67,.93,1.05),(52,.70,.86,.55)),
        (Caption(0,16,"THE GALACTIC CENTRE","A dense cluster surrounds Sagittarius A*."), Caption(16,35,"CURVED LIGHT","Strong gravity bends light around the black hole."), Caption(35,52,"EVENT-HORIZON ENVIRONMENT","The dark shadow is larger than the event horizon itself."))),
    Mission("dust_lane", "CROSS A GALACTIC DUST LANE", "Travel through a spiral arm's obscuring interstellar medium.", 62., 0.,
        _k((0,.2,.55,55),(22,1.2,.82,30),(43,2.5,1.05,16),(62,3.1,.68,42)),
        (Caption(0,22,"ABOVE THE DISK","Spiral arms contain stars, gas, and dust."), Caption(22,45,"INTERSTELLAR DUST","Dust absorbs and scatters visible light."), Caption(45,62,"STELLAR NURSERIES","Dense molecular clouds provide the raw material for star formation."))),
    Mission("andromeda", "MILKY WAY FROM ANDROMEDA", "Pull back to a Local Group perspective.", 70., 0.,
        _k((0,.0,.9,35),(24,.5,.72,120),(48,1.5,.52,520),(70,2.4,.40,1500)),
        (Caption(0,22,"OUR GALAXY","The Milky Way is a barred spiral galaxy."), Caption(22,48,"THE LOCAL GROUP","The Milky Way and Andromeda are the two largest nearby galaxies."), Caption(48,70,"APPROACHING NEIGHBOURS","They are approaching one another and will interact in the distant future."))),
)

class MissionController:
    def __init__(self, missions=MISSIONS): self.missions={m.id:m for m in missions}; self.mission=None; self.time=0.; self.paused=False
    def start_mission(self, mission_id): self.mission=self.missions[mission_id]; self.time=0.; self.paused=False
    def stop_mission(self): self.mission=None; self.paused=False
    def pause_mission(self): self.paused=True
    def resume_mission(self): self.paused=False
    def toggle_pause(self): self.paused=not self.paused
    def restart_mission(self): self.seek_mission(0.)
    def seek_mission(self, time): self.time=max(0.,min(time,self.mission.duration)) if self.mission else 0.
    def skip_forward(self, seconds=5.): self.seek_mission(self.time+seconds)
    def skip_backward(self, seconds=5.): self.seek_mission(self.time-seconds)
    def update(self, dt):
        if self.mission and not self.paused: self.seek_mission(self.time+max(0.,dt))
    def is_finished(self): return bool(self.mission and self.time >= self.mission.duration)
    def get_progress(self): return self.time/self.mission.duration if self.mission else 0.
    def get_current_caption(self):
        if not self.mission: return None
        return next((c for c in self.mission.captions if c.start <= self.time < c.end), self.mission.captions[-1])
    def apply_camera(self):
        if not self.mission: return None
        a,b=next(((x,y) for x,y in zip(self.mission.keyframes,self.mission.keyframes[1:]) if x.time <= self.time <= y.time),(self.mission.keyframes[-2],self.mission.keyframes[-1]))
        t=(self.time-a.time)/max(b.time-a.time,.001); t=t*t*(3-2*t)
        return tuple(x+(y-x)*t for x,y in zip((a.azimuth,a.inclination,a.distance),(b.azimuth,b.inclination,b.distance)))
    @property
    def sim_years(self): return self.get_progress()*self.mission.sim_years if self.mission else 0.
