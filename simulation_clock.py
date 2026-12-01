"""Single deterministic owner for ordinary and mission simulation time."""
from dataclasses import dataclass

@dataclass
class SimulationClock:
    star_years_per_second: float = 2.0
    sim_time: float = 0.0
    s_star_years: float = 0.0
    speed: float = 1.0
    paused: bool = False

    def advance(self, real_dt: float) -> None:
        if self.paused: return
        dt = max(0.0, real_dt) * self.speed
        self.sim_time += dt
        self.s_star_years += dt * self.star_years_per_second

    def set_mission_time(self, *, sim_time: float | None = None, s_star_years: float | None = None) -> None:
        if sim_time is not None: self.sim_time = float(sim_time)
        if s_star_years is not None: self.s_star_years = float(s_star_years)

    def reset(self) -> None:
        self.sim_time = self.s_star_years = 0.0
