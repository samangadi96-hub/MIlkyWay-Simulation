"""State model for the in-window mission-selection page."""
from dataclasses import dataclass

@dataclass
class MissionMenu:
    selected: int = 0
    open: bool = False
    _was_paused: bool = False

    def show(self, sim_paused: bool):
        self.open, self._was_paused = True, sim_paused
        return True  # caller pauses simulation

    def close(self):
        self.open = False
        return self._was_paused

    def next(self, count: int): self.selected = (self.selected + 1) % count
    def previous(self, count: int): self.selected = (self.selected - 1) % count
    def select(self, index: int, count: int): self.selected = max(0, min(int(index), count - 1))
