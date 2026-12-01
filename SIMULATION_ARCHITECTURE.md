# Simulation Architecture

`MilkyWaySimulation` is the integration point. Each frame it updates clocks, S-star positions, camera state, LOD, then draws depth, stellar HDR, black hole, ISM, composite, bloom, map, and HUD passes.

The camera is an orbital camera around a pan target. S-star selection drives its smooth focus target. The S-star system owns its scientific orbital state; missions must request a target/follow mode rather than calculate a second S2 orbit.

The next core refactor is a `SimulationClock` owned by `main.py`, with one `advance()` call per frame. Mission control will supply an override rate/time mapping, while the normal simulation uses the ordinary speed multiplier.

Mission execution should use one data-driven controller: timeline -> camera keyframe/target -> clock policy -> existing visual settings -> HUD. It must save camera, clock, and visual state on entry and restore it on exit.
