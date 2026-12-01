# Simulation Audit

## Verified working systems

- `main.py` owns the ModernGL window, framebuffers, render passes, input, and the current simulation clocks.
- `camera.py` provides smooth orbit, pan/focus easing, zoom, cached view basis, and reset.
- `s_stars.py` provides a catalogued S-star cluster, Kepler/1PN-inspired orbit updates, picking, focus tracking, labels, orbit paths, and a shared OpenGL atlas HUD.
- `blackhole.py` plus `medium_blackhole_*` and billboard shaders provide the Sagittarius A* visual.
- Disk, bar, bulge, far-galaxy, dust/ISM, nebula, map, LOD, HDR, bloom, and post-processing passes are implemented and active.

## Confirmed limitations / risks

- Time is split between `sim_time` and `s_star_years` in `main.py`; cinematic code writes S-star time directly. A single clock owner is required before broad mission support.
- `mission_mode.py` contains data and a controller, but is not integrated with `main.py`; `cinematic.py` is a separate two-mission implementation. These must converge into one engine.
- Camera keyframes currently cover azimuth, inclination, and distance only. There is no saved/restored camera state or explicit target keyframe model.
- Current visual controls are hard-coded uniform assignments in `main.py`; no data-driven visual cue layer exists.
- No binary-star, stellar-evolution, globular-cluster, Solar-System/Oort-cloud, Andromeda, merger, or true infrared renderer exists. These missions require new reusable visualizations, clearly labelled when illustrative.
- PNG recording is real-time screen readback, not fixed-FPS deterministic export.
- The newly added mission menu is state-only; it has no rendered card UI. This upgrade explicitly defers menu work.

## Performance observations

- Startup run initialized OpenGL 3.3 on Intel UHD and rendered about 20-30 FPS with ~2.85M stars.
- Per-frame diagnostic printing and synchronous PNG screen readback can reduce frame rate.
- Existing shaders/FBOs are created once and resized correctly; retain this pattern for new systems.

## Reuse map for 18 missions

| Existing system | Missions it already helps support |
| --- | --- |
| S-stars + black hole | 1-4, especially S2 and central gravity visuals |
| Disk/bar/bulge/map/far galaxy | 5-8, 18 |
| Dust/nebula/ISM | 13-14 |
| Camera + LOD + HDR pipeline | all missions |

Binary stars (9), stellar lifecycle (10-11), globular clusters (12), local/interstellar-scale systems (15-17), and Andromeda/merger visualization (17-18) need new components.
