# Mission System Requirements

## Supported now

- Existing S2 orbit and Sagittarius A* visual systems.
- Camera orbit, zoom, pan focus, manual reset, and selected-star tracking.
- Dust, nebula, galactic disk, bulge/bar, far-galaxy, map, HDR/bloom rendering.

## Required core additions before 18 missions

1. Central deterministic simulation clock and state snapshot/restore.
2. Unified mission controller replacing the parallel `cinematic.py` and `mission_mode.py` paths.
3. Camera keyframes with target/follow target plus interpolation.
4. Data-driven visual cue layer limited to verified existing shader controls.
5. Fixed-FPS off-screen/frame-sequence recorder.
6. Reusable components for binary stars, illustrative stellar evolution, globular clusters, local/interstellar scale, Andromeda, and merger visualization.

## Scientific labelling

Infrared-style, stellar-lifecycle, binary, local-system, and merger content must be labelled as scientific visualization unless backed by a physical model and source data.
