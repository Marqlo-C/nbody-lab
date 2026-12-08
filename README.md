# N-Body Lab

A live 2D gravity simulation that runs in the browser. Thousands of bodies pull on each other in real time.

**Live:** https://nbody.marqlott.dev

## Features
- **Barnes-Hut quadtree** (θ = 0.7): distant clusters act as a single mass, so each force costs O(log n). Switch to **exact O(n²)** to see the frame rate drop.
- **Kick-drift-kick leapfrog** integration. It's symplectic, so energy oscillates around the true value instead of drifting away. Energy drift is shown live.
- **Presets:**
  - solar system with an asteroid belt
  - the figure-eight three-body orbit (Chenciner–Montgomery)
  - galaxy collision
  - cold cloud collapse
- **Interaction:**
  - drag to launch a body
  - scroll or pinch to zoom
  - `Space` pauses, `Q` shows the quadtree, `T` toggles trails

## Implementation
Vanilla JS on a 2D canvas, with no dependencies and no build step. Bodies and quadtree nodes are stored in flat typed arrays, and the tree is rebuilt every step.

| File | What it holds |
| --- | --- |
| `nbody.js` | the simulation, rendering and input |
| `css/lab.css` | page styles |
| `css/site.css` | the shared styles from [marqlott.dev](https://marqlott.dev) |

To run it locally, serve the folder (for example with `python3 -m http.server`) and open `index.html`.

The project grew out of my Python project benchmarking RK4 against Velocity-Verlet on NASA JPL Horizons data.
