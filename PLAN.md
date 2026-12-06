# Tobor — plan

A 2D side-view robot sandbox. You build a robot from bones, joints, motors and
sensors, draw courses, and a learning algorithm trains a neural-network brain to
traverse terrain **it has never seen**. The browser is only the editor and the
viewer; all simulation and learning run in a native Rust backend.

## Decisions (from the kickoff)

| Topic | Decision |
|---|---|
| Audience | Personal sandbox. No accounts, budgets or scores. |
| View | Side-on, gravity down, y up. |
| Wheels | Allowed (continuous-rotation motors). |
| Goal of learning | **Generalisation.** Success is measured on courses the brain never trained on. |
| Terrain | Static in v1. Moving parts (seesaws, boxes, platforms) are a later phase. |
| Training time | Up to about an hour per run is acceptable. |
| Platform | Rust backend built for throughput; browser front end for editing and visualisation. |

Target machine: i7-10700 (8 cores / 16 threads), 32 GB, AMD GPU (no CUDA). So the
backend is CPU-parallel: one physics world per robot, spread over all cores.

## Architecture

```
 browser (web/)                         Rust backend (crates/)
 ┌───────────────────────┐   REST    ┌──────────────────────────────────┐
 │ Build  : robot editor │◄────────► │ server  axum, library, runs      │
 │ Course : terrain edit │   /ws     │   ├─ train   ES loop, curriculum │
 │ Train  : charts,      │◄────────► │   │    ├─ sim      Rapier2D      │
 │   replays, swarm,     │  JSON +   │   │    ├─ brain    MLP + ES      │
 │   brain view          │  binary   │   │    └─ terrain  generator     │
 └───────────────────────┘           │   └─ model   specs + protocol    │
                                     └──────────────────────────────────┘
```

| Crate | Package | Owns |
|---|---|---|
| `crates/model` | `tobor-model` | Every shared type: robot, course, brain, training config, stats, wire protocol, validation, the observation/action layout. **The contract.** TypeScript types are generated from it into `web/src/protocol/`. |
| `crates/sim` | `tobor-sim` | World construction on either physics engine (`tobor-physics` by default, Rapier2D as reference), motors, sensors, episode stepping and termination. Knows nothing about fitness or learning. |
| `crates/terrain` | `tobor-terrain` | Procedural course generator `(seed, difficulty, scale, features) → CourseSpec`. Pure and deterministic. |
| `crates/brain` | `tobor-brain` | MLP policy over a flat `f32` parameter vector, and the evolution-strategy optimiser. No physics dependency. |
| `crates/train` | `tobor-train` | Rollouts in parallel (rayon), fitness, curriculum, held-out evaluation, checkpoints, replay recording, headless CLI. |
| `crates/server` | `tobor-server` | HTTP + WebSocket API, on-disk library (`data/`), run lifecycle, live playground, serves `web/dist`. |
| `web/` | — | Vite + React + TypeScript. Canvas 2D rendering. |

Other folders: `presets/` (starter robots and courses, checked in), `data/`
(user library and training runs, git-ignored).

## Simulation semantics

Units are metres, kilograms, seconds, radians; +y is up; gravity is −9.81.

**Robot** (`RobotSpec`)
- *Parts*: capsules (bones: segment + radius) and circles (wheels). Designed in a
  rest pose in the robot's own design space. One part is the **core** (reference
  for progress, tilt, camera). Parts can be flagged **fragile**: touching terrain
  with one ends the episode as a fall.
- *Joints*: revolute hinges at an anchor point between two parts, with optional
  angle limits (0 = rest pose). Motor is `passive` (spring/damper), `servo`
  (brain sets a target angle inside the limits; an output of 0 means "hold the
  rest pose", so an untrained brain stands as designed) or `spin` (brain sets a
  target angular velocity — wheels). Every motor command follows the brain's
  output through a 50 ms first-order lag (`tobor_sim::MOTOR_RESPONSE_SECS`):
  without it, evolution found that flipping a joint at full torque every tick
  lets a robot buzz along the ground (measured on the hopper: actions
  reversing every tick, foot never lifting, 62 % of its distance skated).
- *Sensors*: user-placed **rangefinders** (ray from a part; reads proximity) and
  **contact** sensors. Always present without being placed: core tilt and
  velocity, goal direction, per-joint angle and speed, and a rhythmic clock.
- Robot parts collide with terrain only, never with each other (v1).

**Brain I/O** is defined once, by `tobor_model::io_layout`, and used by the
simulator, the trainer and the brain view. Every input is bounded by
construction (roughly [−1, 1]); there is no running normaliser. Nothing in the
observation is an absolute position — that is what makes generalisation possible.

**Course** (`CourseSpec`): static polylines, a start point, a goal point.
- The robot spawns with the bottom of its bounding box just above `start`.
- **Reached** = any part comes within `goal_radius` of the goal.
- **Progress** = `1 − (closest core-to-goal distance) / (start-to-goal distance)`.
  This assumes roughly direct courses; winding courses need the shortest-path
  field listed under later phases.
- **Mirroring**: if the goal is left of the start, the simulator mirrors the
  course so the robot always travels toward +x. Frames are reported in that
  canonical frame with a `mirrored` flag; the renderer flips the robot layer.
  The brain therefore only ever learns one direction.

**Episodes** end on: goal reached, fragile part touched, out of bounds, stalled
(no new best progress for a few seconds), or time limit. Stall termination is
what keeps early generations cheap.

**Determinism**: a rollout is a pure function of (robot, course, brain params,
seed). It must be bit-identical no matter what else runs alongside, so a replay
always shows exactly what training scored.

## Learning design

- **Policy**: MLP, default two hidden layers of 32 tanh units, tanh outputs.
  A few thousand parameters.
- **Optimiser**: OpenAI-style evolution strategy — antithetic sampling, centred
  rank shaping, Adam on the mean, weight decay. Default population 256. It sits
  behind a small ask/tell interface so another optimiser can be swapped in.
- **Fitness** per episode: progress, plus a finish bonus that grows with speed,
  divided by a gait-quality factor `1 + w·posture + w·slip + w·action_change`
  (core tilt and crouch, feet skating, jittery commands — all measured by the
  simulator), minus small energy and fall penalties. Dividing rather than
  subtracting matters: subtracted penalties large enough to change the gait
  made standing still (or falling over at once) the best early strategy.
  An individual's fitness is its mean over the generation's courses. See
  `FitnessWeights`; `tobor-train gait` measures and draws a champion's gait.
- **Training distribution**: each generation every individual runs the same K
  fresh procedurally generated courses (default 6), plus the saved courses
  chosen for that training session (up to 4 per generation, rotating). Each
  session picks its own saved courses (`TrainConfig::practice_courses`); a
  course's "practise on it by default" switch only pre-ticks it. K may be 0,
  which trains on the chosen saved courses alone: the robot then learns those
  courses specifically and the difficulty level does not move. Obstacle sizes
  scale with the robot's size, so difficulty means the same thing for a small
  rover and a tall biped.
- **Terrain features**: flat, slopes, rough ground, steps, stairs, gaps, hurdles.
  Each can be switched off per run.
- **Curriculum**: difficulty 0→1 rises automatically when the champion completes
  most of the harder half of the current courses, while easier courses stay in
  the mix. Obstacle magnitudes grow with the square of difficulty, up to maxima
  (in robot heights) that the most capable preset cannot fully clear, so the
  level a run reaches measures the body's capability.
- **Randomisation**: small per-episode jitter in motor strength, friction and
  sensor readings, so the brain does not depend on exact physics.
- **Measuring generalisation** (the headline number): every few generations the
  champion runs (a) a fixed validation set of generated courses whose seeds are
  never used for training, (b) every saved course the session does not
  practise on (held out), and (c) every saved course it does practise on, to
  show how well it has learned them. The UI plots the "new terrain" completion
  rate next to the practice score.

Throughput target: ≥ 1,000,000 physics steps per second across all cores for
the biped preset.

**Measured in wave 1 (Rapier2D, 2 physics steps per tick):** biped ≈ 190–220k
ticks/s ≈ 380–440k physics steps/s on 16 threads; rover ≈ 300–340k ticks/s.
That is under half the target, and profiling shows the time is Rapier's fixed
per-step overhead on tiny worlds, not our code. Decision: training proceeds on
the Rapier simulator so nothing is blocked, while a purpose-built engine
(`crates/physics`, `tobor-physics`) is written in parallel — one articulated
robot against static terrain, no generic broad phase or island machinery, no
allocation per step. If it passes the simulator's existing test suite it
replaces Rapier behind the unchanged `tobor-sim` API; Rapier stays as the
reference backend.

**Outcome:** it did. `tobor-physics` is now the default engine. The same 50
simulator tests pass on both engines. Through whole episodes it runs about
6–9× Rapier's rate: on 16 threads roughly 1.7–1.9M ticks/s for the biped and
2.3–2.7M for the rover (one tick = 1/60 s of simulated time, one physics step
of 8 sub-steps). Training on it (before the tuning pass below): the rover
reached 100 % unseen completion in about 5 s; the biped 84 % at generation
60, about 90 s in (12 minutes on Rapier).

**Tuning pass (measured with `tobor-train gait`).** The biped's learned gait
was a low bound: torso pitching 37–54° on average (5–95 % range up to 97°),
hips at ~0.7 of standing height, flight in 29–45 % of ticks, feet sliding in
37–66 % of contact ticks. With the gait-quality fitness terms, the 50 ms
motor response and course-scaled time limits it alternates its feet (one
stance per foot per clock cycle), with mean torso tilt 12–18°, hips at
0.88–0.97 of standing height and slip 23–30 % (two seeds, 200 generations).
The terrain maxima were raised about fivefold (in robot heights) with a
quadratic difficulty curve, because the rover cleared the old difficulty 1
(and twice it) without a failure; it now completes 4–6 of the 8 hardest
validation courses, the dog 2–4, the biped none, so the curriculum level is
a measure of the body. Rapier remains selectable for cross-checks with
`--features tobor-sim/backend-rapier` (or `--features backend-rapier` when
building `tobor-sim` itself). Brains do not transfer exactly between engines.

## Wire protocol

Defined in `crates/model/src/protocol.rs`; that file is authoritative.

- **REST** `/api/robots`, `/api/courses` (list/get/put/delete), `/api/runs`
  (list, detail with full history, delete), `POST /api/generate-course`
  (preview what the trainer generates; can be saved and edited).
- **WebSocket** `/ws`, JSON messages tagged by `type`:
  - *Playground*: start a live 60 Hz simulation of a robot on a course, drive
    its motors by hand, reset, stop.
  - *Training*: start / pause / resume / stop a run. One run at a time; it uses
    every core. The server pushes per-generation stats and periodic evaluation
    stats to all clients.
  - *Replays*: request the champion, or a sample of the population ("swarm"),
    at any checkpointed generation on any course (library, generated, inline).
- **Binary frames** carry trajectories: a 32-byte header then `f32` data,
  `[robot][frame][x, y, angle per part … extra]`. For champion replays the extra
  block holds every neuron's activation so the brain view can animate.

## Front end

Four tabs, read left to right as the steps of the workflow, over one shared
canvas viewport (pan, zoom, y-up, grid). The first two are editors; each tab
has one "next step" button leading to the tab after it.

- **1 Robots** — tools for bone, wheel, joint, sensor, select/move; inspector for
  motor type, torque, limits, fragile, core; undo/redo; snapping; live validation;
  "Test drive" runs the robot in the playground under keyboard control.
- **2 Courses** — freehand ground drawing with simplification, point editing,
  stamps (stairs, gap, ramp, bumps), start and goal flags, a "practise on it by
  default" switch, "Generate" to pull a procedural course at a chosen
  difficulty, robot silhouette for scale.
- **3 Train** — the current robot's brains (each one a saved training run).
  "Train a new brain" opens a dialog: choose what it practises on (generated
  terrain on or off, and which saved courses), with advanced settings
  collapsed. Start, pause, stop, "train it more"; live charts; results in
  three groups (courses it practises on, new terrain it has never practised
  on, saved courses it has not practised on); an arena replaying the best
  brain on the current course, variations overlay, generation timeline
  scrubber, brain view with live activations.
- **4 Run** — the current robot, one of its brains, and the current course or
  random terrain; the outcome is stated in plain words; "try every saved
  course" fills a results table.

Rules the interface keeps:

- **One current robot and one current course** for the whole app. The library
  highlight shows them and every picker is a view of the same state, so no
  tab can show a different robot from the one selected.
- **Training and replay are separate things.** Training runs in the background
  on the server; a top-bar indicator shows it on every tab. The arena only
  ever shows a replay, is labelled as one, plays once and rests on its
  outcome.
- **Brains are saved automatically** and a new one never replaces another.
  Only one trains at a time; starting another offers to stop the first.
- **Explanations live in tooltips.** Panels show labels, values, results and
  messages that need action; a small info marker shows where an explanation
  is available.
- Both editors have Save and an undoable Revert to the saved version.
- **It fits windows from 800 × 600 up** without sideways scrolling. Below
  1200 px the library is a slide-over drawer; below 1000 px the right-hand
  panel is one too; below 900 px the less-used top-bar actions move into a
  menu. The arena header always stays on one line.

Every robot shows its training status wherever it is listed: untrained,
training now, trained (with how often it reaches the goal on new terrain), or
trained on an earlier version of its body (`RunSummary::robot_current`).

The interface uses plain words for the trainer's terms: brain (a run and its
champion), best brain (champion), variations (population), score (fitness),
new terrain (validation set), saved courses it has not practised on
(held-out library courses), not training (stopped).

## Build order

Work is done by parallel agents, each owning a disjoint directory. The model
crate and this plan are written first so every agent builds against the same
contract.

| Wave | Work (one agent each) | Exit check |
|---|---|---|
| 0 | Workspace scaffold, `model` crate, generated TS types, presets. | `cargo test -p tobor-model` passes; types generated. |
| 1 | `sim` · `terrain` · `brain` · web shell + robot editor + course editor | Each crate's tests pass; sim benchmark reported; web builds and both editors work against fixtures. |
| 2 | `train` (+ headless CLI) · `server` (library, playground, static files) · web Train workspace (against the protocol, with a mock) · `physics` (custom engine, standalone) | A headless run shows fitness rising on a preset; editors save/load through the server; test drive works; physics engine benchmarked against Rapier. |
| 3 | Server training/replay endpoints · port `sim` onto `physics` if it earned it | Full loop in the browser: train, watch, replay on a held-out course. |
| 4 | Tuning pass on real runs (reward, curriculum, hyper-parameters, presets) | Rover and at least one legged preset reach a meaningful unseen completion rate inside the hour budget. |

Ports: the server listens on 127.0.0.1:7717 (`tobor_model::DEFAULT_PORT`); the
web dev server is on 7718 and proxies `/api` and `/ws` to it. (5173 and 8787
are taken by other programs on this machine.)

## Rules for agents

- Stay inside your directory. `crates/model` is read-only for everyone but the
  orchestrator: if a shared type is missing, define it locally and say so in
  your report.
- Declare dependencies in your own crate's `Cargo.toml`; do not edit the root
  manifest. Several agents share one `target/` directory, so cargo may wait on a
  lock — that is expected.
- Check current crate APIs on docs.rs rather than relying on memory (Rapier,
  axum, rand and ts-rs all change between versions).
- Every crate ships tests that prove its contract. Report measured numbers, and
  report anything left undone or unverified.
- Do not commit.

## Later phases

- Moving terrain: seesaws, loose boxes, moving platforms.
- Shortest-path progress field for winding or vertical courses.
- Failure heatmap on the terrain; milestone highlight reel.
- Self-collision option; pistons and springs; welded compound parts.
- Recurrent brains; a gradient-based optimiser (PPO) as an alternative if
  evolution plateaus on hard legged gaits.
- Export/import of robot + brain + course bundles.
- Evolving bodies — its own phase, described below.

## Future phase: evolving bodies

Let evolution change the robot's body as well as its brain, starting from the
user's design, and judge bodies by the same headline number: completion on
unseen courses.

Two stages, cheapest first:

1. **Tuning a body (same structure).** Proportions and settings change; the set
   of parts, joints and sensors does not: bone lengths and radii, wheel sizes,
   densities, joint limits, motor torque and speed, rangefinder angles and
   ranges. Because the structure is fixed the brain's inputs and outputs do not
   change, so the body parameters are simply appended to the vector the
   evolution strategy already optimises — each individual is a slightly
   different body and brain together. The cost is one robot blueprint per
   individual instead of one per run.
2. **Changing structure.** Mutations add, remove, split or duplicate limbs,
   joints, motors and sensors. An outer loop keeps a small population of bodies.
   A child inherits its parent's brain, re-mapped by joint and sensor id (new
   inputs and outputs start at zero weight), trains for a fixed budget, and is
   then scored. New structures get a grace period so a promising body is not
   discarded before its brain has adapted.

Rules that keep it honest:

- Terrain size is pinned to the user's original design. Today terrain scales
  with the robot being trained; if it kept doing so, terrain would grow with the
  body and longer legs could never pay off.
- Budgets on overall size, mass and total motor power, so "grow until the
  obstacles are trivial" is not a free win.
- The user chooses what may change: lock parts, set ranges, keep left/right
  pairs mirrored.
- Every candidate passes the same validation and limits as a hand-built robot.
- A body's fitness is unseen-course completion after training, not its training
  score.

Experience:

- The generation timeline shows the body morphing alongside the gait.
- Race the current body variants against each other on one course.
- A family tree of variants; any of them can be adopted into the library as a
  normal, editable robot, so design alternates between the user and evolution.

What it needs from the current design:

- Already in place: part, joint and sensor ids are stable and the brain layout
  is keyed by them (brain inheritance); the optimiser works on a flat vector
  (stage 1); robot blueprints are cheap to build.
- To extend: a run, its checkpoints and its replays assume one fixed robot. They
  need a body per checkpoint and per replayed robot.
- Stage 2 multiplies training cost by the number of bodies, so it depends on the
  fast physics engine.
