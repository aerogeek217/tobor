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

**Legged pass (measured, 120 generations, seeds 1 and 2 unless stated).**
Default settings throughout. Biped all-difficulty validation 14/32 and 9/32
(mean tilt 16–19°, hips at 0.81–0.97). The same biped with feet (driven
ankles) reached 16 and 14; feet plus six forward rangefinders instead of
three reached 14 and 14 with the best gait in both seeds: tilt 11°, hips at
0.99–1.00, slip 16–17 %, flight 16 %. A 64×64 brain gave 13 and 16 with a
worse gait. An hour-long run of the footed, six-ray biped (seed 1, 495
generations) plateaued: 12–15/32 from minute 7 to minute 60, curriculum
level 0.45–0.50, at most 1/8 in the third difficulty bin and 0/8 in the
hardest. Its gait at the end: tilt 11.8°, hips at 1.02, slip 16 %, flight 19 %.
Most failures were at gaps, hurdles and ledges. The hopper's stall is a trap at
the start of training: until it can hop, a hop that ends in a fall scores below
standing still. The default hopper (seed 1) stood still until about generation
90, with curriculum level 0 throughout. Fall penalty 0.03 got it hopping by
generation 40–60 in both seeds, but it finished level with the default (25 and
22 against 16 and 31). A bent-knee rest pose made the trap worse (0/32 in both
seeds). The dog (69 %, seed 1) and the biped were no worse with fall penalty
0.03, but no default was changed on this evidence.

**Walker plateau diagnosis (measured, 120 generations, default settings,
seed 1 unless stated).** The Walker preset's feet weigh 150 (not 50): with
light feet under a heavy body the rest pose settled too slowly (core speed
0.0014 after 1 s, test limit 0.001); now 0.0002. It walks as before: 15/32 and
16/32 (seeds 1 and 2), tilt 9.9° and 8.0°, hips 1.00 and 0.98. The plateau at
level 0.40–0.45 is not the terrain mix: trained on gaps alone, hurdles alone or
steps and stairs alone it stalls at the same level 0.40. Near the frontier a
course is completed by nearly the whole population or by almost none of it.
At hurdles and steps about 90 % of candidates stall in front of the obstacle
with almost the same progress (0.63 ± 0.08 on one course), so those courses
rank nobody for crossing. Course sampling is not the limit either: two
gradients estimated on independent sets of 6 courses agree with cosine 0.43.
It is exploration. Practising only three fixed hurdle courses (hurdles
0.07–0.22 robot heights, walls and wedges), σ 0.04 and the default 0.08 learn
none of them in 150 generations, while σ 0.16 learns all three and reaches
18/32 on validation from those courses alone. But σ 0.16 on the normal task
gives a crude crouching gait (tilt 37°, hips at 0.72–0.75, 61–68 % of actions
saturated) for 16/32 and 17/32 at level 0.55. Three learner changes did not
beat seed noise and were not kept: per-kind single-obstacle "focus" courses
(2 of 6, difficulty kept where the population's completion is 25–60 %):
13/32, seed 1. Half the antithetic pairs at σ 0.16, weighted 1/2: 14/32 and
12/32, gait kept. A fall penalty capped at half of what the episode earned:
the hopper left level 0 at generation 75 (seed 1; the default never did
within 120) and 92 (seed 2; the default at 69), finishing at 10/32 and 7/32
against 5/32 and 10/32.

**Walker plateau, third pass (measured; default settings, seeds 1–3, mean of
the last three evaluations at 120 generations).** Unchanged learner: 13.3,
12.3 and 15.3 of 32 (final 15, 16, 15; level 0.40, 0.45, 0.40; tilt 8–10°).
Probing the whole population at plateau checkpoints on 60–120 fresh courses
at the curriculum's spread: at σ 0.08 a few candidates do get past the
obstacle the champion stalls at (0–23 of 256 at steps, stairs and hurdles,
many more at gaps) and the ranking already puts them high (mean centred rank
+0.13 to +0.47). Getting past is a trait of the candidate, not luck:
crossings on one half of the failed courses correlate 0.34 and 0.54 (seeds 3
and 1) with crossings on the other half, and crossers also fail fewer easy
courses and walk better (gait divisor correlation −0.29 and −0.31), so it
is no trade-off. The generation's rank gradient points 0.34 of the way
(cosine) toward the crossing gradient over 120 courses, 0.20 per 6-course
generation; courses the champion completes carry about 90 % of the fitness
variance. Everything tried offline to raise that alignment failed: per-course
rank or z-score normalisation (cosine 0.19–0.24), finish bonus 0–0.5
(0.29–0.39), weighting courses by difficulty (0.30–0.39). Among candidates
that stall, progress, reach of the foremost point and foot lift do not
predict crossing on other courses (correlations −0.26 to +0.24, signs not
consistent), so a fitness term for them would rank on noise. Widening σ at
the plateau hurts exploration: the same candidates at σ 0.16 complete 17 %
of courses instead of 65 % and fewer get past (21 → 3 at a 0.09 step, 174 →
66 at a gap). Averaging the means of generations 90–120 scores like the
average of those generations (13, 13, 16). Learning rate 0.01: 13.0, 11.0,
15.3. Population 512 (seed 1): 11/32 at generation 70. A stall schedule (σ
grows ×1.02 per generation up to 0.16 once the highest level has not risen
for 20 generations, shrinks ÷1.05 per generation after a new high; a
trigger on "level unchanged" barely fires because the level keeps stepping
between 0.35 and 0.45): 13.3, 12.3, 14.7, because σ only starts rising after
generation 60–100; continued to 300 generations (seed 1) it read 14.7
against 12.7 for the unchanged learner, with the level still 0.40–0.45 and
the walk kept (tilt 8.0°, hips 0.98) but 64 % of actions saturated against
26 %. None of these was kept.

**Other update rules, offline (measured at generation 120 of seeds 1–3, same
probes: the whole population on 120 fresh courses).** (a) Moving the mean to
a CMA-ES-style weighted recombination of the best μ candidates (log weights)
points less toward crossing than the current rule, for every μ and seed:
cosine with the crossing direction 0.11–0.31 for μ = 128 and −0.00–0.20 for
μ = 16, against 0.33–0.34; within one generation's 6 courses 0.03–0.18
against 0.20–0.27, falling as μ shrinks. Against a crossing direction
estimated the same top-weighted way it is no better (−0.06 to 0.28). Applied
once to the mean, neither rule's single step changed completion on 120 more
fresh courses beyond noise (88–96 against 91–95 of 120). Selecting the best
few amplifies whatever separates the top of the ranking, which is mostly the
courses the champion already finishes, not the rare crossers. (b) For
step sizes per parameter, the rank-μ variance estimate from the best 64
(what separable CMA-ES accumulates) barely repeats between two halves of
the selected set (correlation over parameters 0.04–0.09) and is no more
related to the parameters the crossing direction uses (0.03–0.07) than to
those the finished courses use (0.05–0.09), so there is no sign that it
would widen the search where crossing needs it while keeping it narrow for
the gait. This is a one-generation proxy; separable CMA-ES averages it over
many generations, which was not run. Neither rule was built.

**Following the best single candidate, offline (measured at generation 120
of seeds 1–3; 256 candidates and the champion on 120 fresh courses, 300
random splits per size).** The candidate (or champion) that completes most
of a selection set of 12, 24 or 48 courses, ties broken by fitness, does
not complete clearly more of the remaining courses than the champion: −2.5
to +0.2 percentage points with 12 or 24 selection courses and +1.3, +1.6 and
+1.8 with 48 (champion 72–82 %), beating it in 56–69 % of splits at best.
Picking only among the 16 best of one generation's 6 courses does worse:
−3.3 to +1.0 points. A pick still walks (tilt 7–10° against 6.5–8.6°,
height 0.97–0.99), but it is brittle: 64 candidates around it at σ 0.08
complete 48–61 % of the held-back courses, against 64–78 % around the
champion, so training continued from it would start from a worse
neighbourhood. Not built.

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

One screen over one shared canvas viewport (pan, zoom, y-up, grid), and two
editors that open from the pickers. A Play / Lab switch in the top bar
chooses between a view for watching and a view with every number. "Two tabs:
Train and Race" and "One screen" below record how the design got here.

- **The pick bar** — what is on screen: a robot, one of its brains, and a
  course. The robot picker and the brain picker are followed by the course
  picker: saved courses as tiles with a thumbnail and the shown brain's
  result, a "Random terrain" tile, "New course", and "Try them all", which
  runs the brain shown on every saved course and writes each result onto
  its tile. A pencil beside the robot and beside the course opens its
  editor. "New brain" opens a dialog that chooses what the brain practises
  on (generated terrain on or off, and which saved courses, as tiles) and
  whether to keep the body or search for a better one, with advanced
  settings collapsed. A new brain always learns step by step.
- **The arena** always shows the chosen brain, at the chosen generation, on
  the chosen course, and plays as soon as one of them changes. While the
  brain trains it follows the newest generation; picking a saved generation
  holds that one while training carries on behind it, and "Newest" goes
  back to following.
- **Play** shows the arena, the generation as a chip that opens the timeline
  of saved generations, one result (new courses: every time, sometimes,
  never) and Train more, Pause and Stop.
- **Lab** shows the rest in collapsible panels: the full arena (variations
  overlay, generation timeline), the run's figures, the latest evaluation as
  a table, new courses over training, results by difficulty, the training
  charts, brain activity, the body, and the saved courses with their
  results. Body searches open from the brain picker and are always shown in
  Lab.
- **Robot editor** (the pencil beside a robot, or "New robot") — tools for
  bone, wheel, joint, sensor, select/move; inspector for motor type, torque,
  limits, fragile, core; undo/redo; snapping; live validation; "Test drive"
  runs the robot in the playground under keyboard control.
- **Course editor** (the pencil, "Edit course" or "New course") — freehand
  ground drawing with simplification, point editing, stamps (stairs, gap,
  ramp, bumps), start and goal flags, a "practise on it by default" switch,
  "Generate" to pull a procedural course at a chosen difficulty, robot
  silhouette for scale.

Rules the interface keeps:

- **One set of choices.** The screen remembers its robot, brain and course;
  the course stays when the robot or the brain changes. Saved robots and
  courses are used as they are; an editor works on a copy and asks before
  unsaved changes are dropped.
- **Training and watching are separate things.** Training runs in the
  background on the server; a top-bar indicator shows it whatever is on
  screen. The arena only ever shows one recorded attempt by a saved brain,
  plays it once and rests on its outcome. Watching never changes training.
- **Brains are saved automatically** and a new one never replaces another.
  Only one trains at a time; starting another offers to stop the first.
- **Explanations live in tooltips.** Panels show titles, values, results and
  messages that need action; a small info marker shows where an explanation
  is available.
- Both editors have Save, an undoable Revert to the saved version, Duplicate
  and Delete.
- **Two looks for the canvas.** The arenas, pickers and thumbnails draw
  robots as filled, outlined shapes (core yellow, limbs blue, feet orange)
  on green-topped ground; the editors keep the precise drawing.
- **It fits windows from 800 × 600 up** without sideways scrolling. Lab's two
  columns become one below 1000 px.

The robot picker shows each robot's training status: the standard-test score
of the brain the screen would show for it, that brain's generation count
where it has not been measured, or a dashed bar for a robot with no brain. A brain trained on
an earlier version of its body is marked (`RunSummary::robot_current`).

The interface uses plain words for the trainer's terms: brain (a run and its
champion), best brain (champion), variations (population), score (fitness),
new terrain (validation set), saved courses it has not practised on
(held-out library courses), not training (stopped), attempt (a replay: the
code says replay, the interface does not).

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

- Moving course parts — the phase after body tuning, described at the end.
- Shortest-path progress field for winding or vertical courses.
- Failure heatmap on the terrain; milestone highlight reel.
- Self-collision option; pistons and springs; welded compound parts.
- Recurrent brains; a gradient-based optimiser (PPO) as an alternative if
  evolution plateaus on hard legged gaits.
- Export/import of robot + brain + course bundles.
- Evolving bodies — its own phase, described below.

## Evolving bodies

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

### Stage 1: body tuning

The contract is `BodyTuning` in `crates/model/src/train.rs`
(`TrainConfig::body`; `None` = today's fixed body, bit for bit). Its doc
comment is authoritative for what may change, the budgets and their order.

- `crates/morph` (new) turns a design, a `BodyTuning` and a vector of body
  values into a `RobotSpec`: which values exist (after locks, mirror pairs and
  closed loops), the bone-length transform, the budgets, `BodyStats` and the
  `BodyPlan` the interface shows. All-zero values give back the design exactly.
  Every body it produces passes `validate_robot`.
- `crates/train` appends the body values to the vector the evolution strategy
  optimises, so each individual has its own robot blueprint. Terrain, time
  limits and observation scales use the design's scale, never the tuned
  body's. A checkpoint holds the design, the tuning and the vector, so the
  champion's body at any checkpointed generation can be rebuilt.
- Replays carry each robot's body (`ReplayHeader::bodies`); run detail carries
  the newest champion body (`RunDetail::body`); evaluations carry its size
  (`EvalStats::body`).
- Interface: a "Tune the body" part of the new-brain dialog (what may change,
  how far, locked parts, mirror pairs, budgets); replays draw each robot with
  its own body, so stepping through generations shows the body morphing and
  "Variations" races body variants; a summary of what changed against the
  design; "Save this body as a new robot".

Exit check: on at least two starter robots and two seeds, tuned against fixed
body at the same generations and budgets, reported as all-difficulty
validation completion with the body's change. Whatever the result, a fixed-body
run must be unchanged (same log, line for line, as before this stage).

**Measured (120 generations, default settings and `BodyTuning::default()`,
seeds 1 and 2, all-difficulty validation; "mean" is the mean of the last
three evaluations).** Walker: fixed 15 and 16/32 (mean 13.3, 12.3), tuned
15 and 15 (mean 15.0, 15.7). Dog: fixed 22 and 24 (mean 21.7, 23.0), tuned
24 and 25 (mean 21.7, 24.3). Rover: fixed 29 and 30 (mean 29.7, 30.0), tuned
31 and 30 (seed 2 mean 29.3; seed 1 read 31, 0, 31 at generations 100–120:
at generation 100 that champion stood still on every course without
randomisation: it starts with one wheel driven forward and the other
backward, and on its tuned body, whose wheels push 154 N against about
178 N of weight each and so grip instead of slipping, the two equal torques
cancel exactly; motor-strength randomisation, always on in training, breaks
the tie, and 2 % more torque on either wheel is enough. A property of that
brain, exposed by evaluating without randomisation, not a body-tuning
defect). None of these differences is larger than seed
noise. The bodies did move: `change` 0.57–0.61 (Walker), 0.53–0.54 (dog),
0.57–0.59 (rover). Both Walkers got lighter, to or near the mass budget's floor
(×0.83–0.84) with a longer torso (×1.28) and longer feet (×1.27–1.29), and
walked faster (1.34 against 0.75–0.96 m/s on validation); both dogs got
lighter (×0.86) and longer (width ×1.15–1.19) with longer thighs (×1.26–1.28);
one rover grew to the size budget (×1.2) on a thinner chassis. Body values
are optimised in steps of 3 × σ (`BODY_STEP`): with 1 the Walker's body
barely moved (`change` 0.19–0.24) and validation was again level (13 and
14/32). Cost, 30 generations alone on 16 threads: Walker 14.5 against 14.8
generations per minute, dog 17.7 against 19.0 (physics steps per second
−26 % for the dog, offset by shorter episodes). A fixed-body run gives the
same log, line for line (timing fields aside), as before this stage
(rover 20 and Walker 15 generations, seed 3).

### Stage 2: changing structure

The contract is `crates/model/src/search.rs`; its module documentation is
authoritative for a round (train, compare, retire, breed) and for the rules
that keep the comparison honest.

A body search keeps a few bodies alive (6 by default), each with its own
brain. Every round each living body trains a fixed number of generations as
an ordinary run would, all are compared on the same validation set with
several tries per course (the sturdier score), the worst are retired, and
changed copies of the better ones take their places. A new body inherits its
parent's brain matched by joint and sensor id, with zero weights for
anything new, so it starts by moving as its parent did; it also inherits the
parent's training age and difficulty level, and it cannot be retired during
its first comparisons.

Decisions:

- **One brain per body, trained by either learner.** Stage 1 needs evolution
  because the body values ride in the evolution vector. A search only needs
  "train this body some more", so it works with both learners. It is not
  combined with body tuning; proportions change through the search's own
  "resize" change.
- **The design is the control.** Body 0 is the design, trained like the rest
  and never retired, so every round shows the best body against the design
  at the same training.
- **Terrain is pinned to the design**, as in stage 1: one scale for obstacle
  sizes, time limits and observations, and the same courses for every body.
- **Changes** (`BodyChange`): grow a bone on a new servo, remove a part that
  hangs by one hinge, split a bone with a new servo, copy a limb, add a
  wheel (off by default), add or remove a sensor, resize a part. With
  mirroring on, a change to one half of a pair is made to both. Budgets on
  size, mass and motor power are multiples of the design's, and a change
  that would break one is not made.
- **A body is an ordinary run.** Each body lives in its own run folder with
  its own robot, checkpoints and history, so the existing tools (`gait`,
  `score`, replays) work on it unchanged; the search adds a record of the
  family tree and the comparisons (`BodySearchSummary`).

Build order:

1. `crates/morph::structure::mutate`: the changes, with mirror pairs,
   locks, budgets and limits; every result passes `validate_robot`.
2. `crates/train`: brain inheritance by id (both learners' state), runs
   pinned to a reference scale, the search loop with its record, resumable
   and deterministic, and `tobor-train search` with a page that draws the
   family tree.
3. Measure before building any screens (exit check below).
4. Server and interface: a search as a kind of session, the family tree,
   racing bodies, adopting a body into the library as a normal robot with
   its brain.

Exit check for steps 1 to 3: on the Walker and one other starter robot, two
seeds each, report at every round the best body's score against the
design's at the same training age, the family tree, and what the leading
bodies look like. A search with a single body must equal an ordinary run of
the design, and ordinary runs must be unchanged.
**First measurement (default search settings: 6 bodies, 50 generations per
round, grace 2, 9 tries; reinforcement learner; seed 1; the Walker and the
dog side by side on 8 threads each, the machine otherwise shared).** Scores
are the share of tries finished times 32 (courses finished every time / at
least once in brackets).

- *Dog, 6 rounds (300 generations).* A changed body led from round 2 on:
  best against the design 21.1 (18/27) vs 20.1 (14/26) at 100
  generations, 22.8 vs 20.0, 24.4 (21/28) vs 19.6 (14/25), 24.4 vs 22.3,
  25.1 (22/27) vs 22.3 (15/27) at 300. The lead, 2.1–4.9 courses from
  round 3, is several times the design's own swing between rounds (mean
  0.71, range 19.6–22.3). The leading line is body 5, made before the
  first round: a short toe (0.10 m, about 40 % of the shin) on a weak new
  servo at the tip of one front and one hind shin, the mirror pair, which
  makes the dog 15 % taller; then body 9, the same with toes 10 % thinner.
  Mass 19.1 kg against 18.2 (budget 21.8), height 0.71 m against 0.62
  (budget 0.74), motor power 4400 (at its budget of 1.0: the other motors
  gave up 2.4 % of their torque).
- *Walker, 10 rounds (500 generations).* The design led in 9 rounds of 10
  (12.9 at 50 generations rising to 15.6–16.2 from 350); the one exception
  was a body with a copied foot at round 4, 14.4 against 14.0, within the
  design's own swing (mean 0.58). At round 10 the best changed bodies
  were 15.7 (toes grown on both shins, 9 % taller) and 15.3 (a copied
  limb), against the design's 15.9.
- *Family.* Every place was filled (17 Walker children, 11 dog
  children). Most children were retired at their first unprotected
  comparison: 9 of the Walker's 16 compared children and 4 of the dog's 9.
  Removing parts did worst in both (a foot on the Walker: 10.1 against
  12.9 after 50 generations; two lower legs on the dog: 15.6 against 19.9
  and, made later, 18.3 against 22.3). On the dog, grown toes survived;
  copied limbs did not.
- *A child's start.* At its first comparison (50 generations after it
  was made) a child bred later in the run scored close to its parent at
  the same round: Walker −1.5 to +0.8 courses, dog −0.9 to +0.3, except
  removals; children bred before the first round, from the untrained
  design, trailed it by 0.8–2.8 (Walker) and 2.7–4.3 (dog) after the same 50 generations. Inheritance
  gives a working start; it does not collapse and relearn.
- *Cost.* 4–14 minutes per round per search (6 × 50 generations of
  training; the comparisons, 6 × 32 courses × 9 tries, take seconds), the
  longer rounds while both ran together; 40 minutes for the dog, 64 for
  the Walker.

**Second seeds (same settings, seed 2; checked from the searches' own
records).**

- *Dog, 6 rounds.* A changed body led in every round, by less: best against
  the design 18.3 vs 17.2, 19.6 vs 18.3, 20.9 vs 19.1, 20.8 vs 19.1, 21.4 vs
  20.8, 21.8 (14/25) vs 19.9 (13/28). The leader changed from round to round
  (added sensors, a thinner body, then bones grown on it); at round 6 it was
  again a body with toes that make it taller (0.71 m against 0.61).
- *Walker, 10 rounds.* A changed body led from round 2 on, by 1.9–4.3
  courses: 15.6 vs 13.7 at 100 generations, 17.3 vs 14.2 at 200, 17.8 vs
  14.6 at 300, 18.8 vs 14.4 at 400, 19.1 (11/22) vs 15.1 (10/19) at 500. The
  leading line is the Walker without its rear foot (part 6), made before the
  first round, and its descendants (a sensor removed, a resize, a bone grown
  and removed again): four or five related bodies at 17.7–19.1 while the
  design stayed at 14.2–15.3. It is lighter (24.7 kg against 27.3) and no
  taller. Removing the front foot instead did worst in both seeds (about 10).
  On seed 1 the rear foot was only removed late and on other lines.

Reading the four searches together: the best of five changed bodies is
flattered by the choice itself, by roughly one course at this noise (the
design's own score moves by 0.6–0.7 between rounds). Beyond that, the dog on
seed 1 (2–5 courses) and the Walker on seed 2 (2–4 courses) are real leads,
the dog on seed 2 (1–2) is small, and the Walker on seed 1 is none. So the
search finds better bodies some of the time at this budget, where tuning
proportions (stage 1) found none. Part of the dog's gain is height inside
the size budget: terrain stays sized to the design. Which change helps is
not found reliably in 10 rounds: the Walker's rear foot was tried early on
one seed and late on the other.

**Server and interface (step 4).** The contract is the second half of
`crates/model/src/search.rs` and the search messages in `protocol.rs`.

- On the server every body is an ordinary run with `RunSummary::search`
  set, so run detail, charts, replays and the Run tab work on any body
  unchanged. While a search trains a body, that body's run is the active
  run. A search and an ordinary run exclude each other: one thing trains at
  a time.
- A search can be paused, stopped and resumed exactly, mid-round included.
  A body's run is never trained, stopped or deleted on its own.
- Adopting a body makes a library robot with that body and an independent
  copy of its run, so the robot arrives trained. The copy stays pinned to
  the design's scale; a new brain for the adopted robot trains at the
  robot's own scale.
- Interface: the new-session dialog offers "search for a better body" beside
  "tune its proportions"; a search view shows the best body against the
  design round by round, the family tree with every body drawn, and for a
  chosen body its change, size, scores, its replays, and "adopt". Runs that
  belong to a search stay out of the ordinary brain lists.
- The search view is live while the search runs: it shows the body that is
  training now with its newest brain, and moves on to the next body when the
  attempt on screen has played to its end. Choosing another body in the
  family tree holds on it; the arena's Live switch goes back to the
  training. Opening a running search shows the body in training; a stopped
  one, its best body.
- The search view, reworked after use (built). What was wrong: the same
  status in five places (top bar, pick bar, panel title, header chips and
  stats, a sentence above the arena), a family tree that needed vertical
  scrolling, a highlighted body that was not the one named as training,
  "No brains yet" over a robot whose searches hold brains, and "your
  design" for what is only where the search started. Now:
  - One "Body search" panel: one status chip with the round, Pause / Stop /
    Resume, and the bodies being tested now as cards in a single row: the
    starting design first, then the other living bodies. A card shows the
    body, its change, its latest score and how far it is through the round.
    The body in training carries a green mark and its generation; the body
    on screen is outlined. Clicking a card watches it.
  - The arena sits below in its own panel and names the body on screen. The
    round-by-round chart is a side panel.
  - The family tree is the search's history, in its own panel under the
    arena: every body is a line along the rounds, from the round it was made
    to the round it was retired, with a mark from its parent. A new body
    takes the row of the one it replaced, so the tree is as tall as the
    number of bodies alive at once and scrolls only sideways. It opens on
    the newest rounds. The body on screen is outlined, with the marks of
    its line of parents; clicking a line watches that body, retired ones
    included. The arena's height leaves room for it. (Redrawn since: see
    "The family tree and the newest brain" under "One training".)
  - Words: "starting design" for body 0; "Save as" for adopting a body
    ("Save this brain" for the starting design); the brain picker lists a
    robot's searches without "No brains yet" above them and says each body
    has its own brain; the top-bar status hides while what it names is on
    screen.
- Not built: racing bodies of different structure in one replay (a
  trajectory has one part count), and combining a search with body tuning.

**Checked in the browser against the real server.** A Dog search with the
step-by-step learner (4 bodies, 20 generations per round, 3 rounds) was
started from the new-session dialog, paused, stopped in the middle of round 1
and resumed: the design carried on from the generation it had stopped at,
and the search stopped by itself after round 3 with 7 bodies made, 4 living.
The search view matched `GET /api/searches/{id}` (design 18.6 of 32, the
retired body with grown bones 14.2, 16.1 and 17.8 over its three rounds),
a body's replay showed its own parts, and adopting it put "Dog body 1" in
the library with its 60-generation brain as an ordinary session. Not tried:
a real crash in the middle of a generation, long searches on the server,
and narrow window widths.

## Moving course parts

A course may hold moving parts besides its static terrain: things a robot
has to ride, balance on, push or get past. The contract is `MovingPart` in
`crates/model/src/course.rs` (`CourseSpec::movers`; empty = today's course,
bit for bit).

**What a moving part is.** A bar (capsule) or a ball (circle), the same two
shapes robots are made of, drawn where it is at the start of an attempt, with
one of four motions:

- *slide*: a platform that travels in a straight line to a second position and
  back, smoothly, in a set time. Nothing can push it.
- *turn*: a bar that turns steadily about a pivot. Nothing can push it.
- *hinge*: a bar that swings about a pivot under gravity and whatever is on it
  (a seesaw, a trapdoor), with optional limits and damping.
- *loose*: it lies where it was put and can be pushed, rolled and stood on.

**Rules.**

- Robot parts collide with moving parts exactly as with terrain: contact
  sensors read them, rangefinders see them, and a fragile part touching one is
  a fall. Hinged and loose parts collide with terrain and with other moving
  parts.
- Every attempt starts with every moving part as drawn, at time 0. Motion is a
  pure function of the course and the time (slide, turn) or simulated (hinge,
  loose), so a replay still shows exactly what training scored.
- Leftward courses are mirrored as before, moving parts included.
- A course without moving parts behaves bit for bit as before, at the same
  speed.
- Generated terrain gains three kinds, off by default: *platform* (a gap
  crossed by riding a sliding platform), *seesaw* and *loose* (bars and balls
  lying in the way). Like every kind they scale with difficulty and with the
  robot's size.
- Replays and the test drive carry each moving part's position every frame
  (trajectory format 2: `n_movers` in the header, mover transforms after the
  part transforms). In a replay of variations every robot has its own copy of
  the moving parts; the arena draws the best brain's, and once that robot's
  attempt is over it keeps sliding and turning parts on the clock.
- A validation problem with one moving part points at it
  (`IssueTarget::Mover`), so the editor can select it.

**Build.** `crates/physics` gains contacts between bodies (robot against
moving parts, moving parts against each other) and bodies with prescribed
motion; `crates/sim` puts a course's moving parts into every world;
`crates/train` and `crates/server` carry them in replays and the test drive;
`crates/terrain` generates the three new kinds; the web gets tools to place
and set up moving parts in the course editor and draws them everywhere a
course is drawn. The Rapier cross-check backend rejects courses with moving
parts.

Exit check: a starter course with one of each motion, crossed by a trained
rover in the browser; fixed-terrain runs unchanged line for line; training
speed on courses without moving parts within 3 % of before.

**Measured (engine, simulator, replays; the browser part is the web
agent's).** The starter course `moving-parts` (rover-sized: a seesaw ramp,
a turning drum in a slot, a 3 s shuttle platform over a pit, a loose ball
before the goal) was crossed by a rover practising on it alone
(`--practice moving-parts --set courses_per_gen=0`, seed 1) from generation
20 on, in 10.1 s, at every later evaluation; it reaches the pit just as the
platform is at the near rim and drives along it as it travels. Practising
on it alongside generated terrain (same seed), the champion crossed at 9 of
the 16 evaluations from generation 70 on; every failure stops at the pit
(progress 0.66): the platform's timing is the hard part. Both runs also
completed all four other starters held out and 29–30 of the 32 validation
courses. A Walker run on the static starters (20 generations, seed 2) gives
the same log, line for line apart from timing, as before this phase, and the
same `history.jsonl`. Speed without moving parts, against the binaries from
before this phase, alternating runs on a shared machine: rover median of six
`sim_bench` rounds +1.0 % single-threaded and −1.2 % on 16 threads; biped,
hopper and dog within ±5 % in both directions across rounds (noise of the
same size both ways). With moving parts a rover on the starter course runs
at about 64 % of the physics steps per second of the mixed run. Robot bodies
touching movers use contacts with two bodies; scheduled movers carry what
rests on them through their velocity; loose balls have a rolling resistance
of 0.02 × radius, without which a nudged ball rolls for ever.

**Generated moving kinds, measured (all ten kinds on, default settings
otherwise, 120 generations, seed 1; the validation set then holds 3
platforms, 3 seesaws and 4 loose clusters among 32 courses).** Rover: 31/32,
curriculum level 1.00, no failure at a platform, seesaw or loose cluster (its
one failure is a 1.56-scale gap); 120 generations took 40 s. Walker: 11/32,
level 0.35, and it failed at all three platforms (a fall at the pit even at
difficulty 0.19), all three seesaws (stalled in front of one 0.07 scales
high) and two of four loose clusters. The Walker also stalls at static
obstacles of that size (a 0.08-scale hurdle in the same set), so this is its
known weakness rather than something the moving kinds add; but a platform
pit is never gentle (always at least 4.1 scales wide and 2 deep), so for
legged robots this kind has no easy end. In the browser, against the real
server, a rover that practised on the starter course alone reached its goal
in 10.0 s by generation 260, riding the platform across the pit. A static
Walker run (20 generations, seed 2, the four static starters) matches the
binary from before this phase line for line; three alternating runs of each
took 60.1 s and 60.2 s (medians).

**Boxes and the engine's weak spots, measured.** A box is a core rectangle
(its size less the corner rounding) thickened by the rounding radius and
collided through that core: separating-axis test and edge clipping against
bars and boxes (Box2D v3's polygon manifold), point against rectangle for
balls, corner by corner and cap by cap against terrain; its mass and
inertia are those of the exact rounded outline, and a box rounded to its
half height is simulated as a bar (to both, as a ball). A loose box rests
flat without creeping (under 1 mm in 10 s), boxes of every angle land on a
side, the contract's smallest and largest boxes rest, towers of 8 boxes, a
4-3-2-1 pyramid and pits of 16 balls, bars, boxes or a mix come to rest and
stay there. Soft contacts overlap about 0.6 mm per box of load above, so the
8-box tower stands about 3 cm lower than drawn. Bars whose cores cross now
go through the same polygon test (before, a deep crossing had no contact
and a bar fell through). Wedging rule: a contact through which a slide or
turn part pushes a body held on the opposite side, by terrain directly or
through other bodies, or a hinged part pushed along its arm or into a limit
it is at, pushes with at most 2 × the weight of the lightest body in the
chain (the robot counts whole); beyond that the part passes through the
body, which is pushed out at the 3 m/s push-out speed. Without it, test
bodies were pushed up to 475 m through the ground; with it nothing ends
more than a few millimetres inside terrain and speeds stay within the
part's speed plus the push-out speed. A rover practising on the starter
course alone (seed 1) reached the goal at every evaluation from generation
10 to 60, and as well with a loose box added at x = 20.5 (10.4 s against
10.1 s); the box is not in the preset because `crates/train`'s replay test
expects exactly four moving parts. A static Walker run (20 generations,
seed 2) matches the binary from before boxes line for line, timing aside.
Speed without moving parts, alternating runs on a heavily shared machine
(single runs varied by up to ±80 %): over 20 rounds the median per-round
ratio was +2.7 % (hopper) and +2.8 % (rover) on 16 threads, +4.6 % and
+2.5 % single-threaded; the robot-only code path is unchanged.

**Moving kinds' easy ends, measured (120 generations, default settings,
`terrain.features` = flat plus one moving kind unless stated; "easy half" =
validation courses of difficulty below 0.5).** A platform now has a late
curve of its own: its ride (deck travel, deck length, acceleration,
boarding window, rim rise) follows `m · M(d)` instead of `m`, equal at
difficulty 1 and at most `d⁴` below it, so up to difficulty ~0.45 it is a
bridge whose deck moves 0.02–0.2 robot heights; the pit is only as deep as
the open stretch needs (0.4 at the least travel, the full 2 from half a
height of travel), and at the easy end the deck is thinner (radius 0.03,
not 0.08) and fits closer to the walls (0.02, not 0.06), both following
`M(d)²` back to the old values at difficulty 1. A first version without the
thinner deck still left a 0.25-height dip at each rim, and the Walker
stalled at the far end of three nearly motionless decks. Walker on flat and
platforms: 11/32 and 7/32 at curriculum level 0.25 and 0.20 before (seeds 1
and 2), 18/32 and 20/32 at 0.60 and 0.65 after; in the easy half it
finished 4 of 19 platform courses before and 18 of 19 after, against 13 of
13 plain flat courses both times. It still falls at nearly every platform
whose deck must really be ridden (difficulty 0.6 and up). A seesaw's bar
was 0.12 thick at every difficulty, so its near end was a 0.12 step: the
Walker (seed 1) stalled in front of all 26 seesaws in its validation set,
even one tilted 0.04, at 6/32 and level 0.20. The bar is now 0.03 thick at
the easy end, thickening along `M(d)²` to 0.12 at difficulty 1, with its
density raised so its mass is unchanged: 30/32 at level 0.95, failing only
the seesaws at difficulty 0.94 and 1. Loose clusters were already gentle and
are unchanged: the Walker (seed 1) finished all 16 easy-half courses, 17/32
at level 0.65, stalling at objects 0.12 high and taller. Rover with all ten
kinds (seed 1): 31/32 at level 1.00 before and after, its one failure the
same 1.56-height gap. At difficulty 1 seesaws and loose clusters are as
before; platform decks are the same except that the least travel of the
range fell from 0.5 to 0.02, so a difficulty-1 deck travels 1.2–4 heights
instead of 1.5–4. Moving kinds still first appear at difficulty about 0.14
(`moving_min_intensity`); generation without moving kinds is unchanged
(`tests/static_golden.rs`).

**After merging the polish work (boxes, the squeeze rule, crossed bars, the
gentler easy ends), measured on the merged tree.** The starter course has a
fifth moving part, a loose box; a rover practising on it alone reaches the
goal from generation 10, and the brain trained before the box existed still
crosses it (10.4 s, in the browser against the real server). The Walker on
flat ground plus platforms (seed 1, 120 generations) finishes 18/32 at level
0.65. A static Walker run (20 generations, seed 2, the four static starters)
matches the binary from before the polish line for line; four alternating
runs of each on an idle machine took 77.7 s and 79.9 s (medians; means 78.6 s
and 79.6 s), so static terrain is 1–3 % slower by this measurement, at the
edge of what it can resolve.

## A second learner: reinforcement

Five attempts to move the Walker's plateau inside evolution failed (see
"Walker plateau" under "Learning design"): evolution scores a whole attempt
with one number, and near the frontier that number is decided by what the
brain can already do. The second learner learns from feedback at every tick
instead. The contract is `Learner` in `crates/model/src/train.rs`
(`TrainConfig::learner`; the default, evolution, is today's behaviour bit for
bit); its doc comment is authoritative.

**What it is.** One brain, the same network and the same `BrainSnapshot` as
before. A round counts as a generation everywhere. In a round the brain makes
a set number of complete attempts on the round's courses, chosen as evolution
chooses a generation's, with small random nudges added to its motor commands;
then it is updated once so that commands which led to better feedback than
expected become more likely (proximal policy optimisation with generalised
advantage estimates). The champion is the brain without nudges, and it is
evaluated exactly as an evolved champion is.

**Rules.**

- A round is made of whole attempts, so no simulator state crosses a round:
  a checkpoint is the networks, the optimiser and the curriculum, and a
  resumed run continues exactly as an uninterrupted one would.
- A run is a pure function of its seed, whatever the thread count.
- The feedback uses the ingredients of the attempt score (`FitnessWeights`),
  so the two learners are steered by the same intentions; the headline
  measure is the same evaluation on unseen courses.
- Replays, the Run tab and the test drive need nothing new: the result is an
  ordinary brain. "Variations" of a reinforcement brain are its attempts with
  nudges.
- Body tuning needs evolution.

**Words in the interface.** The choice is "How it learns": *by evolution*
(many variations of the brain try the course; the brain moves toward the
ones that did better) or *step by step* (one brain tries with small random
nudges and learns from what happened at every moment). A round is still
shown as a generation. Nudges are "random nudges"; `attempts` is "attempts
per generation".

Exit check: the Walker, trained step by step with default settings, ends
clearly above evolution's plateau of 13–15 of 32 new courses within an hour,
still walking; the rover and the dog are not worse than with evolution in the
same wall time; every evolution run is unchanged line for line.

**Measured (Walker, default settings, all-difficulty validation, mean of the
last three evaluations).** Built as specified (feedback formula in
`crates/train/src/reinforce.rs`). The reinforcement learner reaches
evolution's plateau far sooner (15 of 32 after 1–3 minutes against about 9)
but plateaus itself only a little higher: 16.3, 16.3 and 16.0 of 32 after
3022 rounds, about an hour (seeds 1–3; final 17, 17, 16; best single
evaluation 21, 19, 18; level 0.50–0.65), against evolution's 13.7. The bar
of 20 was not reached. Gait: tilt 12–14°, hips at 1.04–1.07, but flight
42–46 % and slip 28–40 %: a bounding run rather than evolution's walk.
Three findings. (1) Measuring the smoothness term on the nudged commands
made it penalise the nudges themselves (spread 0.5 alone adds ≈ 0.28) and
drove the spread to its floor; it is measured on the brain's own commands.
(2) The champion's single deterministic attempt on a course is close to a
coin toss: copies of it with nudges a twentieth of its learned spread
finish 57 of 64 times on a course it fails, so one evaluation moves by
±1–2 courses. (3) The plateau is exploration again, as for evolution: on
the courses it fails at difficulty ≥ 0.48 (hurdles above ~0.15 robot
heights, steps above ~0.22, gaps near one robot height) 0–1 of 64 nudged
copies finish, at 1×, 2× or 4× the learned spread, so per-tick feedback
has nothing to reinforce there. Not the cause (15-minute runs, all within
14–16): a nudge floor of 0.2, a 64×64 brain, 64 or 256 attempts, horizon
3 or 10 s, training on hurdles alone (level stuck at 0.45 as with
evolution). What did matter: the step size adapting to a KL divergence of
0.01 (15 of 32 in 2–3 minutes instead of 4–7). Rover: 28.0 of 32 in 3
minutes (evolution 28.3 in the same 3 minutes). Dog: 24.3 of 32 in 6
minutes, 20 within the first minute (evolution 22.7, 20 after 3 minutes).

**Nudges that last, probed (measured; not built).** White nudges reach the
joints weakly: through the 50 ms command lag only 0.41 of their spread
reaches the motor target, against 0.76–0.97 for a nudge held 0.1–1 s and
0.82–0.98 for first-order autoregressive nudges with time constants
0.1–1 s. On the 45 validation courses of difficulty ≥ 0.48 that the three
hour-long champions fail, 64 copies each (`crates/train/examples/
rl_lasting.rs`, learned spread × 1, 2, 4): white nudges finish 173, 170 and
139 times in all, on 8–10 courses with at least 3 of 64; held nudges
165–175 at × 1 and 65–91 at × 4; autoregressive 162–185 at × 1 and 61–84
at × 4; courses with at least 3 of 64: 4–10 for every form. The best
copy's extra progress over the champion is 0.18 for white and 0.15–0.22
for the others. The courses white nudges never finish (about 35 of 45:
gaps near one robot height, steps above ~0.3, hurdles above ~0.25) no
lasting form finishes either, and at larger sizes lasting nudges only
make the robot fall more. So exploration that lasts in time does not
reach what the champion cannot do; it was not built into training. The
courses some copies do finish are near misses of the champion's own gait
(up to 52 of 64 under any noise), the coin-toss effect described above.

**The ceiling, measured: what one course practised alone allows.** The
seed-1 hour-long champion finishes 17 of its 32 validation courses. Each of
the 15 it fails was trained alone (saved as a course, practised with no
generated terrain, reinforcement defaults, up to 1000 rounds or until
finished at three evaluations in a row). From an untrained brain nothing
was learned: 190–530 rounds on the first four courses reached progress
0.26–0.61, because an early obstacle stops progress before any walking
is learned; that test was abandoned. Started from the generalist
(`tobor-train --warm-start`), 6 of the 15 were finished at three
evaluations in a row and a seventh at one evaluation only (a specialist's
finish flips from one evaluation to the next: v15 was finished at 9 of 17
evaluations). Finished three times in a row: hurdles 0.18–0.28 robot
heights (v15, first finished in round 20; v16, 90), a 0.22 step and a 0.15
hurdle (v18, 30), a 0.99 gap with a 0.83 drop (v20, 140), a 0.67 drop then
a 0.24 step (v24, 20), a 0.38 hurdle then 0.23 stairs down (v26, 20);
finished once: a 0.23 hurdle then a 0.32 step (v22, round 730). The other 8
were not finished by a second reinforcement seed (1000 rounds) or by
evolution at σ 0.16 (300 generations); seven stop at a step up of
0.34–0.44 or a gap of 1.13–1.23 robot heights, and v31 at the 0.78 step
down that follows a 0.57 step up. So the measured ceiling is 23–24 of 32:
the bar of 20 is under it, and the generalist's 16–17 is 6–7 courses short
of what this body showed it can do one course at a time. Not finishing a
course alone does not prove it impossible, only that this budget found no
way.

**Practising failed courses again (measured; not kept).** Built for the
reinforcement learner behind an optional setting (off by default; with it
off, runs were identical to before): it keeps up to 16 fresh training
courses the champion failed and reruns the 3 oldest each round, beside the
6 fresh and 2 saved courses, until the champion finishes one or it has
been practised for 50 rounds; the curriculum judges fresh courses only, the
set is in the checkpoint, and runs stay deterministic. Three was chosen as
about a quarter of a round's courses, so fresh terrain still dominates.
Walker, seeds 1–3, three runs at once on 5 threads each while other
programs took about two thirds of the machine; stopped at round 1500 by
the agreed early-stop rule (no seed at 18 or more). Mean of the last three
evaluations at round 1500: 14.3, 16.0 and 15.3 of 32 (best single
evaluation 16, 19, 18), against 16.7, 16.0 and 13.7 (best 18, 19, 17)
without it at the same round: no gain. The set was full almost all the
time (15.6 of 16 on average), so most new failures could not join it. Up
to round 1500 the three runs put 1265 courses into it; 1075 left because
the champion finished them and 142 after 50 rounds unfinished. The 165
that timed out over the whole runs (to rounds 1560–1818) stopped mostly at
moderate obstacles inside the curriculum's range: stairs of 0.06–0.27
robot heights (70), hurdles of 0.10–0.32 (46), steps of 0.10–0.34 (35),
gaps of 0.23–0.67 (7), slopes (5) and open ground (2), at difficulties
0.30–0.60. Since a
single champion attempt is close to a coin toss on a near-miss course,
"finished once, so it leaves" mostly removes courses the champion could
already do sometimes, and repetition did not turn the rest into reliable
finishes. The code was taken out again.

**Checked independently after the learner landed.** A Walker evolution run
(seed 2, 20 generations) matches the binary from before this phase line for
line; a reinforcement run gives the same history on 16 and on 4 threads; a
12-minute reinforcement Walker run (seed 1, 1450 rounds) read 13/32 at round
60 and 15–17/32 from round 300 on, ending at curriculum level 0.55, which
agrees with the hour-long runs above. In the browser against the real server
a step-by-step Walker brain trained, stopped, replayed (best brain and
attempts) and ran a saved course.

## Sturdier scoring

**Why.** An evaluation ran each test course once, with no randomisation. On
a course the champion crosses only sometimes, that one attempt is close to a
coin toss (see "The ceiling, measured" above): a brain trained on a single
course flipped between finishing and failing it from one evaluation to the
next, and a run's headline moves by two or three courses of 32 between
evaluations with no change in ability. A score should say how reliably a
brain finishes, and should not drop after more training for no reason.

**What.** `TrainConfig::eval_tries` (5 for a new run; a run from before the
field keeps 1): every evaluation tries each course it scores that many
times.

- The first try is the plain one: no randomisation. It is what a replay
  shows, and with `eval_tries = 1` an evaluation is exactly what it was.
- Every further try runs under `EVAL_VARIATION` (motors +/-10 %, friction
  +/-20 %, sensor noise 0.02: the default training randomisation), the same
  for every run whatever its own randomisation, so scores from different
  runs mean the same thing.
- Each try has a seed fixed by the run's seed, the course and the try's
  number. Every evaluation of a run repeats the same conditions, so a change
  in the score comes from the brain and not from the draw.
- Evaluation never feeds back into training: a run's generations are the
  same whatever `eval_tries` is.

**Scores.** `SetScore::completion` becomes the share of tries finished (per
course, averaged over the courses): with 32 courses and 5 tries it moves in
steps of 1/160 instead of 1/32. `SetScore::always` and `ever` are the
fractions of courses finished at every try and at one try or more, so a set
splits into courses done reliably, sometimes and never. A `CourseScore`
keeps the plain try's result and adds how many of its tries finished.

**Interface.** The headline stays one number (the share of tries finished
on new terrain) with the split beside it; the chart draws a band from
"every time" to "at least once" around the line; a saved course reads
"3 of 5 tries"; the new-session form has the number of tries. Replays are
unchanged: they show the plain try.

**Not in this phase.** Training does not aim at reliability (the measurement
comes first); starts are not moved along the ground (a saved course may have
no room around its start); a varied try cannot be replayed.
**Measured (before building the rest; saved brains scored again with 1,
3, 5 and 9 tries; tries are nested, so 5 tries are the first five of 9).**
The further tries do differ from the plain one. Final champions, courses
of 32 finished every time / sometimes / never:

| Brain | 1 try | 3 tries | 5 tries | 9 tries |
|---|---|---|---|---|
| Walker, reinforcement, hour-long, seed 1 | 17 / 0 / 15 | 15 / 4 / 13 | 14 / 6 / 12 | 14 / 6 / 12 |
| same, seed 2 | 17 / 0 / 15 | 15 / 4 / 13 | 13 / 6 / 13 | 12 / 7 / 13 |
| same, seed 3 | 16 / 0 / 16 | 14 / 3 / 15 | 13 / 4 / 15 | 13 / 4 / 15 |
| Walker, evolution, 120 generations | 15 / 0 / 17 | 13 / 2 / 17 | 12 / 3 / 17 | 10 / 5 / 17 |
| Dog, reinforcement, 6 minutes | 26 / 0 / 6 | 20 / 7 / 5 | 20 / 8 / 4 | 17 / 11 / 4 |
| Dog, evolution, 6 minutes | 24 / 0 / 8 | 21 / 4 / 7 | 20 / 5 / 7 | 20 / 5 / 7 |
| Rover, reinforcement, 3 minutes | 28 / 0 / 4 | 28 / 0 / 4 | 28 / 0 / 4 | 28 / 0 / 4 |
| Rover, evolution, 3 minutes | 28 / 0 / 4 | 28 / 2 / 2 | 28 / 2 / 2 | 28 / 2 / 2 |

Steadiness, over the last 20 saved checkpoints of each hour-long Walker
run (all 32 courses, share of tries times 32; standard deviation / mean
absolute change between successive checkpoints): 1 try 1.35 / 1.42, 1.34 /
1.58, 1.03 / 1.00 (seeds 1–3); 3 tries 0.83 / 0.84, 0.66 / 0.84, 0.51 /
0.61; 5 tries 0.67 / 0.80, 0.52 / 0.65, 0.43 / 0.56; 9 tries 0.42 / 0.43,
0.44 / 0.56, 0.26 / 0.32. The headline (trained range, %) goes from a
standard deviation of 4.9–7.5 points with 1 try to 3.3–5.1 with 5. The dog
(reinforcement, last 20 checkpoints): 1.55 / 1.63 with 1 try, 0.69 / 0.77
with 5. So 5 tries halve the swing between evaluations, and 9 cut it to
about a third. Cost: an evaluation with 5 tries took about 1 % of the
training time of the 10 generations between two evaluations, for both
learners (evolution Walker 0.2 s against 33.6 s; reinforcement Walker
0.1 s against 5.4 s), and 9 tries 1–3 %, because the validation and saved
courses are a few dozen episodes against tens of thousands per
generation. The numbers would allow 9 tries at negligible cost; the default
stays 5.

## The standard test

**What.** One score that means the same for every brain of every robot
(`EvalStats::benchmark`, `RunSummary::benchmark`): 32 generated courses with
fixed seeds, spread over difficulties 0 to 1, made with the standard terrain
settings (`TerrainConfig::benchmark()`, the defaults) and the default time
limits, sized to the robot (to the reference scale for a body of a body
search), each tried 5 times: the plain try, then four under `EVAL_VARIATION`
with fixed seeds. Nothing in it depends on the run's seed, terrain settings
or `eval_tries`.

- **Fixed test courses.** `TrainConfig::fixed_test_courses` (on for a new
  run, off for runs from before it) takes the validation courses and the
  seeds of their tries from fixed streams (`seeds::fixed_test_course_seed`,
  `seeds::fixed_eval_try_seed`) instead of the run's seed. The course seeds
  keep the validation bit, so no training course can equal a test course
  for any run seed. With the flag off everything is exactly as before.
  Saved courses keep the run's own try seeds.
- **Every evaluation** reports the standard test. When the validation set
  is it (flag on, standard terrain kinds, length and highest difficulty,
  default time limits, 5 tries) the validation result is reused;
  otherwise the 32 courses run as one more parallel batch. Evaluation still
  never touches training.
- **Old runs**: `tobor-train score` prints it as a `STANDARD` line;
  `POST /runs/{id}/benchmark` scores a stopped run's newest saved brain and
  keeps the result in its summary without changing its history.

**Checked.** Walker, 20 generations or rounds, against the baseline
histories (evolution seed 2, reinforcement seed 1): with
`fixed_test_courses=false` and `eval_tries=1` every history record matches
apart from fields added since and the two timing fields; with the defaults
every generation record matches, and every evaluation's standard test
equals its validation set field for field.

## Two tabs: Train and Race

The interface direction chosen on the ideas board (December 2026). It
replaced the first design: four tabs (Robots, Courses, Train, Run), a library
bar, and one app-wide current robot and course. It was built as described
here and then folded into one screen ("One screen" below); the pickers, the
editors, Play and Lab, and the look all carry over.

- **Two tabs, Train and Race.** No Robots tab, no Courses tab and no library
  bar. Each tab has its own robot picker and brain picker, and Race its own
  course; there is no app-wide current robot or course. Each tab remembers
  its choices.
- **Pickers carry new and edit.** A pencil beside a robot or a course opens
  its editor; the picker ends in "New robot" or "New course". The editors
  are today's Robots and Courses screens as full-screen sub-screens with
  Back, Save, Revert and a menu holding Duplicate and Delete.
- **Train and Race use saved robots and courses.** The editor works on a
  copy; leaving it with unsaved changes asks first.
- **The robot picker shows training status**: the standard-test score of the
  brain Train would pick, as a bar and "n/32"; a dashed empty bar for a
  robot with no brain.
- **Race** shows the saved courses as tiles (a thumbnail drawn from the
  course, its name, and the chosen brain's result on it when known), a
  "Random terrain" tile, and a card for the picked course with Edit and Go.
  Go plays the attempt in the arena. "Try them all" writes each result onto
  its tile.
- **Play and Lab**, a switch in the top bar, remembered. Play is the arena,
  one result (new courses: every time, sometimes, never) and Train more.
  Lab is the engineer's view in collapsible panels: arena, the latest
  evaluation as a table, the charts, results by difficulty, training
  signals, brain activity, the body, practice courses and body searches.
- **New brain**: the practice courses are picked as tiles with ticks.
- **Look**: the dark palette with the orange accent; pill buttons, round
  cards, 2 px outlines; Outfit for headings, Figtree for text, IBM Plex Mono
  for Lab data. The arena draws robots as rounded, outlined shapes; the
  editors keep the precise drawing.
- **Words**: a title where a graph speaks for itself, no explanatory
  sentence and no filler labels.

Built in three stages, each checked in the browser at 800 x 600 and at
1280 x 800: (1) the shell, the pickers, the editors as sub-screens, Race's
tiles and the look; (2) Play and Lab; (3) the arena's drawing. No change
to the contract. A later option: carry the standard test's "every time" and
"at least once" counts in `RunSummary`, so the picker's bar can show three
parts.

## One screen

Seen built, the two tabs and the two views showed the same thing three
times: Train's arena, Race's arena and Play are each one recorded attempt by
a saved brain on a course. Train and Race are folded into one screen
(December 2026). Play and Lab stay as its two views. "Front end" above
describes the result.

- **What moves.** Race's course tiles become the course picker in the pick
  bar and replace Train's "watched on" list; "Try them all", "New course"
  and the course pencil move with them. In Play the generation chip opens
  the timeline of saved generations, so any generation can be watched from
  either view while the brain trains.
- **What goes.** The tab bar; Race's side card with Go and Again (the arena
  plays as soon as a choice changes); "Race it" and "Train it"; Race's
  second arena; the word "Replay" as a label.
- **What is given up.** Two setups kept open at once (a brain training in
  one tab, another brain on another course in the other); the tile grid as
  a full page; and a ready home for a real race between two brains or two
  robots, which would need a view of its own.
- **Results on the tiles are for the brain as shown**: the "Try them all"
  result when it was run for the generation on screen, else the evaluation
  Lab's course tables show. "Try them all" uses the generation on screen:
  the held one, else the newest saved one, which can trail the brain in the
  arena by a few generations while training runs. Results from a run made
  while following the newest stay as training saves newer generations (the
  tile's tooltip names their generation); while a generation is held, only
  results for that generation show.
- **Remembered choices carry over**: Train's robot and brain, Race's course.

No change to the contract or the server.

## One learner

**Direction.** Offering two learners to choose from is one too many. A
review of how legged robots are trained and how robot bodies are optimized
(December 2026; sources and their strength are in a report kept outside the
repository) points to one layered design, which is also what the body search
already does:

- **Step-by-step learning trains every brain.** Deployed legged robots train
  their networks this way in simulation; evolution appears only around it
  (tuning a simulator, searching bodies).
- **Evolution changes bodies.** A wide, mutation-only search over structure
  on the outside, a local learner for each body's brain on the inside.
  "Tune its proportions" becomes the body search's resize change, so it no
  longer needs the evolution strategy.
- **The evolution strategy leaves the interface** once the steps below have
  not overturned the step-by-step learner's lead. It stays in the code as a
  baseline.

**What the review says about our open problems.**

- *The bounding gait is a reward question.* Both learners share the same
  gait terms, tuned under evolution on the biped; they do not bind for the
  step-by-step learner. The terms the field relies on are missing for both:
  a cap on rewarded speed (we pay a bonus for finishing sooner), penalties
  on vertical and pitch velocity, a mechanical-power term, foot slip
  measured on the foot's speed in contact, and terms tied to the clock.
- *The Walker's ceiling may be sensing, not body.* A memoryless network
  with forward sensing fails obstacles a network with memory clears
  (reported 0 % and 1 % against 86 % and 80 % on climbing and leaping).
  Our brains have no memory and three to six forward rangefinders; the 2D
  benchmarks give ten rays or a height profile.
- *Reliability near the limit is normal,* and is handled by curricula that
  also step down, wider randomisation in training than in testing, and
  scoring over many tries.
- *The body search is under-powered and its comparison is not yet fair.*
  Published searches use 50 or more bodies and 10 to 30 runs. New bodies
  are usually protected by age since their last body change, not for a
  fixed number of comparisons; children that inherit training age can win
  by having trained longer; a body that grows within its budget meets
  relatively smaller obstacles.

**Steps, each starting with a measurement that can stop it.**

| Step | Change | Measure first | Not worth building if |
|---|---|---|---|
| 1 | Settle the learner question | Three seeds per learner on the rover and the dog, and every robot re-scored with five tries | The evolution strategy matches the step-by-step learner across seeds |
| 2 | A reward that describes a good gait | How much each gait term takes off the step-by-step reward; then add a speed cap, vertical and pitch penalties, a power term, optionally clock terms, on three seeds | Airborne and slip fractions do not fall, or courses finished drop by more than the seed spread |
| 3 | Sensing and memory | Whether the Walker's failures happen once the obstacle has left its sensors' view; then specialists with added rays, stacked observations or a small recurrent layer | Specialists with memory or more rays still stop at about 23 or 24 of 32 |
| 4 | Reliability | How many "sometimes" courses become "every time" under one change at a time | The "sometimes" set does not shrink beyond the seed spread |
| 5 | Body search on the one learner, compared fairly | Eight to ten seeds against the unchanged design, logging body size against terrain and inherited training age | Changed bodies win by less than the seed spread, or mostly through size or longer training |

**M1: seeds and five-try scores (measured).** Rover and dog, seeds 1–3 of
each learner at the generation counts the single runs reached (rover 637
rounds against 439 generations, dog 1184 against 159: the same 3 and 6
minutes of wall time on the earlier machine), plus Walker evolution seeds 2
and 3 at 120 generations beside the existing seed 1 and the three hour-long
step-by-step Walker runs; seed 1 of each is the earlier run (the current
binary reproduces the rover's first 20 rounds exactly). Every final brain
scored on the standard test (see "The standard test": the same 32 courses
and tries for every seed); share of tries × 32, courses finished every
time / at least once:

| Robot, learner | Seed 1 | Seed 2 | Seed 3 | Mean ± sd |
|---|---|---|---|---|
| Rover, step by step | 31.0 (30 / 32) | 30.8 (30 / 31) | 31.0 (30 / 32) | 30.9 ± 0.1 |
| Rover, evolution | 30.6 (30 / 31) | 30.8 (29 / 32) | 30.2 (29 / 31) | 30.5 ± 0.3 |
| Dog, step by step | 25.8 (23 / 28) | 23.2 (18 / 28) | 25.2 (23 / 28) | 24.7 ± 1.4 |
| Dog, evolution | 25.6 (24 / 26) | 25.2 (24 / 27) | 25.4 (24 / 28) | 25.4 ± 0.2 |
| Walker, step by step, 3022 rounds | 22.4 (16 / 25) | 20.6 (17 / 23) | 18.8 (14 / 24) | 20.6 ± 1.8 |
| Walker, evolution, 120 generations | 15.0 (14 / 16) | 15.8 (13 / 17) | 14.4 (13 / 16) | 15.1 ± 0.7 |

The first version of this table scored each run on its own validation
courses (drawn from its seed); there the spread across seeds was 0.2–1.1
of 32 and the Walker read 16.3 against 14.2. On the same courses the
rover's spread falls to 0.1–0.3 (its earlier spread was mostly the draw of
courses), while the step-by-step dog (seed 2: 23.2) and Walker (18.8–22.4)
spread more: what remains is the brains. The draw of 32 courses alone moved
a Walker champion by 3–5 courses. On the rover and the dog the learners are
level: gaps +0.4 and −0.7 of 32, no larger than the differences between
seeds of one learner (ranges 0.6 and 2.6; the rover's +0.4 is just above
its standard deviations of 0.1 and 0.3, at 31 of 32 where both are near
the top), and per seed they change sign or vanish (rover +0.4, 0, +0.8; dog +0.2, −2.0, −0.2). On the
Walker the step-by-step learner leads by 5.5 (per seed +7.4, +4.8, +4.4),
far beyond either spread, though with an hour against 120 generations
(evolution's plateau; 300 generations gave 14.7 on its own courses
earlier). So evolution matches the step-by-step learner where both have
solved the task and falls behind on the hardest robot; nothing here
overturns the step-by-step learner's lead.

**M2: what the gait terms do under the step-by-step learner (measured).**
Each saved round was rerun from its checkpoint (`crates/train/examples/
gait_terms.rs`, 3 rounds each; a rerun reproduces the logged round
exactly), with the progress the divisor takes off split among its terms in
proportion to each term's share of `g_t − 1`. The divisor is not close to 1:
on the hour-long Walker runs it takes 66–69 % of the progress feedback in
round 10, 50–54 % in round 100 and 30–33 % from round 600 on
(progress-weighted mean `g_t` 3.1–3.3, then about 1.5); posture takes 54–62 %
of that loss, slip 22–31 %, smoothness 15–17 %. On the dog it ends at 39 %
(g 1.72; slip 50 %, posture 30 %, smoothness 20 %), on the rover at 28 %
(g 1.49; slip 74 %). So the terms bind in the sense that the learner pushed
`g` down from 3 to 1.5, but they do not penalise bounding: on the seed-1
validation courses each finishes (17 and 15), the step-by-step Walker runs at
3.20 m/s (0.41 of the speed reference, 2.0 body lengths per second) with
flight 46–50 %, contact slip 32–40 % of contact ticks and contact-point speed
0.27–0.38 m/s, yet its episode divisor is lower than evolution's walker
(1.47 against 1.57 at 1.09 m/s, 0.14 of the speed reference, flight 32 %,
contact slip 27 %, 0.15 m/s): posture 0.073 against 0.082 (it runs taller,
height 1.03 of rest, tilt 9.6° against 8.3° on easy courses), slip 0.047
against 0.095 because slip is metres skated per metre progressed, so a fast
gait that skates more per contact still scores lower, and smoothness 0.078
against 0.054, the only term where bounding is worse (2 % of `G`). Effort
(0.001 per attempt against 0.64 of progress) and the fall penalty (0.015) do
not bind. Cost of transport from the simulator's effort estimate (effort ×
`P_max` × seconds ÷ weight × distance) is 1.0–1.3 for the step-by-step
champions and 2.0 for evolution's, so a power term per metre would also
favour the bounding run; per second (as `effort` is) it would not. What the
reward pays for speed, on a typical finished Walker course (23.6 m, 60 s
limit): the attempt score gives 1.66 for the 7.4 s bounding run and 1.47 for
the 21.6 s walk (speed bonus 0.44 against 0.32, divisor 1.47 against 1.57),
so even evolution's objective prefers the bounding run, by 12 %. The
step-by-step learner maximises the return discounted over 10 s: 9.5 for the
bounding run (half of it the finish bonus, paid 7.4 s in) against 3.3 for
the walk. Speed is worth a factor 2.9; to make the bounding run no better
than the walk its divisor would have to be 4.2 instead of 1.5. The terms
that bind for this learner are posture and slip, and neither stands against
speed; the reward as it stands pays about three times as much for running
the course three times as fast.

**M3: is the obstacle in view when the Walker fails? (measured).** The six
rangefinders sit on the core at 0.76 robot heights above flat ground in the
rest pose, 0.14 m ahead of its centre, pointing 20°, 34°, 46°, 57°, 66° and
77° below horizontal, each with a range of 1.91 heights. On flat ground the
first reaches nothing (it would meet the ground 2.2 heights ahead), the
others meet it 1.21, 0.83, 0.58, 0.43 and 0.26 heights ahead of the core
(1.01 to 0.06 ahead of the front foot). Nothing looks down under or behind
the feet in the rest pose. The seed-1 champion's tries on its validation
courses (`crates/train/examples/sensing_failures.rs`, five tries as scored:
12 never, 6 sometimes) give 75 failed tries; 6 end on open ground away from
any obstacle. Of the other 69, at the decisive moment (the take-off before a
gap, the last second before a fall, the moment progress stopped before a
stall) the obstacle was in view of at least one ray in 63, had left every
ray's view in 6 (falls in which the body had already pitched so far that no
ray met the ground), and was never seen in 0. Seeds 2 and 3: 70 of 71 and
72 of 78 in view, 0 and 2 never seen. Steps, hurdles and stairs are seen
early: first sight 1.3–1.8 s (median per kind and seed) before the decisive
moment, about one height (0.7–1.7) ahead of the front foot, and at a stall the robot stands
with three to five rays on the face and top of the step it cannot climb
(v21, a 0.35-height step: stalled 0.08 heights past its foot with rays 3–6
reading 0.12–0.34 heights onto it, first seen 1.0 s earlier). Gaps are the
exception: by the geometry the gap's start shows as missing ground about
1.2 heights (0.7 s) ahead, but its far edge enters a ray only 0.4 s
(median; 0.6 s on seed 3) before take-off, under one stride of 0.58 s in 19
of 20 tries on seed 1 and 14 of 19 and 8 of 17 on seeds 2 and 3, when the front foot is already within 0.4 heights
of the near lip (v27, a 1.17-height gap: far edge first seen 0.2 heights
before the lip, 0.4 s before take-off, rays 3–5 on it at take-off). So
forgetting is not what fails: in 63 of 69 failures the obstacle is still in
view, and the 6 that left view are tumbles already under way. The failures
are capability at steps above about 0.3 heights and hurdles above about
0.25, which the robot looks at while it stalls, and at gaps of about one
height and more, short warning of the far edge, which is a matter of range
and angle (the longest ray that meets the ground reaches 1.2 heights ahead
of the core), not of memory.

**Step 2, first try: a reward that stops paying for speed (measured; not
kept).** Experimental terms for the step-by-step learner, in `crates/train`
only (`reinforce::RewardExperiment`, `tobor-train --exp-reward KEY=JSON`,
all off by default and a run with them off identical to before): a cap on
paid progress per tick (`speed_cap`, a fraction of the speed reference), a
finish bonus without its speed part (`flat_finish`), slip measured as the
summed sliding speed of the touching parts over `contact_slip` × the speed
reference instead of metres skated per metre progressed (still capped at 1,
weight 2), and `flight_penalty` per second with nothing touching. Walker,
standard test, champion gait on the standard courses (air = ticks with
nothing touching, sliding = contact ticks whose contact point slides,
contact-point speed in m/s, speed ÷ speed reference). Stage 1, seed 1,
round 600:

| Reward | Standard test (every / once) | Air | Sliding | Contact speed | Speed | Tilt |
|---|---|---|---|---|---|---|
| Unchanged | 20.4 (16 / 24) | 46 % | 36 % | 0.32 | 0.33 | 15.2° |
| Cap 0.2 + flat finish | 17.4 (14 / 21) | 49 % | 31 % | 0.24 | 0.30 | 11.9° |
| … + contact slip 0.1 | 19.8 (16 / 23) | 44 % | 31 % | 0.26 | 0.28 | 11.2° |
| … + flight 0.05 per s | 19.0 (16 / 22) | 12 % | 42 % | 0.89 | 0.27 | 7.2° |
| Cap + flat + contact slip 0.05 + flight 0.05 | 17.4 (15 / 20) | 12 % | 49 % | 0.99 | 0.29 | 7.9° |
| Cap + flat + contact slip 0.05 | 20.4 (16 / 25) | 48 % | 31 % | 0.28 | 0.29 | 7.3° |

The cap barely slows the robot (0.27–0.30 of the speed reference against
0.33): speed above it is no longer paid but costs nothing, and the finish
bonus still arrives sooner, so the discounted return still prefers it. The
flight penalty takes time in the air from 46 % to 12 %, but the robot then
skates with a foot down (contact-point speed 0.9–1.0 m/s, where the contact
slip term is already at its cap of 1 and has no slope left), and loses 1–3
courses. Stage 2 took the cap + flat finish + contact slip 0.1 (the only
variant where both air and sliding fell without losing more than a
course), to 1000 rounds on seeds 1–3, against the unchanged hour-long runs
re-scored at round 1000: standard test 19.8, 20.4, 15.2 (mean 18.5 ± 2.8)
against 21.0, 20.6, 17.0 (19.5 ± 2.2); air 45, 46, 41 % (44.0) against 44,
42, 46 % (44.3); sliding 30, 32, 30 % (30.5) against 41, 33, 34 % (36.1);
contact-point speed 0.28 against 0.38 m/s; speed 0.27 against 0.34 of the
reference; tilt 9.8° against 12.6°. The attempt score the evolution strategy
would give the champions is unchanged (1.05 against 1.05 on the standard
courses; evolution's own 120-generation champion scores 0.81 there at 0.13
of the speed reference), so the two objectives still agree that the faster
gait is the better one. The dog (seed 1, 1184 rounds) and the rover (637)
did not break: 26.4 against 25.8 and 30.6 against 31.0, the dog with less
sliding (48 % against 58 %), the rover's wheels sliding more (64 % against
44 %), neither slower. By the plan's stop rule this is not worth keeping:
time in the air does not fall, and the courses drop by 1.1, more than the
0.8 allowed though less than the spread between seeds on the standard test
(sd 2.2–2.8 at round 1000). Two further settings were tried (contact slip
0.05 with and without the flight penalty, rows 5 and 6) and also fail. What
the measurements point at instead: speed above a cap has to cost something,
not merely stop paying (with discounting, an unpaid excess is still free), and
a flight term needs a slip term that keeps its slope at high sliding speeds.

**Step 2, last round: speed that costs (measured; not kept; step 2
closes).** Two more experimental terms, off by default: `excess_cost`
(with the speed cap, progress beyond it costs that much per unit instead of
merely going unpaid, not divided by the gait divisor, so at 1 the reward per
tick peaks at the cap speed) and `contact_slip_max` (the ceiling of the
contact slip term, 1 before; 1e9 leaves it no ceiling). Stage 1, Walker,
seed 1, 600 rounds from scratch, measured as in the first try:

| Reward | Standard test (every / once) | Air | Sliding | Contact speed | Speed | Tilt |
|---|---|---|---|---|---|---|
| Unchanged | 20.4 (16 / 24) | 46 % | 36 % | 0.32 | 0.33 | 15.2° |
| Cap 0.2 + flat finish + excess cost 1 | 17.8 (13 / 21) | 34 % | 29 % | 0.27 | 0.19 | 3.9° |
| … + contact slip 0.1 without ceiling | 17.4 (17 / 19) | 40 % | 34 % | 0.25 | 0.20 | 4.5° |
| … + flight 0.05 per s | 17.2 (14 / 20) | 1 % | 28 % | 0.42 | 0.17 | 6.8° |

A cost on excess speed is what finally slows the robot: all three settle at
the cap (0.17–0.20 of the speed reference against 0.33) and stand far more
upright. With the flight penalty on top the robot nearly stops leaving the
ground (1 % in the air), and with the slip term keeping its slope it no
longer skates to do so (contact-point speed 0.42 m/s against 0.9–1.0 in
the first try). But sliding falls by only 2–8 points, and every variant
loses 2.6–3.2 courses of 32 at round 600, more than the 2 allowed. None
meets the keep rule, so stage 2 was not run, and step 2 closes with the
gait as it is. Single-seed numbers at round 600; whether a slower, grounded
gait catches up with longer training is not measured.

**Step 3, first try: seeing gaps sooner (measured; not kept).** A Walker
with two more rangefinders at the existing mount, 17° and 12° below
horizontal with ranges of 3.2 and 4.5 heights, meeting flat ground 2.6 and
3.7 heights ahead of the core in the rest pose (against 1.2 for the longest
ray that reaches it), kept as a robot file outside `presets/`. Each
hour-long champion (round 3022) was continued for 600 rounds through the
body search's inheritance (`tobor-train --inherit-from CHECKPOINT --robot
ROBOT`, an experimental option: new inputs start at zero weight, config,
curriculum and round count carry over), once with the variant and once with
the unchanged Walker as the control; same seeds, scored at round 3620 on the
standard test, gaps from `sensing_failures` (every gap approached in the
five tries on the standard courses, finished tries included):

| Walker | Standard test, seeds 1 / 2 / 3 | Mean ± sd | Air | Sliding | Failed tries ending at a gap | Gaps crossed | Far edge first seen before take-off |
|---|---|---|---|---|---|---|---|
| Champions, round 3022 | 22.4 / 20.6 / 18.8 | 20.6 ± 1.8 | 45 % | 35 % | 27 | 56 of 64 | 0.6 s |
| Control, round 3620 | 21.2 / 19.6 / 19.2 | 20.0 ± 1.1 | 46 % | 35 % | 24 | 53 of 61 | 0.6 s |
| Far sight, round 3620 | 21.4 / 19.4 / 17.6 | 19.5 ± 1.9 | 47 % | 35 % | 27 | 55 of 65 | 1.9–2.1 s |

The new rays do what they were built for: the far edge of a gap now enters
view 1.9–2.1 s (median per seed) before take-off, with the gap still about
three heights ahead of the front foot, against 0.5–0.6 s and 0.6–0.8 heights
for the control; no gap went unseen in any run. The robot does not use it:
paired by seed the variant scores +0.2, −0.2 and −1.6 against its control
(mean −0.5, sd 0.9), failed tries ending at a gap change by −3, +5 and +1,
and the share of gaps crossed is the same (85 % against 87 %). The widest
gap on the standard courses is 0.77 heights and every run crosses it at
least once, so the test cannot show a larger largest gap; gaps of 0.5–1
height are where the misses are, and there the variant crosses 28 of 35
against 24 of 31. By the stop rule (the standard test does not rise by more
than the seed spread and gap failures do not clearly fall) this is not
worth keeping, and `presets/robots/walker.json` stays as it is. Earlier
sight alone does not help a brain without memory within 600 rounds; whether
it helps with memory, longer training or wider gaps is not measured.

**Step 3 closes without a build.** M3 found the obstacle still in view in
63 of 69 failures, and the first try shows that seeing a gap sooner is not
used. Neither points at memory, so stacked observations and a recurrent
layer are not built; a brain with memory was not itself tried. What is left
of the Walker's misses is steps above about 0.3 heights, hurdles above about
0.25 and the wider gaps, which it looks at and still fails: a question of
what this body and its learned gait can do (step 5), and of doing it every
time (step 4).

**Step 4: reliability (measured; nothing kept).** First, what separates a
passing try from a failing one on the same course. The three Walker
controls of step 3 (round 3620) ran every standard course 24 times
(`crates/train/examples/try_draws.rs`: tries 0–4 are the standard test's
own, reproduced exactly, and tries 5–23 continue its seed sequence). Over 24
tries "sometimes" grows from 9, 8 and 11 courses to 13, 13 and 14, with
pass rates from 4 % to 96 %. Nothing drawn predicts the outcome: within a
course, the friction of the feet, of all parts, and the mean and lowest
motor strength each correlate with passing at |r| ≤ 0.09 (about 300 varied
tries per seed). The plain try, without any randomisation, fails on 2 of
13, 7 of 13 and 7 of 14 of those courses. With a tenth of the test's
perturbation (same seeds) the 24-try score is the same to the tenth (21.8,
20.0, 18.5 of 32) and "sometimes" is 13, 12 and 15: any small disturbance
gives the same pass rate, so the misses are at the edge of what the
brain can do, not sensitivity to motor strength or friction. The standard
test does not follow the run's randomisation (its first try is plain and
the others use the fixed `EVAL_VARIATION`, whatever the run trains with).
The curriculum already steps down (when the champion's smoothed
completion on the harder half of a round's generated courses falls to
0.3, after at least 10 rounds at the level). So of the review's three
candidates, wider training randomisation is ruled out by the measurement
and a curriculum that steps down already exists. That left more tries per
course, tried two ways, each inherited from the hour-long champions for
600 rounds on seeds 1–3 and paired with the step-3 controls:

| Walker, round 3620 | Standard test, seeds 1 / 2 / 3 | "Sometimes" over 5 tries | "Sometimes" over 24 tries | 24-try score |
|---|---|---|---|---|
| Control | 21.2 / 19.6 / 19.2 | 9 / 8 / 11 | 13 / 13 / 14 | 21.8 / 20.0 / 18.5 |
| 3 generated courses per round instead of 6 (same 128 attempts, about 26 per course instead of 16) | 19.6 / 19.8 / 19.2 | 9 / 9 / 9 | 15 / 14 / 15 | 21.1 / 19.8 / 18.7 |
| 256 attempts per round instead of 128 (32 per course) | 22.0 / 20.0 / 18.6 | 7 / 10 / 10 | 10 / 15 / 14 | 22.7 / 20.0 / 18.5 |

Paired with the control (change minus control, mean ± sd over seeds): fewer
courses per round, standard test −0.5 ± 1.0, "sometimes" −0.3 ± 1.5 over 5
tries and +1.3 ± 0.6 over 24; more attempts, standard test +0.2 ± 0.7,
"sometimes" −0.3 ± 2.1 over 5 tries and −0.3 ± 2.5 over 24. Neither shrinks
the "sometimes" set beyond the spread between the control seeds (sd 1.5
over 5 tries, 0.6 over 24), so nothing is kept and the dog and the rover
were not checked. Both are existing settings (`courses_per_gen`,
`learner.settings.attempts`); no new setting was built. At this round
count the Walker's misses are not a matter of practice per course or of
the perturbation: what it fails sometimes, it fails at random.

**Step 5: the body search compared fairly (measured; no lead that
survives).** Body searches with the step-by-step learner, seeds 1–8 of the
Walker (10 rounds) and the dog (6 rounds), default settings (6 bodies, 50
rounds of training per body per search round, grace 2, 9 tries), each
selecting on its own validation courses so that the standard test is held
out; seeds 1–2 are the earlier searches (round 1 reproduced exactly with
the current trainer). At the last round the design and the best changed
body by the search's own comparison were scored on the standard test (all
at the design's scale, as every body is pinned to it) and over 24 tries;
both lines are at the same training age (500 and 300 rounds).

| Standard test, 5 tries | Design, mean ± sd | Best changed body | Changed − design, mean ± sd | Changed wins | 24 tries: changed − design |
|---|---|---|---|---|---|
| Walker | 18.0 ± 2.0 | 20.1 ± 2.0 | +2.1 ± 2.2 | 6 of 8 | +2.1 ± 2.4 |
| Dog | 24.2 ± 0.6 | 25.4 ± 0.9 | +1.1 ± 1.0 | 6 of 8 (2 ties) | +1.0 ± 0.9 |

On the Walker the differences per seed run from −1.0 to +5.6; the largest
is seed 6, where the design had learned nothing by round 50 (0 of 32 at
the first comparison, reproduced on a rerun) and stayed behind. The mean is
under its spread, so there is no lead by the rule. On the dog the lead
passes the rule, so stage B took it apart. *Selection alone*: the same eight
dog searches with every child an unchanged copy of its parent's body
(`tobor-train search --copies-only`, experimental) give +0.2 ± 0.7 for the
best copy against the design (+0.2 ± 0.4 over 24 tries). A copy bred from
an untrained design trains exactly as the design does (same seeds); one
bred later differs only because its optimiser restarts. So the changed
bodies beat the best copy by +0.9 ± 0.7 per seed. *Size*: four of the eight
dog winners are 15–16 % taller than the design on terrain sized to the
design; they gain +1.4 against +0.85 for the four of the design's height
(correlation of gain with height 0.3). *Equal compute*: a search spends six
bodies' training, 3000 rounds on the Walker and 1800 on the dog. The design
trained alone for that long scores 20.6 ± 1.8 (Walker, the hour-long runs at
round 3022) and 24.9 ± 0.8 (dog, the three M1 runs continued to round 1800),
against 20.1 ± 2.0 and 25.4 ± 0.9 for the search's winners. The Walker's
winners are no better than the design given the same compute; the dog's
are 0.5 better, inside the spread. So a body search finds dog bodies that
beat the design at the same training age by about a course, not through
selection among brains. Part of that goes with being taller, and none of it
beats spending the same compute on the design. Not measured: the winning
bodies trained on for as long as the design alone, which is what would show
whether they are better bodies or only quicker to train. Nothing is built
for this step.

**After the steps: one learner in the interface (built).** The five
steps are measured and none overturned the step-by-step learner's lead, so,
as the direction above says, the evolution strategy leaves the interface.

- **A new brain always learns step by step.** The new-brain dialog loses
  its choice of how to learn, the variations-per-generation setting and the
  advanced settings that belong to evolution only. The main step-by-step
  settings sit under "Learning"; the rest stay under Advanced.
- **The body: keep it, or search.** "Tune its proportions" goes as a choice
  of its own, since it needed evolution. The body search's "what may
  change" gets a "Proportions only" shortcut that leaves only "Resize a
  part" on; pressing it again puts back what was ticked before.
- **Brains already trained by evolution stay usable.** They open, play,
  show their charts and any tuned body, and can train more, by evolution as
  before. They carry an "evolution" tag; step by step is no longer called
  out, being the only way a new brain learns.
- **Given up.** Choosing evolution for a new brain, and tuning motor
  strength, weight and sensor placement as continuous values: the search's
  resize changes a part's length and thickness only.
- **Not changed.** The contract, the server and the command line, where
  `--learner` still chooses and evolution stays the default, as the
  baseline for comparisons.

## One robot, one brain

(What this section says about a robot's brain and its body search being two
things side by side is replaced by "One training" below. The rest stands.)

Seen in use, the list of brains and the list of body searches under each
robot read as separately saved sessions that had to be managed: "No brains
yet" over a robot whose searches held brains, a drop-down to say which
session was on screen. The owner's model is simpler and is adopted here
(December 2026): **a robot is a body with at most one brain. Training
continues that brain; saving stores it with the body.**

- **The brain.** A robot has no brain or one. "Train" makes it, with the
  settings chosen then; training more continues it. "Reset brain" deletes
  it, after a confirmation that names its generations, so the robot can be
  trained from nothing, with other settings if wanted. There is no list of
  brains and no "New brain".
- **The body search.** A robot has no search or one. A search is a
  workspace: its bodies and their brains are kept, so it can be stopped,
  resumed and survive a restart, until it is discarded. "Save as" on a body
  makes a new robot with that body and its brain. "Save this brain" on the
  starting design makes that brain the robot's own, replacing the brain it
  had after a confirmation that shows both. "Discard" deletes the search
  and every body not saved, after a confirmation. A new search can start
  only when the robot has none.
- **Editing a robot that has a brain or a search.** The brain belongs to
  the body it was trained on. Saving a change to the body (anything but the
  name) asks: "Save as a new robot", which leaves the robot, its brain and
  its search as they were, or "Save and reset", which deletes the brain and
  the search. A change of name alone saves as before. So a brain is never
  shown for a body it was not trained on, and the "earlier body" and
  "design edited since" states are gone.
- **Deleting a robot** deletes its brain and its search with it, after a
  confirmation that says so.

### The screen

- **Pick bar**: the robot picker and its pencil. When the robot has a
  search, a two-way switch beside it: "Brain" and "Body search". The brain
  picker, its lists ("all robots" included) and "New brain" are gone. On
  the right, "Body search" opens the search settings when the robot has no
  search.
- **The course picker moves into the Arena panel's header** (Lab, for a
  brain and for a search) and onto the arena card (Play): it chooses what
  the arena plays, not what is trained, and beside the robot it read as a
  training setting.
- **No brain yet**: the card with "Train", which opens the training
  settings. With a brain: Lab's Run panel and Play's buttons carry "Train
  more" / Pause / Stop as before, and "Reset brain".
- **The search view** is as built (the Body search panel, the arena, the
  family tree), plus "Discard" among its controls when it is stopped.
- The top-bar status still shows what is training when it is not on
  screen; clicking it opens that robot on its brain or its search.
- The robot picker's tiles keep the brain's score and mark a robot that
  has a search.
- **The arena's "Best brain / Variations" switch is one toggle, "Show
  all"**: the best brain is always on screen and highlighted, and the
  toggle adds the others around it as ghosts.
- **The top bar names the server only when something is wrong**
  (connecting, local mode, a protocol mismatch, the live socket down).
  Connected and ready, it says nothing.

### Contract and server

A brain is still stored as a run and a search as a search; the server keeps
the two rules. No file format changes.

- `TrainStart` is refused for a robot that has a brain; `SearchStart` for a
  robot that has a search. Reset is `DELETE /runs/{id}`; Discard is
  `DELETE /searches/{id}`.
- `AdoptRequest::replace`: adopting body 0 when the robot has a brain is
  refused without it; with it, the robot's brain is replaced. Body 0 is
  refused when the library robot is no longer the search's design.
- `PUT /robots/{id}`: a change to the body of a robot that has a brain or a
  search is refused (409) unless `?reset=true`, which deletes both first. A
  robot that is training, or whose search is running, is stopped first by
  the client; the server refuses while either is active.
- `DELETE /robots/{id}` deletes the robot's brain and search too, and is
  refused while either is active.
- `RunSummary::robot_current` and `SearchInfo::robot_current` stay in the
  contract and are true for everything the rules above allow.

### What happens to what is already saved

At start-up, before it serves anything, the server brings saved data under
the two rules. Nothing trained is deleted; it only moves.

- A robot with several brains keeps the one with the best standard-test
  score (unmeasured brains rank below measured ones; ties and the
  unmeasured go by most generations, then newest). Each other brain
  becomes the brain of a new robot with the body that brain was trained
  on, named after the robot: "Rover (brain 2)", "Rover (brain 3)".
- A brain whose robot was edited since, or deleted, is treated the same
  way: it gets a robot of its own with the body it was trained on.
- A robot with several searches keeps the one with the most rounds done
  (ties: newest). Each other search moves to a new robot with that
  search's starting design: "Rover (search 2)".
- A search whose design was edited since moves likewise to a robot with
  its own design.
- It is safe to interrupt and to run again: it does nothing once every
  robot has at most one brain and one search, both for its current body.
  What it moved is written to the server's log and to
  `data/one-brain-migration.json`. A move re-points files in place (the
  new robot first, then the run's checkpoints and its `run.json`; for a
  search every body run, `state.json`, then `search.json`); the moves
  still to do are kept in `one-brain-migration.pending.json` until done.

Built (December 2026): `crates/server/src/migrate.rs` and the rules in the
server, the screen in `web/`. Checked on a copy of real-sized data (6 robots
with 16 brains and 3 searches became 17 robots, 11 moves, nothing lost, a
second start changed no file) and in a browser against the real server:
reset, train from nothing, replace a brain from a search, discard, the two
ways to save a changed body, deleting a robot with a brain, starting a
search from the pick bar.

### Not built

- Continuing a brain with changed training settings (other practice
  courses, other terrain): the settings are fixed when training starts, as
  before. To change them: reset the brain.
- Starting a search from the robot's trained brain. (Built since: see
  "One training" below.)
- Keeping a brain through a small edit of the body. A brain whose inputs
  and outputs still fit could carry on; for now any change to the body is
  "Save as a new robot" or "Save and reset".
- Two brains for one body side by side. Duplicate the robot instead; the
  copy starts without a brain.

## One training

The owner's question on the built result: "why are body search and brain
still separate? how can it assess new body types without also evolving
their brains?" It cannot, and it does not: every body of a search trains a
brain. The two were separate only because a search trained its starting
design from nothing, beside the brain the robot already had. A robot with
both held two brains for one body, and the screen needed a switch between
them. Adopted (December 2026): **a robot has one training. A body search is
that training with changed bodies tried alongside. Its starting design is
the robot, and the starting design's brain is the robot's brain.**

- **Starting a search.** On a robot with a brain the search starts from
  that brain: the starting design carries on from the brain's newest saved
  state, and the first changed bodies are bred from it and inherit it. The
  training settings are the brain's and are not asked again; only the
  search's own settings are. On a robot without a brain the search makes
  the brain, untrained, with the settings chosen then.
- **While a robot has a search, its brain trains only as part of it.**
  "Train more" is the search's Resume. So the starting design stays the
  control: at every round it has had the same training as the other bodies
  since the search began.
- **Rounds count from where the brain stood.** A search started at
  generation G ends round r at G + r × the generations per round. A changed
  body inherits its parent's training age, as before.
- **Discard** ends the search: the changed bodies go with their brains, and
  the robot keeps its brain as the search trained it. Robots saved from the
  search stay. After that the brain trains alone again, and a new search
  can start from it.
- **Reset brain** deletes the brain, and the search with it when there is
  one: the search is built on that brain.
- **"Save as"** on a changed body makes a new robot with that body and its
  brain, as before. "Save this brain" on the starting design is gone: that
  brain is the robot's already.
- Editing and deleting a robot follow "One robot, one brain" unchanged.

### The screen

- **Pick bar**: the robot picker and its pencil. The "Brain | Body search"
  switch is gone. "Body search" on the right stays for a robot without a
  search; it is off while that robot's brain is training or paused.
- **Lab, a robot with a search**: one view. The Body search panel stays on
  top as built (its state, the round, its controls, the strip of living
  bodies), then the arena and the family tree. Below and beside them are
  the panels every brain has (Run, the evaluations, the charts, brain
  activity) and the search's own (the body on screen with "Save as", "Best
  body vs start"). **The strip chooses the body; every panel shows that
  body's training.** The starting design is the robot itself. (The strip
  and the family tree have since become one, above the arena; see "The
  family tree and the newest brain" below.)
- **The Run panel, with a search**: the figures of the body on screen. The
  state and Pause / Stop / Resume are said once, in the Body search panel.
  "Reset brain" is offered when the search is stopped and the starting
  design is on screen; its question says the search goes too.
- **Play** shows the robot's own brain, as before. With a search, its state
  and its buttons are the search's: "Train more" resumes it, Pause and Stop
  act on it, and the state chip names the round.
- **The settings dialog** for a search on a robot with a brain shows only
  the search's own settings and says where it starts ("from its brain,
  1500 generations"). On a robot without a brain it is as built.
- **Questions.** Discard: how many changed bodies go, and that the robot
  keeps its brain, with its generations. Reset with a search: that the
  brain and the body search are both deleted.
- The robot picker's tiles, the top-bar status and the no-brain card are
  as built.

### Contract

- `ClientMsg::SearchStart::config` is optional: absent for a robot that has
  a brain (the search uses the brain's settings), required for one that has
  none. Refused when the brain tunes its body, has no saved state yet, or
  anything is training.
- The robot's brain is its run whose `RunSummary::search` is `None` or
  names body 0. While a robot has a search, its brain's run carries
  `SearchRef { body: 0 }`, and `SearchBody::run_id` of body 0 is that run.
- `BodySearchSummary::start_generation`: the starting design's training age
  when the search began (0 for a search saved before this).
- `DELETE /searches/{id}` keeps body 0's run, which becomes an ordinary run
  again. `DELETE /runs/{id}` on the brain of a robot with a search deletes
  the search and every body with it. `TrainResume`, `TrainPause`,
  `TrainUnpause` and `TrainStop` are refused for body 0's run as for every
  body's run.
- `AdoptRequest` is the new robot's name only; body 0 is refused.

### Engine and server

- `tobor_train::search::Search` can start from a saved trainer state as
  body 0 (the brain's run keeps its own id and, if it has one, its pinned
  scale; changed bodies pin to the same scale, as they do now). The round's
  target counts from `start_generation`.
- The search's worker finds a body's run through the search's record, not
  by deriving its id.
- A discard is safe to interrupt: body 0's run is made ordinary first, then
  the other bodies go, then the search's folder. Start-up finishes a
  discard that was cut short.
- While here, three findings of the code review that sit in this code: a
  search whose thread fails is rolled back to its last saved state like one
  cut short by a crash (C1); a body the saved state knows but the record
  does not list is put back in the record at start-up (C2); the standard
  test is refused for a body of a search that is running (C6).

### What happens to what is already saved

Body 0 of a saved search already has a run of its own marked as body 0, so
a robot that has a search and no other brain needs nothing: that run is its
brain. Only a robot that has **both** a brain and a search holds two brains
for one body. At start-up, in the same pass and with the same care as
before (in place, nothing trained deleted, logged, safe to run again):

- The robot keeps its own brain. Its search moves to a new robot with the
  search's starting design, named after it: "Rover (search)". That robot's
  brain is the search's starting-design brain.
- When several searches leave a robot in the same pass they are named
  "Rover (search)", "Rover (search 2)" and so on. A robot without a brain
  of its own keeps its best search (most rounds, then newest), as before.

### Not built

- Training the brain alone while the robot has a search. Discard the search
  first.
- Making a changed body the robot's own body. "Save as" makes a new robot.
- Changing a search's settings when it is resumed.

### Built (December 2026)

Built as planned, with these choices made on the way:

- **Start-up repairs delete only on positive evidence.** A Discard writes a
  marker in the search's folder first, and start-up finishes a Discard only
  where the marker is. A start writes the search's record last, so a start
  cut short leaves a folder without a record, which start-up removes with
  the changed bodies made for it; the brain is ordinary again and unchanged.
  Anything else that looks wrong is repaired without deleting: a starting
  design's run that lost its mark gets it back, and a changed body's run
  whose search folder is missing stays on disk and is logged.
- **A Reset cut short keeps the brain.** The changed bodies go first, the
  brain last.
- A search cannot start from a brain that has no saved state yet, that was
  trained on another body than the robot has now, or that tunes its body.
- Saving the starting design from a search is refused (400): it is the
  robot itself.
- Start-up names skip names the library already has, for brains as well as
  searches.
- A paused search refuses the standard test for its bodies too, not only a
  running one.
- **The screen.** A stopped search's button reads "Train more" in both
  views. Play offers "Reset brain" while the search is stopped. With a
  search the Run panel shows figures only. The no-brain card has one
  button, "Train": "Body search" is in the pick bar. Lab opens a stopped
  search on its best body. Starting a search from Play switches to Lab.
- **Open.** A search whose thread fails is rolled back by the same code a
  restart uses, but no test makes the thread fail. Renaming a robot while
  its search runs leaves the bodies' runs with the old name until the next
  rename, as before.

### The family tree and the newest brain (December 2026)

The owner, watching a search: "I see 6 bodies when searching. Does it ever
mutate from existing bodies? ... I'd expect to see a family tree. Also, I
should have a way to fast forward to the latest generation when it's
playing a robot." With the default settings no body can be replaced before
the comparison of round 3, and the tree was drawn as lifetimes along the
rounds, so for the first rounds it was six parallel bars.

- **The family tree is drawn as one.** The starting design on the left,
  every body to the right of the one it was made from, joined by a line;
  the bodies made from one body sit under each other in the order they
  were made. A body says its name, what changed, its latest score, and
  whether it is the best or in training. It no longer shows the rounds;
  the round a body was made and retired is in its tooltip and in the body
  panel.
- **Only the lines that still live are drawn**: the living bodies, the body
  on screen, and the bodies they came from. A body counts the retired ones
  made from it that are left out ("+3"). A "retired" switch in the panel's
  header draws every body; it is remembered. So the tree stays about as
  tall as the bodies alive at once, and scrolls when "retired" makes it
  taller.
- **Until the first body can be replaced the header says when**: "new
  bodies after round 3" (the comparisons a new body is safe for, plus one).
- **Skip to newest.** A button beside play / pause in both playback bars.
  It shows at once what the arena would show when the attempt on screen
  ends: a newer generation (in Lab the button carries its number), the
  final saved brain once training has stopped, or, in a search with Live
  on, the body in training. From a held generation it goes back to the
  newest; in Play it also follows again. It is off while the newest brain
  is the one playing. The arena's "Newer: generation N · plays next" and
  "Show newest (N)" tags are gone: the button says it once.

The owner, the same day: "I think my confusion was that bodies were shown
at the top, and you're saying the family tree was at the bottom? seems like
these should go together (top is fine if that fits better), and make the
workflow more clear to the user." And, seeing it: "the tree could end up
taking up the whole screen. I think it needs to be a canvas (zoom, pan,
reset) with movable divider between it and the arena."

- **The bodies are the tree.** The row of body cards and the Family tree
  panel are one thing, in the Body search panel above the arena. A body in
  the tree is the card: its picture, its name, what changed (or "training ·
  gen N"), its latest score, and how far it is through the round.
- **The steps of a round are written above the tree**: 1 Train, 2 Compare,
  3 Replace, the one the search is at lit ("body 3 of 6" while it trains).
  Each says in a few words what it does and in its tooltip the rest. The
  third says "first after round 3" until a body has been replaced. The
  status chip no longer says "Comparing"; the step does.
- **The tree is a canvas in a place of a set height.** Usually the whole
  tree is shown in the middle, shrunk to fit down to three quarters of its
  size (smaller, the words cannot be read); past that it keeps the body on
  screen in view, moving only as far as it must. Dragging moves it and the
  wheel zooms, as in the arena (a mouse wheel or a pinch zooms about the
  pointer, a two-finger scroll moves). From then on it stays where it was
  put until "Reset view", which shows only then.
- **A bar between the Body search panel and the arena** is dragged to give
  the tree or the arena more room; the arena takes what the tree leaves of
  the window and keeps at least 224 px. Arrow keys move it, a double click
  returns the usual height, and the height is remembered. The usual height
  is five rows, less on a low window so the arena keeps 260 px.
- Not done: the tree has no zoom buttons (wheel or pinch only), and Play
  still shows a search as the one robot, without the tree.

### Revert to a body (December 2026)

The owner: "from the family tree, give me a way to revert back to a given
body. this would remove descendents. could be right click on a button that
appears when clicking on the body, whatever fits best with the current UI.
likewise I want a way to reset the brain, but I think the app already has
this."

**What a revert is** (the contract is the module documentation of
`tobor_model::search`, "Reverting to a body"). On a stopped search, for a
body X that is retired or has bodies made from it:

- Every body made from X, directly or through others, is removed for good,
  with its brain and its run. A body's id is its place in the list, so a
  removed body keeps its place and is marked (`BodyVariant::removed`);
  everything that counts, draws or charts bodies leaves it out.
- X lives again if it was retired, from the last saved state of its own
  run (the checkpoint written when its last round's training ended). It
  trains to the end of the round like the others, so it first makes up the
  generations it missed.
- X is protected from retirement as a new body is, counting only its
  comparisons from then on (`BodyVariant::restored`), and it is never
  retired at the first of them, even with no protection set: it has to be
  living when its changed copy is made.
- The next new bodies are made from X: the breed step of the first round
  completed after the revert takes its parents from the bodies reverted
  to, and from no others, and each of them gets at least one changed copy
  even when no place is free (the living bodies are then one more than the
  setting for a while; retirement brings them back). Without this a body
  that had been out-competed would mostly be retired again before it had a
  child, and the revert would do nothing. That is what the first build did
  on real data: a 99-round search reverted to a body retired 30 rounds
  earlier, which then ranked first twice, found no free place in its one
  breed step and was retired again without a child. The place of its own
  was added after that.
- The round count, the other bodies and their brains stay as they are.

Decided, and why:

- **Only a stopped search**, as Discard and Reset brain. A running search
  owns its bodies in its own thread.
- **New bodies come at the end of the round, not at once.** Children made
  at the moment of the revert would inherit X's old brain and each make up
  the missed generations themselves; made at the round's end they inherit
  the X that has caught up, and "new bodies appear when a round ends"
  stays true.
- **The button is in the body's own panel**, beside "Save as": clicking a
  body in the tree already puts its actions there. No right-click menu:
  the app has none anywhere else.
- **The word is "Revert"**, the owner's, and already used in the editor.

The pieces:

1. Contract (mine, done first): the rules above in `tobor_model::search`,
   `BodyVariant::removed` and `BodyVariant::restored`, the web types
   regenerated.
2. Engine and server (one agent): `Search::revert` and the changed retire
   and breed rules in `crates/train`; `POST
   /api/searches/{id}/bodies/{body}/revert` in the server, which reads the
   stopped search, brings a retired body back from its run's last
   checkpoint, deletes the removed bodies' runs and answers with the
   search as it now is; start-up must leave a search that opens whatever
   point a crash cut the revert at. Tests for each.
3. Web and mock (one agent): removed bodies left out everywhere, "Revert
   to this body" with its question in the body's panel, the mock server's
   own revert, tests.
4. Mine: review, the whole test suite, a browser check on a real server
   with a real search, this file and the README.

**Reset brain** needs nothing new: the Run panel in Lab and the buttons in
Play have "Reset brain", which on a robot with a search deletes the brain
and the search built on it after a question.

**Built.** `Search::revert` and the changed retire and breed steps in
`crates/train`; `SearchRegistry::revert` and the route in the server, with
`clear_removed` at start-up, which deletes a run only when its own
`run.json` names a removed body of that search; "Revert to this body" in
the body's panel in Lab, shown for a retired body and for a living one
with bodies made from it, disabled with its reason while the search runs
or is paused; the question names what is deleted; after it the tree, the
counts and step 3 ("next from body 6") follow; the mock server does the
same.

Checked: the Rust suite (510 passed, 1 ignored) and the web suite (432
passed), the mock in the browser, and a release server on a copy of real
data in the browser: a 3-round search reverted to a retired body with two
living bodies made from it (both gone with their runs, the body living
again, its child born at the next round's end); a 110-round search
reverted to a retired body when no place was free (it got its one child,
five living for a while); the refusals (409 running, 404 unknown search or
body, 400 a living body with nothing made from it); the server restarted
on the reverted data with every search and run as left.

Not checked or not done: no right-click menu; the mock's revert has no
unit tests, and the button no component test; on the server no test for a
revert in the middle of a round or for a retired body whose saved state is
missing (the engine tests cover both refusals); "Save as" does not wait
for a revert in progress; Play shows a search as the one robot and has no
revert.

### The robot picker in the top bar (December 2026)

The owner: "the robot selector and body search button row takes up a lot
of space. seems like these would fit in the top row".

The row under the top bar held only the robot picker, its pencil and, for
a robot without a search, "Body search". They now sit in the top bar
beside the name (`TopBarSlot`: the bar offers a place, the Train workspace
draws in it), and the 68 px row is gone: the arena and the family tree get
the height. In a narrow window the robot's name is what gives way; the
rest of the bar stays whole down to 800 px. Checked in the browser at
1440, 1000 and 800 px wide, in Play and Lab, with and without a search and
with another robot's search running (the widest bar).

Read as the picker's row. The Body search panel keeps its own header
(Train more, Pause, Stop, Discard): those act on the search and sit with
its status.


### Body search is a toggle (December 2026)

The owner: "I reset a brain and told it to train. it started training, but
the body search feature was disabled. shouldn't this just be a global
toggle, whether or not to continue evolving bodies, on by default?"

Yes. "Body search" was a button that began a separate thing, and it was
off while the brain trained, so training a new brain never tried a body
unless the user stopped it and asked. Now it is one switch for the whole
app, on by default, and it can be changed at any time:

- **On**: training tries changed bodies. "Train" on a robot without a
  brain starts a body search that makes the brain. "Train more" on a brain
  without a search starts a search from that brain (the search's settings
  are asked once, as before). A search goes on retiring and making bodies.
- **Off**: training changes no body. A robot without a search trains its
  one brain as before. A search goes on with the bodies it has: every
  round still trains and compares them, and none is retired or made.
  Nothing is deleted by turning it off; "Discard" stays the way to drop
  the changed bodies, and "Revert" the way to go back to one.
- **Changed while something trains**: a running search takes the new value
  from the end of the round in progress. Turned on while the robot on
  screen trains a brain without a search, the search's settings are asked
  and the search starts from that brain (training is stopped at its
  current generation first); cancelling puts the switch back.

Read as: one switch, not one per robot, and off keeps what has been made.
Both are the plain reading of "global" and "whether or not to continue".
If off should instead train the robot's own body only, that is "Discard"
today.

The pieces:

1. Contract (mine, done first): `BodySearchSummary::evolving` and
   `SearchInfo::evolving` (true unless said otherwise, also for a search
   saved before), `ClientMsg::SearchEvolve`, and "Keeping the bodies as
   they are" in the module documentation of `tobor_model::search`.
2. Engine and server (one agent): a round with `evolving` false stops
   after the comparison; the server records the value for a stopped search
   and hands it to a running one for the end of its round.
3. Web and mock (one agent): the switch in the top bar in place of the
   "Body search" button, remembered, on by default; Train and Train more
   follow it; step 3 above the family tree says when bodies are kept; the
   mock server does the same.
4. Mine: review, the test suites, a browser check on a real server, the
   README.

Not planned: a switch per robot; changing a search's other settings after
it has started; the changed copy owed to a body reverted to while the
switch is off (it is not made later).

**Built.** The switch is a pill in the top bar with a small knob, beside
the robot and its pencil, remembered in the browser (`tobor.bodySearch`),
on unless turned off. A click tells the search of the robot on screen and
the one training anywhere. "Train" and "Train more" follow it everywhere
through one function (`trainMoreStep` in `oneBrain.ts`); a brain that
tunes its body trains alone whatever the switch says, because no search
can start from it. Step 3 above the family tree reads "off: bodies stay
as they are" while a search is held. In the engine a held round stops
after the comparison; the server keeps the value in the search's record,
hands it to a running search before its round is finished, and writes it
for a stopped one at once.

Checked: the Rust suite (519 passed, 1 ignored) and the web suite (443
passed); the mock in the browser; a release server on a copy of real data
in the browser: searches saved before this open as changing their bodies;
a 99-round search held for three rounds (four bodies trained and compared
each round, none retired or made), then switched on in the middle of a
round, which ended with one body retired and one made; "Reset brain" then
"Train" on a robot starts with six bodies; the switch turned on while a
brain trained alone stopped it at its generation and started the search
from there, and cancelling the settings put the switch back; the value of
each search was the same after the server restarted. Of three full runs
of the Rust suite, two each lost one or two timing tests that have
nothing to do with searches (a 5-second wait and a 60 Hz frame count)
while the machine was busy; both pass alone and in the third run.

Not checked or not done: the switch and the dialog have no component
tests; the mock's held rounds were not run to their end (its rounds are
slow), only its switch; on the server, turning it on while running and a
paused search are covered by the browser check and the shared code path,
not by tests of their own; the switch is kept per browser, so a second
browser starts with it on and applies that at its next Train more.

### A brain's number, a body in Play, and settings that can change (December 2026)

Three notes from the owner on the build with the Body search switch:

1. "generation = brain, correct? seems like that should be the label. both
   bodies and brains are their own separate generations if I understand.
   brain within body."
2. "In Play, how do I select which body to show?"
3. "When training, I'd like to be able to change the initial parameters I
   set when starting training."

**1. The number names a brain.** Yes: generation N is the brain after N
steps of its training, and it belongs to one body. Bodies have their own
sequence (the rounds of the search, and who was made from whom). So
wherever a number names a saved brain the screen says "brain 323", not
"generation 323" or "gen 323": Play's picker, the arena's tag, the
timeline, the Run panel, the top bar, the tiles, the charts' tooltips, the
body in the tree. With a body it reads body, then brain: "Body 5 · brain
150". The word "generation" stays where it means a step of training as a
quantity ("50 generations per round", "attempts per generation"), and
there it says whose when a body is near ("each body's brain, 50
generations").

**2. A body picker in Play.** Today Play always shows the robot's own body
(body 0) and gives no way to see another; only the family tree in Lab
does. Play gets a body picker in its row of chips, before the brain: state,
body, brain, course. It lists the living bodies in rank order with their
picture, name, place and score, marks the best and the one in training,
and offers "follow training" (the body the search is on). Play and Lab
share the choice: the body on screen stays when the view is switched. The
New courses card and the brain picker then show that body's brain. Retired
bodies stay in Lab's tree.

**3. Settings can change after the start.** The form that started the
training opens again from a "Settings" button (Play beside Train more /
Pause, Lab in the Run panel and the Body search panel), filled with the
settings in force, in every state. Rules, in the contract
(`crates/model/src/protocol.rs`, "Changing the settings"):

- Everything can change except what the brain or its learner is: the seed,
  the brain's layers and clock, body tuning, the kind of learner, the
  learner's second network, and its two starting values (step size and
  nudge size, which adjust by themselves). Those are shown and locked,
  with the reason. Every setting of a body search can change.
- A brain without a search takes new settings from its next generation.
- A search takes them at the end of the round in progress, for all its
  bodies at once, so bodies always train the same generations with the
  same settings and the comparison stays honest. A round in progress keeps
  its length. The form says which round the change starts with.
- Nothing trained is reset. The difficulty level only moves as far as the
  new limits require. When terrain or time limits change, later test
  scores are on other courses than earlier ones, so each change is
  recorded (`RunDetail::config_changes`) and the charts mark it.

Pieces: the contract (`PUT /runs/{id}/config`,
`PUT /searches/{id}/config`, `validate_train_config_change`,
`BodySearchSummary::round_end`, `RunDetail::config_changes`); the engine
(`Trainer` and `Search` take new settings; the two optimisers take new
values); the server (the routes, the record, handing settings to what is
training); the web (labels, Play's body picker, the settings form in
change mode, chart marks) and the mock.

Not planned: changing the learner's step size or nudge size by hand
(they would need their present values shown first); keeping the history of
earlier settings; a different set of training settings per body.

**Built.** A saved brain's number reads "brain N" wherever it names one
(Play's chip, the arena's tag and timeline, the Run panel, the top bar, the
robot picker, the course tiles, the charts' hover, the bodies of the tree),
"Body 5 · brain 150" with a body. Play has a body chip before the brain
chip: the living bodies by rank with picture, name, place and score, the
best and the one in training marked, and "Follow training"; the choice is
the one Lab's tree makes. "Settings" opens the start form in a change mode
("Settings for Rover"): fixed settings are locked and say why, Apply is
off until something differs, and one line says when the change applies.
The charts draw a dashed line where settings changed and say so on hover.
In the engine `Trainer::set_config` and `Search::set_settings` take new
settings (`OpenAiEs::retune`, `Curriculum::set_limits`); a search keeps
them waiting until its round ends when a body has trained in the round.
The server keeps the newest settings asked for in the run's or the
search's record and hands them to what is training between generations.

Three faults were found while checking, and fixed:

- A run's creation time was stored with every digit of the clock. JSON
  does not read such a number back exactly, so a record that start-up
  read and wrote again could differ in its last digit (one server test
  failed about one whole-suite run in three). Times are whole
  milliseconds now.
- The page read a run again only on an update that "changes nothing",
  which is never the case while the run trains. A change made during
  training, or taken by a search's bodies at the end of their round, was
  on the charts only after a reload. A run's summary now counts its
  changes (`RunSummary::settings_changes`), and the page reads the run
  again when the count differs.
- With the body chip added, Play's chips ran off the arena in a narrow
  window. They take a second line now.

Checked: the Rust suite (547 passed, 1 ignored; the server's tests ten
more times over, in which only the two known timing tests, a 5-second
wait and a 60 Hz frame count, each failed once while the machine was
busy); the web suite (461 passed), the type check and the
build; the mock in the browser (both routes, the three refusals, the body
list, the shared choice, a search changed between rounds and in the
middle of one). A release server on a copy of real data in the browser:
searches and runs saved before this open with `round_end` set and no
changes recorded; a stopped brain's change is saved at once and recorded
at its generation; a brain changed while it trained took the settings at
its next generation, and the chart marked it without a reload; a search
changed in the middle of a round kept that round's length and started the
next with the new one; a change of training settings made from outside
the page reached all four living bodies at the end of the round, and the
body on screen showed the mark without a reload; the settings, the marks
and the round's end were the same after the server restarted; Play's body
list on a search of 66 bodies, and the choice kept between Play and Lab;
Play and the settings form at 820 px; no errors in the server's log or,
after a reload, in the console.

Not checked or not done: the settings form, the body chip and the chart
marks have no component tests (their rules are tested as functions). The
mock checks settings only roughly and applies a brain's change at once.
Races (a change that crosses a stop, a discard or a revert) and a crash
between writing the record and the checkpoint are handled in the code and
not tested. Reinforcement under a search is covered by the browser check
and the shared code, not by a test of its own. A revived body takes the
settings in force, not ones still waiting. Bodies made after a change
carry no mark. More "bodies at once" that apply at once are filled at the
next replace step. Waiting settings that are refused at the round's end
(a practice course deleted meanwhile) keep waiting and are logged. A
second window learns of settings that were asked for but have not taken
hold yet only when an update happens to change nothing else.

### Training in the top row, Play only plays (December 2026)

Four notes from the owner on that build:

1. "is there a reason training status is shown on the arena view? I feel
   like start/pause training and status should be in the top row. the
   arena just selects which robot we're watching."
2. "'reset brain' and train more shouldn't be in Play. there I'm just
   selecting a robot to play and showing it on a simplified UI."
3. "the 'new courses' graph isn't really necessary in play, maybe there
   should be a details palette if I want to see it"
4. "likewise for settings, I think the right panel can go away on Play"

There was no reason: the state chip and the buttons were left on the
arena from when Play was "the arena and the next step", and Lab has its
own copies in two panels. The rule now:

- **The top row is the robot and its training.** After the robot and its
  pencil comes one training group, the same in both views: "Train" for a
  robot without a brain, "Train more" for one with a brain, and while it
  trains the state with Pause and Stop ("Training · brain 1542", for a
  search "round 11 · body 4 of 6"). Nothing is shown for "not training":
  the button says it. When another robot is the one training, the group
  says which and a click goes to it, as the top bar did before. An error
  from a button is shown there too.
- **The arena is what is being watched.** Its chips are body, brain and
  course, with the playback bar and "Follow training". No state chip.
- **Play only plays.** Its right column is gone and the arena has the
  whole width. A "Details" chip opens a small palette over the arena's
  corner with the New courses numbers; it is closed until asked for, and
  the choice is remembered. The random terrain's own controls sit in the
  same corner while random terrain is the course, since they choose what
  is watched. A robot without a brain stands still under "No brain yet".
- **Lab keeps the rest.** Settings and Reset brain are in the Run panel;
  for a robot with a search both are in the Body search panel, beside
  Discard, once. The panels lose their own Train more, Pause and Stop.
  "Stop after N more rounds" stays as a field of the Body search panel,
  and the top row's "Train more" uses it.

Web only: no change to the contract, the engine or the server.

Not planned: a top row that differs between Play and Lab; training
controls for a robot other than the one on screen, beyond going to it.

**Built.** As above, in the web front end only. What the top row's group
shows is one function of the robot's state, with its own tests (no brain,
a stopped brain, a brain or a search that trains or is paused, another
robot training, an error), drawn by one component. While it trains the
group reads "Training · brain 23" or, for a search, "round 11 · body 4 of
6", with Pause and Stop; paused, "Paused · round 11" with Resume and
Stop. Another robot's training is a dashed pill ("Rover · round 11") that
goes to it. Below 1200 px the state is shortened and the buttons are
icons; below 900 px the other robot is a dot. Play's "Details" choice is
kept in the browser. "Stop after N more rounds" is shown only while the
search is stopped.

Changed after checking the first build:

- Reset brain had no place left for a robot with a body search: it was
  offered only with the starting design on screen, and only Play showed
  it. It is beside Discard now, whenever the search is stopped.
- The end-of-attempt card lost its centring while it faded in, and for
  that moment sat under an open Details palette in a narrow window. It
  fades in where it stands, and below 900 px it stands under the chips.
- One web test loaded the whole settings form to reach one function and
  now and then ran past its five seconds on a busy machine. The function
  moved to the module of plain functions.
- The help card says where Train is and what Play and Lab hold.

Checked: the web suite (485 passed), the type check and the build. On a
release server with a fresh body search, in the browser at 1440 px:
"Train more" starts the search and the group shows the round and the
body; Pause, Resume and Stop; a robot without a brain shows "Train",
which opens the settings form and then trains; another robot's training
shown as a pill, and the click that goes to it; "stop after 1 more
rounds" stopped the search after one round; Play with only its chips and
the playback bar; Details closed at first, opened and closed by its chip,
and still open after a reload; the random terrain's controls above the
palette; "No brain yet" with no button; Lab's Run panel with Settings
and, when stopped, Reset brain; the Body search panel with Settings,
Discard and Reset brain; the end card centred while it fades in. At
800 px: the top row fits, with icon buttons and the dot, and the end
card stands clear of the palette.

Not checked or not done: an error in the top row was not seen in the
browser (its rule is tested as a function); Reset brain was not pressed
from its new place (the button and what it does are unchanged); the
group, the palette and the panels have no component tests; of the widths
only 1440 and 800 px were tried. Lab's Body search panel no longer shows
the round while it runs (the top row does).

### "Evolution" names the whole of it (December 2026)

A note from the owner on that build: "the text when I hover over pause
says it will pause the body search, but this seems to also pause
training. how about if we have a blanket term for body search + brain
training: evolution. Body search is optional as part of evolution. this
is how the app already works, just trying to improve the presentation in
the UI."

The words now:

- **Evolution** is what runs for a robot that has several bodies: rounds
  in which every body's brain trains and all are compared, and in which,
  with Body search on, weaker bodies are replaced by changed copies.
  Pause, Resume, Stop and Train more act on it, so their texts name it
  ("Pause evolution: the brains stop training and no body changes"), as
  do the state in the top row ("Evolution is at round 11 · body 4 of
  6"), another robot's pill ("Rover's evolution is at round 11"), what
  Train more would stop first ("Dog's evolution"), the loading and error
  texts, and Lab's panel, whose title is "Evolution".
- **Body search** is the optional part: the switch in the top bar, the
  form that sets it up, the changed bodies it made (Discard, the Reset
  brain question, the mark in the robot picker, Revert).
- **Training** is what a brain does. A robot with one body and no search
  still says "Training · brain 23".

The word was taken: the earlier learner (a population of variations of
the brain, used by brains trained before step by step) was called
"evolution" on its tag and in status lines. It reads "variations" now
("Trained by variations · 120 generations"). The code, the contract and
the command line keep their names for it.

Checked: the web suite (485 passed, with the new texts asserted), the
type check and the build; in the browser on a release server with a body
search running, the texts on Pause, Stop and the state, and Lab's panel
with Body search off ("3 Replace · off: bodies stay as they are").

Not done: the buttons still read Train and Train more; the server's and
the mock's error messages and the routes (`/api/searches`) still say
"body search" for the whole; the command line's learner is still named
`evolution`.

### Train stays put, courses have roles, fewer words (December 2026)

Four notes from the owner on that build:

1. "Change 'train more' to just 'train'. And that button should remain as
   play/pause, not jump somewhere else. Stop and the other data can appear
   next to it when running."
2. "Evolution setting should offer clearer distinction between training
   courses and test courses. For saved courses, I feel like the UI should
   allow us to choose whether they're used for training, testing, or
   neither. And are they the only courses that are used for testing?
   nothing generated?"
3. "Too wordy. 'The bodies' should be 'Bodies'. 'What it practices on'
   should be 'Training Courses' and 'Test Courses'. Do a sweep for other AI
   language nonsense. I think 'new courses over training' should be
   'courses completed in training'?"
4. "Details in Play should have more stuff about the current robot. What
   from Lab would make sense to show here?"

The answer to the question in 2: no. Every evaluation tests the brain on
32 generated courses with fixed seeds that it never trains on (the app
called them "new courses"), on every saved course it does not train on,
and, for reference, on the saved courses it does train on. The form said
none of this, and a saved course could not be left out of both.

**1. The Train button.** One button in one place, right after the robot
and its pencil: "Train" while nothing runs or it is paused, "Pause" while
it runs. It never moves and keeps its width. Stop, the state ("round 11 ·
body 4 of 6"), another robot's pill and an error all come after it. The
label is "Train" for a robot with or without a brain; "Train more" and
"Resume" are gone.

**2. Courses have roles.** The contract gets
`TrainConfig::test_courses: Option<Vec<String>>`: `None`, as every
existing run reads, tests every saved course that is not trained on;
`Some(ids)` tests only those, and a saved course in neither list is used
for nothing. It is not a fixed setting. The generated test courses are
always tested. The form has two sections, "Training courses" (generated
terrain and its settings) and "Test courses" (a line saying what the
generated test is, with the tries per course and how often it runs), and
one list of the saved courses with a three-way choice each: Training,
Test, Neither. A new run starts each saved course where the course's own
default puts it, Training or Test, as before; a course saved later is
Neither until chosen, for a run whose list is named.

**3. Words.** One word per thing, and the ordinary one:

- "training" and "training courses", never "practise" or "practice".
- "test courses" for what the brain is tested on, never "new courses",
  "new terrain" or "held out". The chart "New courses over training" is
  "Test courses completed"; "Practice courses" is "Training courses";
  "Saved courses not practised on" is "Saved test courses".
- A heading or a label is a short noun phrase: "Bodies", not "The
  bodies"; "Training courses", not "What it practises on". No clause
  that begins with what, how or which; no possessive paraphrase.
- No sentence where a label and a number do the job, and no sentence
  that says its label again. A tooltip says one fact, shortly.
- The engineer's terms stay: generation, round, brain N, standard test.

A sweep of every visible text applies this, and reports what it changed.

**4. Details in Play.** The palette is about the robot on screen, in four
short groups: Body (parts, hinges, sensors, mass, size; for a changed
body, what changed and its rank in the last round), Brain (its number,
the training time, the standard test), Test courses (the split it has
now) and This attempt (the result with the posture, feet and motor
notes). Charts, tables, the brain's activity and the training signals
stay in Lab.

Not planned: renaming the routes or the fields (`practice_courses`
stays the field's name); a role stored on the course itself beyond the
default it already has.

**Built** (12 December 2026)

- The top row's main button is the group's first element at one width
  (128 px; a 36 px icon below 1200 px): "Train" when stopped or paused,
  "Pause" while it trains. Stop, the state, another robot's pill and an
  error follow it. `trainingGroupModel.ts` returns the parts in the
  order they are drawn.
- `TrainConfig::test_courses` in the contract, the trainer
  (`held_out_courses`) and the mock server. The form (`NewRunForm.tsx`,
  `CourseRoles.tsx`, `configForm.ts`) has "Training courses", "Test
  courses" ("32 generated · fixed seeds · never trained on", tries per
  course, test every N generations), "Saved courses" (one row per
  course, radio columns Training, Test, Neither with their counts) and
  "Bodies". It sends `test_courses: null` while no course is Neither.
  Lab's "Saved test courses" lists only the courses tested now.
- Play's Details: Body (name, change, place in the last round, parts,
  hinges, sensors, mass, size), Brain (generations, training time,
  standard test), Test courses, and This attempt once it has ended
  (`playDetails.ts`). It scrolls inside itself in a short arena.
- The sweep. Titles and labels: "Test courses completed", "Training
  courses", "Saved test courses", "Goal reached", "allowed changes",
  "sim time / s", "Training course by default"; the evaluation table's
  rows "trained difficulty", "every difficulty", "saved test", "saved
  training"; the chart series "Training courses", "Test courses · …",
  "Saved test courses"; a robot's status "87% on test courses". About
  sixty tooltips shortened, among them every one that began with How,
  What or Which.

**Changed after checking**

- Details' Brain group first read "brain 680" beside a chip reading
  "brain 676 newest" (the training's generation against the saved brain
  on screen). The row is now "generations", a quantity of training.

**Checked**

- `cargo test -p tobor-model` (91), `-p tobor-train` (115), the server's
  settings and one-training tests (14); the release server builds.
- Web: type check clean, 517 tests in 46 files pass, build succeeds. One
  full run made while the machine was overloaded failed the 13 tests of
  `state/view.test.ts`; that file passed alone and the full run passed
  when repeated.
- In the browser, on a release server with scratch data, at 1440 px: the
  main button keeps its left edge and width through Train, Pause, Train
  (paused) and stopped, with another robot's pill after it; setting a
  saved course to Neither and pressing Apply stored `test_courses` on
  the search, and from the next round every body's evaluation tested
  only the two named courses; Lab's "Saved test courses" then listed
  those two; Details showed all four groups and stayed clear of the end
  card. At 1100 and 800 px the top row fits; at 800 × 700 the palette
  scrolls inside itself.

**Not checked**

- Keyboard use and a screen reader on the Training / Test / Neither
  list (it is native radio buttons in a labelled group).
- A run with more than a handful of saved courses in that list.
- The error pill in the top row, in the browser.
- The mock server's handling of `test_courses`, beyond its unit tests.
- Server and command-line messages, which still say "practice".

### A training section in the top row, and buttons that answer at once (December 2026)

One note from the owner on that build:

"where did the training settings, brain reset, and family tree go? also,
seems like these should be accessible in the top row, might be good to
have a training section up there. also there's a very long delay after
clicking start or stop training and any response."

**Where they went.** Since "Training in the top row, Play only plays" all
three are in Lab only: Settings and Reset brain in the header of the
Evolution panel (the Run panel for a robot without a body search), and
the family tree is the Evolution panel itself. Nothing in the top row or
in Play points at them.

**The delay, measured** (a release server on a copy of the owner's data,
on a machine that other programs keep busy; times from the click):

| Click | Nothing on screen for | Where the time goes |
| --- | --- | --- |
| Stop, a body search of 6 bodies | 0.4 s to 6.5 s | The worker only reads Stop between generations. A generation is abandoned at once, but the evaluation after it (32 test courses and more, several tries each, then the standard test) and the comparison at a round's end are run to their end first: 1.5 s and 5.5 s of two stops. Then a body checkpoint and `state.json` (1.9 MB) are written: 0.5 s to 1 s. |
| Train, the same search | 0.2 s to 3.1 s | Reading `state.json`: 0.17 s to 0.55 s. Rebuilding the six trainers: 6 ms when the thread pool is free, 2.5 s when it is not, because each builds its 32 test courses on the shared pool and waits behind the replays the page asked for when the training stopped. |
| Train, a brain of 12,000 generations | 0.4 s to 5.2 s | Its 6 MB history is read and parsed twice (0.26 s to 1.5 s) and its 1,100 checkpoints are listed (up to 0.28 s). |
| Pause | as Stop | The same wait for an evaluation. |

Small trainings answer in 0.1 s to 0.6 s. In every case the page shows
nothing until the server reports the new state: the button's "Starting…"
is set and cleared in the same instant for a search, and exists only as a
label that narrow windows do not show.

**1. The training section.** The top row's training group becomes one
outlined section, the same in Play and Lab. Every control in it is always
there and always in the same place; one that cannot act is disabled and
its tooltip says why. In this order:

- **Train / Pause**: the main button, as now.
- **Stop**: disabled while the robot does not train.
- **Body search**: the switch, moved into the section, unchanged.
- **Settings**: the dialog that changes how the robot trains from here
  on; for a robot with no brain, the dialog Train opens.
- **Reset brain**: asks first, as now. Disabled with no brain, and while
  the robot trains.
- **Family tree**: goes to Lab's Evolution panel, opened and scrolled
  into view. Disabled for a robot without a body search.

After them, as now and only when they apply: the state, another robot's
pill, an error. They are text, not controls, so nothing a hand aims at
moves when they come and go. Wide windows label every button; narrower
ones drop the labels of Settings, Reset brain and Family tree first, then
of Train and Stop, then show the state as its dot alone. It fits in one
row at 800 px. Lab's panels lose their own Settings and Reset brain: each
control is in one place. "Stop after N more rounds" and Discard stay with
the Evolution panel, which they belong to.

**2. A button answers at once.** A click on Train, Pause or Stop marks
the robot as waiting, before anything is sent: the clicked button shows a
spinner in place of its icon, Train/Pause and Stop are both disabled, and
the state reads "Starting…", "Pausing…" or "Stopping…". Labels and widths
do not change. It ends when the robot's training state changes, when the
server answers with an error (shown as now), or after 30 s without either
(an error says so). The waiting state is kept per robot outside the
component, so Play, Lab and a change of view agree.

**3. A stop that does not wait for a test.** In `tobor-train`,
`Trainer::evaluate` and `Trainer::validation_score` get forms that take
the cancel flag a step already takes and return nothing, with the trainer
unchanged, when it is set; `Search::finish_round` gets one that returns
before it changes anything when its comparison is cancelled. The server's
two workers use them. An evaluation that was cancelled is owed, not lost:
the run's record on disk (the server's own `RunMeta`, not the contract)
notes the generation of its last evaluation, and a worker that finds one
due and missing for the generation it is at runs it before the next step,
after Train as after a pause. Evaluations draw nothing from training and
have fixed seeds, so the late one equals the one that was cancelled. A
cancelled comparison is simply made again. Records without the note are
read as "nothing owed".

**4. A start that does not wait.** A trainer builds its 32 test courses
without the shared thread pool, so a start never queues behind replays.
Resuming a brain reads its history once.

**Not changed.** The writes at a stop (a checkpoint and the state, synced
to disk) stay: Train must find them complete. They are the half second
that "Stopping…" now covers.

Built by two agents in their own worktrees, the server (3 and 4) and the
page (1 and 2); the measurements above are repeated on the result.

**Built** (12 December 2026).

- The page: the section and its six fixed controls
  (`trainingGroupModel.ts`, `TrainingGroup.tsx`, `look.css`); the waiting
  state per robot (`trainingWait.ts`, its rules `waitFor` and `waitEnd` in
  the model); Settings and Reset brain gone from Lab's panels; gear and
  tree icons; the help card's line.
- The server: `Trainer::evaluate_until`, `Trainer::validation_score_until`
  and `Search::finish_round_until`; `RunMeta::last_eval` and
  `RunMeta::eval_owed` in the server's run record; both workers; the test
  courses of a trainer built without the thread pool; one read of the
  history at a resume (`RunDir::truncate_history_split`).

**Changed after checking.**

- The first server version made an owed evaluation only when its body was
  stepped again. A body whose last evaluation of the round was given up is
  not stepped again that round, so it would have come a round late, or
  never for a body retired at the round's end; with an evaluation every 10
  generations that is one of a body's few evaluations per round. The
  search worker now keeps the bodies that owe one (found from their
  records when it starts, added to when one is given up) and makes them
  before the next body trains and before the comparison.
- A new run's first evaluation cannot be given up: the rule "the last
  evaluation is older than this generation" cannot say that one is owed.
  A Stop in the first moment of a new run still waits for it.
- The note of the last evaluation is cut back wherever a history is cut
  back, so one that was rolled away cannot hide one that is owed.
- Settings, Reset brain and Family tree keep their labels down to 1520 px,
  not 1600, so a window of 1536 px shows them beside the full state.

**Checked.**

- `cargo test -p tobor-model -p tobor-train -p tobor-server`: 91, 117 and
  75 pass. In one full run the old test
  `cancel_mid_generation_leaves_state_untouched` failed its own time limit
  ("cancel was not prompt", 2 s) on the busy machine; its file passed
  33 of 33 when run again.
- The page: type check clean, 538 tests in 47 files, build.
- The measurements again, the new release server on a fresh copy of the
  same data, the machine as busy as before:

  | Click | Before | Now | First sign on screen |
  | --- | --- | --- | --- |
  | Stop, the search of 6 bodies (7 stops) | 0.4 s to 6.5 s | 0.08 s to 1.1 s | 1 ms to 40 ms |
  | Train, the same search (7 starts) | 0.2 s to 3.1 s | 0.05 s to 0.34 s | 2 ms to 19 ms |
  | Train, the brain of 11,000 generations (3 starts) | 0.4 s to 5.2 s | 0.44 s to 1.9 s | 1 ms to 2 ms |
  | Stop, that brain (2 stops) | 0.04 s to 1.2 s | about 20 ms | 2 ms |
  | Pause, that brain (once) | not measured | 8 ms | 2 ms |
  | Train on one robot while another trains (once) | not measured | 81 ms | 3 ms |

  The 1.9 s was a Train 0.8 s after a Stop. After these stops and starts
  the body that trained had gone from generation 400 to 423 with
  evaluations at 410 and 420, and the brain from about 11,350 to 11,426
  with one at every tenth generation: none missing, none twice.
- The six controls had the same left edges before, during and after a
  training. One row with nothing cut off at 1700, 1536, 1440, 1100 and
  800 px; at 800 px the state is its dot and the robot's name gives way.
- Family tree from Play shows Lab with the Evolution panel at the top and
  the keyboard focus on it. Settings opens the change form, and for a
  robot with no brain the form Train opens. Reset brain asks first; with
  no brain it is disabled and a real pointer over it shows "No brain
  yet". Lab's Evolution panel has "stop after N more rounds" and Discard
  only.
- The README's two pictures are taken again from this build.

**Not checked.**

- A real Stop racing an evaluation in a test: the tests build the state a
  given-up evaluation leaves by editing the files. In the browser runs I
  cannot say which stops landed on an evaluation.
- "No answer from the server." after 30 s, and a server error ending a
  wait: unit tests only.
- Settings that take hold at a round's end, against an evaluation made
  late in that round.
- The section with a keyboard alone or a screen reader.
- The pictures on the repository's page.

### One button for Train and Pause; a switch that says why not (December 2026)

Two notes from the owner on the training section:

- "what's difference between stop and pause training? doesn't seem like we
  need stop"
- A screenshot of Dog with Body search on, "Training · brain 317", and
  Family tree greyed: "body search is on, but no family tree after that
  many generations?"

**Pause and Stop, as they were.** Pause kept the training loaded in the
server's memory and wrote nothing; Stop wrote the exact state and unloaded
it. Both carry on exactly. While paused, Reset brain, Discard and "Revert
to this body" stayed locked, and what trained since the last saved brain
was lost if the server died. Stop used to take up to 6.5 s, which made
Pause the quick one; since the last section it takes 0.02 s to 1.1 s. Pause
buys nothing any more.

**Dog.** Its brain was started on 9 December with the older setting that
tunes the body's proportions (`TrainConfig::body`). A body search cannot
start from such a brain (the server refuses it), so Train, with the switch
on, carried on the brain and said nothing. The form no longer offers that
setting, so only older brains are like this.

1. **One button.** The main button is Train, and Pause while it trains.
   Pause does what Stop did: the server saves the exact state and unloads
   the training (`TrainStop`, `SearchStop`). The Stop button goes. The page
   no longer sends a pause. A training found paused (another page of an
   older build) shows "Paused" and Train carries it on, as before.
2. **Words.** Where the page told the user to stop something first, it says
   pause: "Pause training first" on Reset brain, "Pause evolution first" on
   "Revert to this body", "Pauses Rover's brain first" on Train. "Stop after
   N more rounds" keeps its name: there the training stops by itself.
3. **The room Stop took** goes to the labels: Settings, Reset brain and
   Family tree keep theirs down to a narrower window. The breakpoints are
   measured again (see below).
4. **The switch says why not.** For a robot whose brain cannot take a body
   search, the Body search switch is shown off and greyed on that robot,
   and its tooltip says why and what to do (reset the brain). The switch
   itself is one for all robots and is not changed by this. Family tree
   says the same in place of "No body search yet".

**Not changed.** The server and the contract: `TrainPause`, `TrainUnpause`,
`SearchPause` and `SearchUnpause` stay, unused by the page.

**Built** (13 December 2026). `trainingGroupModel.ts` (five controls, two
waits: "Starting…" and "Pausing…"), `TrainingGroup.tsx`,
`useTrainingControls` in `TrainPanels.tsx` (Pause sends the stop),
`noSearchWhy` in `oneBrain.ts`, the switch in `TrainWorkspace.tsx`, the
words in `searchModel.ts` and `NewRunForm.tsx`, `look.css`.

**Changed after checking.**

- Settings, Reset brain and Family tree keep their labels down to 1440 px
  (before: 1520). At 1440 px with "round 9 · body 4 of 6" 12 px are left.
- Reset brain on a training held paused in memory says "Train and pause it
  once first": it is not saved yet, and "Pause training first" would be
  wrong there.

**Checked.**

- 539 tests in 47 files, type check, build.
- In the browser, the release server on a fresh copy of the owner's data:

  | | Train | Pause | After the pause |
  | --- | --- | --- | --- |
  | Dog, a brain alone | 17 ms | 13 ms | stopped, saved at generation 1484, Reset brain usable |
  | Hopper, a search of 6 bodies | 23 ms | 27 ms | stopped; "stop after" and Discard back in the Evolution panel |
  | Rover, while Hopper's search trained | 121 ms | 28 ms | Hopper saved and unloaded first; Rover saved at 11333 |

  "Starting…" and "Pausing…" showed 2 ms to 4 ms after each click.
- A training paused the old way (a pause sent over the websocket) reads
  "Paused · brain 11334"; Train carried it on in 8 ms, and Pause then saved
  it at 11335.
- Dog with the switch on: the switch is off and greyed, a real pointer over
  it shows the reason, Family tree is greyed, Train trains the brain.
- "Body search for Rover" while Hopper trained says "Hopper's evolution is
  running; one robot trains at a time." and offers "Pause it and start this
  one".
- One row, nothing cut off, at 1700, 1440, 1439, 1200, 1100 and 800 px;
  labels at 1440 px and wider; the controls at the same places at 1440 px
  and 1700 px.
- The README's two pictures are taken again.

**Not checked.**

- Train's tooltip "Pauses … first" and Family tree's "No body search with
  this brain" in the browser: the texts are in the code and, for the
  second, in a test.
- 1440 px with a longer state ("round 11 of 20 · comparing") or a long
  robot name: the name is what gives way, not seen here.
- The section with a keyboard alone or a screen reader.

### No Family tree button, no steps; the arena says what it follows (December 2026)

Three notes from the owner:

- "the family tree button just opens the evolution panel? in that case we
  don't need the button."
- "the arena should track the current body just like it tracks the latest
  brain (when done showing a given generation, if a new body is training,
  move to that body)."
- "the 1 2 3 steps listed in evolution are cryptic. that's just explanatory
  text, right?"

**The button.** Yes: Family tree switched to Lab and opened the Evolution
panel. It goes. The training section is Train / Pause, the Body search
switch, Settings, Reset brain, then the state.

**The steps.** Yes: "1 Train › 2 Compare › 3 Replace" explained a round.
Two things in the strip were live: the step lit, and "body 3 of 6"; the top
row's state says both ("round 2 · body 3 of 6", "comparing"). The strip
goes. Its count and its switch move to the panel's header: "6 bodies · 3
retired" and "show retired". What a round does stays in the "i" beside
"Evolution".

**Following.** The rule asked for was already there: with Live on, when the
attempt on screen ends the arena moves to the body in training. Measured
before any change, on a copy of the owner's data with a new search for Dog:
the arena went Body 1, 2, 3, 4 in Play, each at the end of an attempt, and
the same in Lab. What made it look stuck:

1. **An untrained robot's attempt is long.** Dog's first one runs to the
   time limit, 101.8 s; the search trained three bodies meanwhile. Not
   changed: the attempt plays to its end, and skip goes to the body in
   training at once.
2. **A body chosen by hand is held, and Play did not say so.** The body
   chip now reads like the brain chip: a green dot while it follows
   ("Body 2 training" on the body in training), a pause mark and "held" in
   yellow for a body chosen by hand. Its tooltip says where training is
   ("Holding Dog; training is at Body 3").
3. **A brain chosen by hand did not hold its body.** The brain chip said
   "held", and at the end of the attempt the arena went to the next body
   all the same. Now a held brain keeps the arena where it is; both chips
   say "held". "Follow training", Live and skip let it go.
4. **A search could open not following.** If the search reported (it
   entered a body) while its family tree was still being fetched, the
   second request was taken for a refresh and the search opened on its
   best body, Live off. The first tree of a selected search now opens it,
   whichever request brings it: on the body in training, Live on.

**Built** (13 December 2026). `trainingGroupModel.ts` and
`TrainingGroup.tsx` (four controls), `SearchPanels.tsx` (the header; no
`RoundSteps`), `bodiesText` and `bodyChipState` in `searchModel.ts`,
`BodyChip` in `TrainViews.tsx`, `nextDue` in `arenaStore.ts`, `loadDetail`
in `searchStore.ts`, `styles.css`, `views.css`, `look.css`.

**Changed after checking.**

- A held brain was first made to turn the search's Live off. Then
  "Newest" on the brain chip freed the brain and left the body held, two
  steps to get back. Now the arena itself does not move on while a brain is
  held, the search's Live is left alone, and one click on "Follow training"
  frees both.
- The arena in Lab is 34 px taller (the strip's height): 406 px at
  1440 × 900, the page still one screen.
- Settings and Reset brain keep their labels down to 1320 px (before:
  1440). At 1320 px with "round 7 · body 1 of 6", 75 px are left.

**Checked.**

- 541 tests in 47 files, type check, build. The two tests for points 3 and
  4 fail on the code before.
- In the browser, the release server on a copy of the owner's data, Dog's
  search of 6 bodies running:
  - Play follows: Dog, Body 1, Body 3, Body 5, each when the attempt ended.
    The chip says "training" only on the body in training.
  - Dog chosen by hand: "Dog held", yellow, still there after the search
    went on to its next body. "Follow training" went to the body in
    training.
  - Brain 150 of Body 6 chosen on the timeline: "Body 6 held", "brain 150
    held", still there 40 s later with training at Body 7. "Follow
    training" freed both; Live in Lab did the same.
  - The page reloaded while the search ran: opened on the body in
    training, following.
  - Lab: "6 bodies · 4 retired"; "show retired" drew Rover's 11 retired
    bodies (17 in the tree, 9 without); no page scroll at 1440 × 900.
  - The top row at 1440, 1320, 1319 and 1200 px: one row, labels at
    1320 px and wider.
- The README's two pictures are taken again.

**Not checked.**

- Point 4 in the browser: the slow request is made in a test, not seen on
  the page.
- The body chip with a long body name and "training" in a narrow window.
- The Evolution header in a narrow Lab column, where the count, "show
  retired", "stop after" and Discard share one row.
- A keyboard alone, or a screen reader.
