# How Tobor works

The technical picture: what the parts are, the rules they keep, and where in
the code the exact version of each rule is written. How to use Tobor is in the
[README](../README.md). What was measured, and what was tried and dropped, is
in [measurements.md](measurements.md).

## Architecture

```
 browser (web/)                         Rust backend (crates/)
 ┌───────────────────────┐   REST    ┌──────────────────────────────────┐
 │ robot editor          │◄────────► │ server  axum, library, runs      │
 │ course editor         │   /ws     │   ├─ train   learners, search    │
 │ arena, charts,        │◄────────► │   │    ├─ sim ── physics         │
 │   family tree,        │  JSON +   │   │    ├─ brain                  │
 │   brain view          │  binary   │   │    ├─ morph                  │
 └───────────────────────┘           │   │    └─ terrain                │
                                     │   └─ model   specs + protocol    │
                                     └──────────────────────────────────┘
```

The browser edits and shows. All simulation and learning run in the server,
one physics world per robot, spread over all processor cores.

| Crate | Owns |
|---|---|
| `crates/model` | Every shared type: robot, course, brain, training settings, stats, wire protocol, validation, the layout of a brain's inputs and outputs. **The contract.** The TypeScript types in `web/src/protocol/` are generated from it. |
| `crates/physics` | The physics engine: one jointed robot, static ground, moving course parts. No allocation per step. |
| `crates/sim` | World construction, motors, sensors, stepping an episode and ending it. Knows nothing about scores or learning. Runs on `tobor-physics`, or on Rapier2D as a cross-check (`--features backend-rapier`; no moving course parts there). |
| `crates/terrain` | The course generator: seed, difficulty, scale and kinds of terrain in, a course out. Pure and deterministic. |
| `crates/brain` | The neural network over a flat vector of numbers, and the optimisers. No physics. |
| `crates/morph` | Changed bodies: tuning proportions and changing structure, inside budgets. |
| `crates/train` | Attempts in parallel, scores, curriculum, evaluation, checkpoints, replays, the body search, the command line. |
| `crates/server` | HTTP and WebSocket, the library on disk (`data/`), the life of runs and searches, the test drive, the built web page. |
| `web` | React, TypeScript, Canvas 2D. |

`presets/` holds the starter robots and courses. `data/` holds the user's
library and trained brains and is not in git.

Ports: the server listens on 127.0.0.1:7717 (`tobor_model::DEFAULT_PORT`), the
web dev server on 7718, the fake backend on 7727.

## Simulation

Units are metres, kilograms, seconds and radians. +y is up, gravity is -9.81.

**Robot** (`RobotSpec`)

- *Parts* are capsules (bones) and circles (wheels), drawn in a rest pose. One
  part is the **core**, the reference for progress, tilt and the camera. A part
  can be **fragile**: if it touches the ground, the attempt ends as a fall.
- *Joints* are hinges between two parts, with optional angle limits (0 is the
  rest pose). A motor is `passive` (spring and damper), `servo` (the brain sets
  a target angle; an output of 0 holds the rest pose, so an untrained brain
  stands as designed) or `spin` (the brain sets a speed, for wheels). Commands
  pass through a 50 ms lag (`tobor_sim::MOTOR_RESPONSE_SECS`). Without it,
  learning finds that flipping a joint at full force every tick lets a robot
  buzz along the ground.
- *Sensors* are rangefinders and contact sensors that the user places. Always
  there: tilt and velocity of the core, direction to the goal, angle and speed
  of every joint, and a rhythmic clock.
- Parts collide with the ground and with moving course parts, never with each
  other.

**Brain inputs and outputs** are defined once, in `tobor_model::io_layout`, for
the simulator, the trainer and the brain view. Every input is bounded by
construction, roughly to [-1, 1]. None of them is an absolute position, which
is what makes it possible to cope with new ground.

**Course** (`CourseSpec`): static lines, moving parts, a start and a goal.

- The robot starts with the bottom of its bounding box just above `start`.
- **Reached**: any part comes within `goal_radius` of the goal.
- **Progress** is 1 - (closest distance from core to goal) / (distance from
  start to goal). This assumes a fairly direct course.
- If the goal is left of the start, the simulator mirrors the course, so a
  brain only ever learns one direction. The renderer flips it back.

**Episodes** end when the goal is reached, a fragile part touches the ground,
the robot leaves the course, it makes no progress for a few seconds, or time
is up.

**Determinism.** An attempt is a pure function of robot, course, brain and
seed, bit for bit, whatever else runs at the same time. A replay therefore
shows exactly what was scored. This holds for one build on one kind of
processor: the workspace compiles with `target-cpu=native`, so another machine
can give slightly different results. A course without moving parts must behave bit
for bit as if they did not exist.

### Moving course parts

`MovingPart` in `crates/model/src/course.rs`. A bar, a ball or a box, drawn
where it is when an attempt starts, with one of four motions:

- *slide*: travels to a second position and back. Nothing can push it.
- *turn*: turns steadily about a pivot. Nothing can push it.
- *hinge*: swings about a pivot under gravity and load (a seesaw).
- *loose*: lies where it was put and can be pushed, rolled and stood on.

Robots touch, sense and fall over them as they do with the ground. A part that
presses a body against something pushes with at most twice the weight of the
lightest body in between; beyond that it passes through. Otherwise it would
press the body through the ground. A loose ball has a rolling resistance of
0.02 x its radius, or it would roll for ever.

The generator has three kinds of its own, off by default: *platform*, *seesaw*
and *loose*.

## Learning

**The brain** is a small network, by default two hidden layers of 32 tanh
units, with tanh outputs. It has no memory.

**How it learns.** The page trains every new brain *step by step*
(`Learner::Reinforcement`: proximal policy optimisation,
`crates/train/src/reinforce.rs`). One brain makes a set number of whole
attempts with small random nudges on its commands, and is updated once so that
commands that led to better feedback become likelier. That is one *generation*.
The brain that is saved and tested is the one without nudges.

An older learner, an evolution strategy over many variations of one brain
(`OpenAiEs`), stays as a baseline. It is the command line's default, and
brains made with it can still be played and trained. The page calls it
"variations".

**Score of an attempt** (`FitnessWeights`): progress and a finish bonus that
grows with speed, *divided* by a factor for posture, foot slip and jerky
commands, minus small penalties for effort and falls. It is divided because
subtracted penalties strong enough to change the gait made standing still the
best early strategy. The step-by-step learner gets the same ingredients per
tick.

**Training courses.** Every generation gets fresh generated courses (6 by
default) and up to 4 of the saved courses chosen for training, in turn.
Obstacles are sized to the robot, so a difficulty means the same for a small
rover and a tall biped. With 0 generated courses a robot trains on the chosen
ones only, and the difficulty stays put.

**Curriculum** (`crates/train/src/curriculum.rs`). The difficulty rises when
the brain finishes most of the harder half of its courses, and falls when it
finishes few. Obstacles grow with the square of the difficulty, up to sizes
that no starter robot fully clears, so the level a brain reaches says
something about its body.

**Randomisation.** Motor strength, grip and sensor readings vary a little per
attempt, so that a brain doesn't rely on exact physics.

## Scoring

Every few generations the brain is evaluated on

1. 32 generated test courses with fixed seeds that are never trained on,
2. the saved courses set to Test (`TrainConfig::test_courses`; `None` means
   every saved course that isn't trained on), and
3. the saved courses it trains on, for comparison.

Each course is tried `eval_tries` times, 5 by default. The first try is plain
and is the one a replay shows. The others run under `EVAL_VARIATION`: motors
±10 %, grip ±20 %, sensor noise 0.02. `SetScore::completion` is the share of
tries that reached the goal; `always` and `ever` are the shares of courses
finished at every try and at one or more.

The **standard test** (`EvalStats::benchmark`) is the one number that compares
any two brains: 32 courses with fixed seeds and the standard terrain settings,
sized to the robot, five tries each. It doesn't depend on a run's seed or
settings. With default settings it *is* the first set above.

Evaluation draws nothing from training: a run's generations are the same
whether and however it is evaluated.

## One robot, one training

The exact rules are in `tobor_model::protocol` ("One robot, one training") and
`tobor_model::search`.

- A robot is a body with at most one brain. A brain is stored as a *run*.
- A body search is that same training with changed bodies tried alongside. A
  robot has at most one. **Body 0 is the robot itself, and its brain is the
  robot's brain.**
- One thing trains at a time. It uses every core.
- A brain belongs to the body it was trained on. The server refuses a change
  to the body of a robot that has a brain or a search, unless told to reset it
  (`PUT /robots/{id}?reset=true`).
- Resetting the brain deletes the search too, because it is built on that
  brain. Discarding the search keeps the brain as the search trained it.
- A search can't start from a brain that tunes its body, that has no saved
  state yet, or that was trained on another body.

### The body search

A search keeps a few bodies alive (6 by default), each an ordinary run with
its own folder, brain and history. Every round each body trains the same number
of generations (50), all are compared on the test courses with several tries
(9), the worst are retired, and changed copies of better ones take their
places. A copy inherits its parent's brain, matched by joint and sensor id, with
zero weights for anything new, so it starts by moving as its parent did.

What keeps the comparison honest:

- Body 0 is the control. It trains like the rest and is never retired.
- The terrain, time limits and observations of all bodies are sized to the
  design, never to the changed body.
- Size, weight and motor power are capped as multiples of the design's.
- A new body can't be retired at its first comparisons (`grace`, 2).
- Settings change for all bodies together: at the end of the round, or at once
  if no body has trained in it yet.

With the Body search switch off (`evolving` false), rounds still train and
compare, and nothing is retired or made. Reverting to a body removes everything
made from it, and guarantees that the next new body is made from it.

A brain can also be trained with its body's proportions in the same vector
(`BodyTuning`). That needs the older learner and is offered on the command
line only.

### Changing the settings

`PUT /runs/{id}/config` and `PUT /searches/{id}/config`. Everything can change
except what a brain or its learner is made of: the seed, the layers and clock,
body tuning, whether the test courses are the fixed ones, the kind of learner,
its second network and its two starting values
(`validate_train_config_change`). A brain alone takes new settings at its next generation. Each change is
recorded (`RunDetail::config_changes`), and the charts mark it.

### Pausing, crashes and saved data

- The page's Pause sends a stop: the exact state is written and the training
  is unloaded. Train carries on from there, bit for bit. `TrainPause` and
  `SearchPause`, which only hold a training in memory, are still in the
  contract, but the page doesn't send them.
- A stop interrupts a generation, an evaluation or a comparison. An evaluation
  that was given up is owed, and is made before the next step. A new run's very
  first evaluation can't be given up.
- After a crash, a run or search is rolled back to its last consistent state
  when the server starts. What it goes back to is described in
  `crates/server/src/searches/storage.rs` and `crates/server/src/runs/`, and the
  order of writes for a start, a discard, a reset and a revert in
  `crates/server/src/searches/mod.rs`.
- Repairs at start-up delete only on positive evidence, such as the marker that
  a Discard writes first. Anything else that looks wrong is kept and logged.
- Data from before "one robot, one brain" is brought under the rules at
  start-up by `crates/server/src/migrate.rs`. It moves things and deletes
  nothing trained: a further brain or search becomes a robot of its own, named
  after the first ("Rover (brain 2)", "Rover (search)"). What it moved is in
  `data/one-brain-migration.json`.

## The program with its own window

`crates/app` is `tobor-server` and a window in one file, `Tobor.exe`.
`tobor.bat` builds it for this PC and opens it with the robots in `data`;
`build-app.ps1` builds it for passing on.

- **Inside.** `build.rs` compiles in `web/dist` and `presets`; the server takes
  both from a folder or from the program (`Source` in
  `crates/server/src/source.rs`).
- **Licences.** `npm run build` collects the licence texts of all crates, page
  packages, typefaces and Rust's standard library into one text file
  (`web/licences.mjs`), which the page shows. Texts that no package brings are
  in `web/licences`. A new dependency or typeface without a text, or with a
  licence that doesn't allow passing it on, stops `build-app.ps1`. A notice that
  is only in a source comment has to be added by hand, as tao's was. Microsoft's
  C runtime isn't in the list; its terms ask for no notice.
- **The window** is WebView2, through `wry` and `tao`. It shows the same page
  from the same kind of server on 127.0.0.1, port 7750 or the next free one.
  The port stays the same because the page's remembered choices belong to its
  address. `tobor.bat` asks for 7717, as `tobor-server` does, and gets that or
  an error: whoever has it may be working on the same robots.
- **One at a time.** `open.lock` in Tobor's folder is held while it runs and
  says which window it has. A second start brings that window to the front.
- **Closing** asks the page first, which warns about unsaved changes, then
  hides the window and stops the server as Ctrl+C does, which saves a training.
  If the page doesn't answer within three seconds, Windows asks instead.
- **Other PCs.** It is built for x86-64-v2 (PCs from about 2011 on) instead of
  the PC's own processor, with the C runtime inside. A training of the Walker
  took it 26 to 35 % longer than the build for the PC it was measured on;
  x86-64-v3 was not slower. Paths of the PC it is built on are kept out of the file.

## Wire protocol

`crates/model/src/protocol.rs` is authoritative.

- **REST** under `/api`: robots, courses, runs, searches, their settings, a
  preview of a generated course, the standard test for a saved brain.
- **WebSocket** `/ws`, JSON messages tagged by `type`: the test drive, starting
  and stopping training, live stats, requests for replays.
- **Only this computer.** Requests from a page of another website are refused, by
  their `Origin`, `Host` and `Sec-Fetch-Site`, and no page may show Tobor in a
  frame (`crates/server/src/local_only.rs`). A link to it works.
- **Binary frames** carry replays: a 40-byte header, then `f32` data with the
  position of every robot part and moving course part per frame. A replay of
  one brain also holds every neuron's activation.

## The page

One screen over one shared canvas, and two editors that open from the pickers.

- **The top row** is the robot and its training: the robot picker, Train (which
  becomes Pause), the Body search switch, Settings, Reset brain, then the
  state. It is the same in both views. Controls keep their places; one that
  can't act is greyed and says why.
- **The arena** plays one recorded attempt by a saved brain. Body, brain and
  course are chosen on it. While a robot trains it follows the newest body and
  brain, moving on when an attempt ends. A choice made by hand is held until it
  is let go.
- **Play** is the arena, with Details closed until asked for. **Lab** adds the
  evolution panel with the family tree, the latest evaluation, the charts, the
  brain's activity and the body, in panels that fold.
- **The editors** work on a copy and ask before changes are dropped. Undo,
  redo, snapping and live validation are the same in both.

Rules it keeps:

- It asks no other server for anything. Its typefaces are in `web/src/fonts`.
- Watching never changes training.
- A click shows at once that it was noticed (`trainingWait.ts`), and says so if
  no answer comes within 30 seconds.
- One word per thing. *Evolution* is the whole of a robot's training,
  *body search* its optional part, *training* what a brain does. A number names
  a brain ("Body 5 · brain 150"). *Training courses* and *test courses*, never
  practice, new or held-out courses. The code and the command line keep their
  older names, see below.
- Labels are short noun phrases. Explanations are in tooltips.
- The arena, the pickers and the thumbnails draw rounded, outlined robots; the
  editors draw exact lines.
- It works in windows from 800 x 600 up, without scrolling sideways.

### Words on the screen and in the code

| On the screen | In the code |
|---|---|
| brain | a run and its champion |
| brain 150 | the champion at generation 150 |
| variations | the population of the older learner, `Learner::Evolution` |
| Show all | `Swarm`: variations of an older brain; for every other brain, its attempts with random nudges |
| score of an attempt | fitness |
| attempt | episode; recorded, a replay |
| training courses | practice courses (`practice_courses`), generated courses |
| test courses | the validation set; saved ones: held-out library courses |
| evolution | a body search (`/api/searches`) with `evolving` true or false; not `Learner::Evolution` |
| Body search switch | `evolving` |
| starting design, the robot itself | body 0, the design |
| Save as | adopt |
| Pause | `TrainStop`, `SearchStop` |
