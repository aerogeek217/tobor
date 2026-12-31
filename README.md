<p align="center">
  <img src="docs/banner.svg" alt="Tobor: small robots that learn to move" width="100%">
</p>

**Tobor** is a robot sandbox that runs on your own machine. Build a 2D robot
from bones, hinges, motors and sensors, draw a course with a start and a
goal, and watch a small neural network learn to drive the robot across it,
and then across courses it has never seen. While the brain learns, Tobor can
also try changed versions of the body and keep the ones that do better.

There is no account and no cloud: one local server and a window. Rust
does the physics and the learning; the interface is React and Canvas.

<p align="center">
  <img src="docs/play.png" alt="Play: a trained robot crossing a course, with its score on the test courses beside it" width="100%">
</p>

## What it does

- **Robots you design.** A body is bones and wheels joined by motorised
  hinges, with sensors. The editor lets you test drive it by hand.
- **Courses you draw.** Terrain with a start and a goal, and moving parts:
  bars, balls and boxes that slide, turn, swing or lie loose. Or let Tobor
  generate terrain: slopes, rough ground, steps, stairs, gaps, hurdles,
  moving platforms and seesaws.
- **A brain that learns.** Sensors in, motors out. It trains in the
  background on terrain that gets harder as it improves, and is tested on
  courses it never trained on.
- **Bodies that evolve.** With "Body search" on, training keeps several
  bodies alive, each with its own brain, compares them on the same test,
  retires the weakest and tries changed copies of the best: a bone grown or
  split, a limb copied, a wheel or a sensor added, a part resized.
- **Everything can be watched.** Any saved brain of any body on any course,
  while training carries on.
- **Nothing is locked in.** Settings can be changed while it trains, a
  search can be taken back to an earlier body, and a changed body can be
  saved as a robot of its own.

<p align="center">
  <img src="docs/lab.png" alt="Lab: a robot's evolution, the family tree of its bodies, above the arena, with charts and the chosen body beside them" width="100%">
</p>

## How it learns

<p align="center">
  <img src="docs/how-it-learns.svg" alt="A body holds a brain of its own. One round of evolution: train every body's brain, compare all bodies on the same test, replace the weakest with changed copies of the best." width="100%">
</p>

A **brain** is a small neural network. It improves in generations: in each
one it makes a set of attempts with small random nudges to its motor
commands, then learns from every moment of them (proximal policy
optimisation). "Brain 150" is the brain after 150 generations.

A brain belongs to one **body**. Together they go through **evolution**,
in rounds: every living body's brain trains for a while, all bodies run the
same test, and, with **Body search** on, the weakest retire and changed
copies of better bodies take their places, each inheriting its parent's
brain. The robot you designed is always one of the bodies and is never
retired, so you can read off at every round whether a changed body really
beats it. With Body search off, evolution is the brain's training alone.

Every brain is scored on the **standard test**: 32 courses with fixed seeds,
sized to the robot, five tries each. It is the same for every robot, so it
is the one number to compare any two brains by.

## Run

Needs Rust (stable) and Node 22.

On Windows, double-click `tobor.bat`: it builds whatever is missing or out of
date and opens Tobor in a window of its own. (`tobor.bat rebuild` forces a
fresh build of the web front end.) Closing the window saves a training that is
running and stops it; to let it go on, minimise the window. While it is open,
Tobor is also at <http://127.0.0.1:7717> in the browser.

By hand, in the browser:

```powershell
npm --prefix web install
npm --prefix web run build
cargo run --release -p tobor-server
```

Then open <http://127.0.0.1:7717>. The server listens on this machine only.
Your robots, courses and trained brains are stored in `./data`; the starter
robots and courses come from `./presets`, and a new library starts with all
of them. A starter your library does not have (one added in a later version,
or one you deleted) can be added from the "New robot" menu in the robot
picker or from the course picker.

Server options: `--port N`, `--data-dir DIR`, `--presets-dir DIR`,
`--web-dir DIR`.

### One file to pass on

```powershell
powershell -ExecutionPolicy Bypass -File build-app.ps1
```

makes `target\app\Tobor.exe`: all of Tobor in one file of about 8 MB, with
the page and the starters inside. It opens in a window of its own and runs on
64-bit PCs from about 2011 on with Windows 10 or 11, with nothing to install.
If Microsoft's WebView2 is missing, which draws the window, it opens in the
browser instead.

- Robots and brains are kept in `%LOCALAPPDATA%\Tobor`, apart from the ones
  in `./data`.
- The licences of everything in it are inside, under "How it works". The build
  collects them (`web/licences.mjs`) and stops if one is missing.
- The file is not signed, so Windows warns the first time it is opened on
  another PC.
- It trains more slowly than `tobor.bat`, which builds for the processor of
  the PC it runs on. `-Processor x86-64-v3` makes a faster one for PCs with
  AVX2.

## Use

There is one screen. The top bar holds the robot picker and the training
section, the same in both views: **Train**, which becomes **Pause** while
it trains, the **Body search** switch, **Settings** and **Reset brain**,
then the state. Pause saves the training on the server;
Train carries on exactly where it was. The buttons keep their places; one
that cannot act is greyed and its tooltip says why. A click answers at once
("Starting…", "Pausing…"), also when the server needs a moment. The
**Play | Lab** switch chooses the view.

- **Play** only plays: the arena at full size, and the choice of what to
  watch. "Details" opens the facts about the body and brain on screen and
  their score on the test courses.
- **Lab** shows every number: full playback controls, the latest
  evaluation, the charts, the brain's activity and its body, in panels you
  can fold away, and for a robot with several bodies its evolution, with
  their family tree, on top.

"?" in the top bar gives the overview.

A robot has one **evolution**: its brain's training and, unless you turn it
off, a body search. One robot evolves at a time.

### Train

Pick a robot and press **Train**. The form has two kinds of courses:

- **Training courses**: generated terrain (fresh every generation, so it
  learns to cope with terrain in general), any of your saved courses, or
  both.
- **Test courses**: 32 generated courses it never trains on, the same every
  time, and any of your saved courses.

Each saved course is set to Training, Test or Neither.

- The brain is saved as it trains. **Train** carries on where it stopped.
  One thing trains at a time, in the background; the top bar shows it.
- Each test course is tried several times (five by default), and the score
  is the share of tries that reach the goal.
- **Reset brain** starts again from nothing. It asks first: a reset brain is
  gone.

### Body search

**Body search**, the switch in the top bar, says whether training also tries
changed bodies. It is on unless you turn it off, it is one switch for every
robot, and it can be flipped at any time.

- **On**: "Train" on a robot without a brain starts a search that makes the
  brain; on a brain without a search it starts one from that brain, so
  the first changed bodies inherit it.
- **Off**: a robot without a search trains its one brain. A search goes on
  training and comparing the bodies it has, and retires and makes none.
  Turning it off deletes nothing.
- Train and Pause act on the whole evolution: the brains' training and
  the body search together.
- **Save as** on a changed body makes it a new robot that arrives with its
  brain.
- **Revert to this body**, on a body of a paused search, takes the search
  back to it: every body made from it is deleted, a retired body lives
  again with the brain it had, and the next round makes a changed copy of
  it.
- **Discard** ends a paused search: the changed bodies go, the robot keeps
  its brain as the search trained it, and robots saved from it stay.

In Lab the bodies are a family tree above the arena: the starting design on
the left, every body beside the one it was made from. Drag to move it,
scroll to zoom, and drag the bar under it to give the tree or the arena
more room.

### Watch

The arena always plays a recorded attempt by a saved brain. Three choices
say which, in this order: the **body** (for a robot with a search), its
**brain**, and the **course**.

- **Body.** In Play, the body picker lists the living bodies by rank; in
  Lab, click a body in the tree. Play and Lab share the choice. While a
  search runs the arena follows the body in training: when the attempt on
  screen ends, it moves to the body training then. Pick a body or a brain
  to hold on it (Play's chips then say "held"), and "Follow training"
  (Play) or Live (Lab) to follow again.
- **Brain.** While a brain trains, the arena follows its newest. Pick any
  saved brain (the brain chip in Play, the timeline in Lab) to hold and
  watch that one while training carries on.
- **Course.** A saved course from the tiles in the course picker, or random
  terrain. "Try them all" runs the brain on every saved course and writes
  each result onto its tile.

An attempt plays to its end before a newer brain is shown; the skip button
beside play shows the newest at once.

### Settings

**Settings**, in the top bar, reopens the form the training was started
with, at any time, also while it trains. Nothing trained is lost.

- Everything can change except what the brain is: its layers and clock, its
  seed, the way it learns and the two values that learning adjusts by
  itself. Those are shown locked, with the reason.
- A brain without a search takes new settings from its next generation.
- A robot with several bodies takes them when the round in progress ends,
  for all its bodies together, so the comparison between bodies stays
  fair. The form says which round that is.
- If the terrain or the time limits change, later scores are on other
  courses than earlier ones. The charts mark where settings changed.

### Editors

Robots and courses are made and changed in their editors, opened from the
pickers: the pencil edits one, "New robot" or "New course" starts one, blank
or from a starter. A brain belongs to the body it was trained on, so saving
a changed body of a robot that has a brain asks whether to save it as a new
robot or to save and reset; deleting a robot deletes its brain and search
too.

## Develop

```powershell
cargo run --release -p tobor-server   # backend on 7717
npm --prefix web run dev              # front end on 7718, proxies to 7717
```

`npm --prefix web run mock` starts a fake backend (port 7727) with synthetic
motion, for working on the interface without the real server.

The wire types are defined once in `crates/model` and generated as
TypeScript. After changing them:

```powershell
cargo test -p tobor-model
Copy-Item target/ts-export/*.ts web/src/protocol/
```

How it works inside is in [docs/design.md](docs/design.md), and what was
measured along the way in [docs/measurements.md](docs/measurements.md).

### Test

```powershell
cargo test --workspace
cargo test -p tobor-sim --features backend-rapier   # reference physics engine
npm --prefix web test
```

### Layout

| Path | What |
|---|---|
| `crates/model` | Shared types, validation, wire protocol |
| `crates/physics` | Purpose-built physics engine (default) |
| `crates/sim` | Episodes: motors, sensors, termination; also runs on Rapier2D |
| `crates/terrain` | Procedural course generator |
| `crates/brain` | Neural network and optimisers |
| `crates/train` | Trainer, curriculum, evaluation, body search, replays, CLI |
| `crates/server` | HTTP and WebSocket server |
| `crates/app` | Tobor as one Windows program with its own window |
| `web` | Browser front end (React, Canvas) |
| `presets` | Starter robots and courses |
| `docs` | How Tobor works inside, and what was measured |

## Train without the browser

```powershell
cargo run --release -p tobor-train -- --robot presets/robots/biped.json --courses-dir presets/courses --minutes 5
```

It prints one line per generation and an `EVAL` line every ten, and writes
the run to `target/train-runs/<run-id>`. `--help` lists the options.

<details>
<summary>More commands: chosen courses, gaits, scoring, body search, body tuning</summary>

To train only on chosen saved courses, with no generated terrain:

```powershell
cargo run --release -p tobor-train -- --robot presets/robots/rover.json --courses-dir presets/courses --practice ledges --set courses_per_gen=0 --minutes 1
```

To measure and draw a trained champion's gait (writes an HTML filmstrip):

```powershell
cargo run --release -p tobor-train -- gait --checkpoint target/train-runs/biped-s1 --courses-dir presets/courses
```

Add `--detail` to list every new-terrain test course with its obstacles and
the one where a failed attempt ended.

To train step by step (reinforcement: one brain makes attempts with small
random nudges and learns from feedback at every moment) instead of with a
population of variations (the command line's default learner, which it
names `evolution`), add `--learner reinforcement`; change its settings with
`--set learner.settings.FIELD=...`:

```powershell
cargo run --release -p tobor-train -- --robot presets/robots/walker.json --courses-dir presets/courses --learner reinforcement --set learner.settings.attempts=64 --minutes 30
```

A round counts as a generation. Its line also shows, after `rl`, the ticks
learned from, how well the value estimate fits (`ev`, 1 = perfectly), the
feedback per attempt by term, and the update's KL divergence, clipped
fraction and policy entropy; `sigma` there is the mean size of the nudges.
`gait` works on such runs as on any other.

Each evaluation tries every test course `eval_tries` times (5 for a new
run; `--set eval_tries=1` scores the plain try alone, as runs from before
the setting did). The first try is always the plain one, which is what a
replay shows; the others vary motor strength, friction and sensor noise a
little, the same way at every evaluation. With more than one try the `EVAL`
line reads `tries 5 | trained 13.4/16 = 83.8% always 11 ever 15 | all
15.2/32 = 47.5% always 12 ever 18 ...`: the share of tries finished
(summed over the courses), then how many courses were finished at every try
and at least once. To score a saved run again, without writing anything
into it:

```powershell
cargo run --release -p tobor-train -- score --checkpoint target/train-runs/walker-s1 --tries 9
```

`--every` scores every saved brain instead of the newest.

Every evaluation also reports the standard test: 32 courses with fixed
seeds and the standard terrain settings, sized to the robot, 5 tries each,
the same for every run of every robot. A new run's test courses are those
same fixed courses (`fixed_test_courses`), so with the default settings the
standard test is its validation set and the `EVAL` line shows it only when
the two differ (`| standard test 20.6/32 = 64.4% always 17 ever 23 ...`).
`score` prints it as a `STANDARD` line for any saved run, including runs
from before it existed.

To search over body structures: a few bodies live at once, each with its
own brain; every round each trains some generations, all are compared on
the new-terrain courses with several tries each, the worst are retired and
changed copies of the better ones take their places (a new bone on a motor,
a part removed or split, a copied limb, a sensor added or removed, a part
resized). The design itself is body 0 and stays as the control:

```powershell
cargo run --release -p tobor-train -- search --robot presets/robots/walker.json --courses-dir presets/courses --learner reinforcement --rounds 10 --out target/train-runs/walker-search
```

It prints a line per body per round and a round summary of the best body
against the design at the same training. The output folder holds
`search.html` (the family tree, every body drawn, the change that made it
and its scores), `summary.json`, and one ordinary run folder per body under
`bodies/`, so `gait`, `score` and replays work on any body. `--resume DIR
--rounds N` continues a search; search settings are changed with
`--search-set KEY=JSON` (or `--variants`, `--stage-generations`, `--grace`,
`--tries`), run settings with `--set` as for a run.

To let a run tune the body's proportions as well as the brain, add
`--tune-body` (the default tuning; this needs the command line's default
learner, `evolution`); change its settings with `--set body.FIELD=...`:

```powershell
cargo run --release -p tobor-train -- --robot presets/robots/walker.json --courses-dir presets/courses --tune-body --set body.range=0.5 --set body.locked_parts=[1] --generations 120
```

Each `EVAL` line then ends with the champion body's mass, size, motor power
and how far it has moved from the design. `gait` measures a tuned run with
its champion's body and lists the values that moved furthest. To save the
champion's body as a robot file (an ordinary `RobotSpec` JSON, with the
design's ids and a `-gen<N>` suffix on its own id):

```powershell
cargo run --release -p tobor-train -- body --checkpoint target/train-runs/walker-s1 --out walker-tuned.json
```

</details>

## Licence

MIT. See [LICENSE](LICENSE).
