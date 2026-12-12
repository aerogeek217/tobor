# Tobor

A 2D side-view robot sandbox. Build a robot from bones, joints and motors,
draw terrain with a start and a goal, and let reinforcement learning train a
neural-network brain to cross it — and courses it has never seen.

The design and the reasoning behind it are in [PLAN.md](PLAN.md).

## Run

Needs Rust (stable) and Node 22.

On Windows, double-click `tobor.bat`: it builds whatever is missing or out of
date, starts the server and opens the browser. (`tobor.bat rebuild` forces a
fresh build of the web front end.)

By hand:

```powershell
npm --prefix web install
npm --prefix web run build
cargo run --release -p tobor-server
```

Then open <http://127.0.0.1:7717>. The server listens on this machine only.
Your robots, courses and trained brains are stored in `./data`; the
starter robots and courses come from `./presets`. A new library starts with
all of them. A starter robot or course your library does not have (one added
in a later version, or one you deleted) can be added from the "New robot"
menu in the robot picker or from the course picker.

## Use

There is one screen. The robot picker, in the top bar beside the name,
chooses what is on it; the robot and the course are remembered between
visits. A robot has one training: its one
brain, and at most one body search, which is part of that brain's training.
(Data from before this rule is moved under it the first time the server
starts: every extra brain or search gets a robot of its own, named like
"Rover (brain 2)" or "Rover (search)". Nothing trained is deleted.)

1. **Train** — pick a robot and press "Train". You choose what it
   practises on: generated terrain (fresh every generation, so it learns to
   cope with terrain in general), any of your saved courses, or both. Saved
   courses you leave unticked are never practised on and are used to test it.
   The brain is saved as it trains; "Train more" carries on where it stopped.
   One thing trains at a time. To start again from nothing, with other
   settings if you like, use "Reset brain" (it asks first: a reset brain is gone).
   Generated terrain can include moving platforms, seesaws and loose
   things; these kinds are off unless you tick them.
   A new brain learns step by step: every generation it makes a set of
   attempts with small random nudges and learns from every moment of them.
   Brains trained earlier by evolution carry an "evolution" tag; they still
   play and can be trained more, by evolution as before.
   Each test course is tried several times (5 by default, set in the form),
   and the score is the share of tries that reach the goal.
   "Body search", the switch in the top bar, says whether training also
   tries changed bodies. It is on unless you turn it off, it is one switch
   for every robot, and it can be changed at any time. On, training tries
   changed copies of the robot alongside it, each with its own brain, and
   compares them round by round, retiring the weaker and making changed
   copies of the better. The starting design is the robot itself and its
   brain is the robot's brain: "Train" on a robot without a brain starts
   the search with the brain, and "Train more" on a brain without a search
   starts one from that brain (only the search's own settings are asked),
   so the first changed bodies inherit it. Off, training changes no body: a
   robot without a search trains its one brain, and a search goes on
   training and comparing the bodies it has without retiring or making any.
   Turning it off deletes nothing. While a robot has a search its brain
   trains only as part of it: "Train more", Pause and Stop act on the
   search. "Proportions only" limits the search to resizing parts. "Save as" on a changed body makes
   it a new robot that arrives with its brain. "Revert to this body", on a
   body of a stopped search, takes the search back to it: every body made
   from it is deleted, a retired body lives again with the brain it had, and
   the next round makes at least one changed copy of it and no new body from
   any other. "Discard" ends a stopped search:
   the changed bodies go, the robot keeps its brain as the search trained it,
   and robots saved from it stay. "Reset brain" deletes the brain and the
   search with it.
2. **Watch** — the arena always shows the robot's brain on the chosen course:
   a saved course from the tiles in the course picker, on the arena in Play
   and in the arena's header in Lab, or random terrain. It plays as soon as
   you change a choice. While a brain trains, the arena
   follows its newest generation; pick any saved generation (the generation
   chip in Play, the timeline in Lab) to hold and watch that one while
   training carries on, and "Newest" to follow again. "Try them all" in the
   course picker runs the brain on every saved course and writes each result
   onto its tile. In Lab a body search shows the bodies it is testing as a
   family tree above the arena: the starting design on the left, every body
   beside the one it was made from. The body in training is marked, the one
   on screen is outlined, and every panel shows that body. Above the tree are
   the three steps of a round (train, compare, replace), the one it is at lit.
   The tree draws the lines that still live; "retired" draws every body the
   search has made. Drag the tree to move it and scroll to zoom ("Reset view"
   puts it back); drag the bar between the tree and the arena to give either
   more room. While the search runs, the arena follows the body in training
   from one to the next. Click a body to hold on it, and switch Live on to
   follow again. An attempt plays to its end before a newer brain is shown;
   the skip button beside play shows the newest one at once.

The Play | Lab switch in the top bar chooses the view. Play is for
watching and deciding what to do next: a large arena, how many new courses
the brain finishes every time, sometimes or never, and the next step. Lab
shows every number: the full playback controls, the latest evaluation as a
table, the charts, the brain's activity and its body, in panels you can fold
away; for a robot with a body search, the search on top. Play always shows
the robot's own brain.

Robots and courses are made and changed in their editors, opened from the
pickers: the pencil edits one, "New robot" or "New course" starts one (blank
or a starter). The robot editor designs a body and test drives it; the course
editor draws terrain with a start, a goal and moving parts (a bar, ball or box
that slides, turns, swings on a pivot or lies loose). Save, and the screen
uses the new version. A brain belongs to the body it was trained on: saving a
changed body of a robot that has a brain or a body search asks whether to save
it as a new robot or to save and reset them; deleting a robot deletes them too. Training runs in the background (the top bar shows it);
what moves in the arena is always a recorded attempt by a saved brain. "?" in
the top bar gives the overview.

Server options: `--port N`, `--data-dir DIR`, `--presets-dir DIR`,
`--web-dir DIR`.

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

## Test

```powershell
cargo test --workspace
cargo test -p tobor-sim --features backend-rapier   # reference physics engine
npm --prefix web test
```

## Train without the browser

```powershell
cargo run --release -p tobor-train -- --robot presets/robots/biped.json --courses-dir presets/courses --minutes 5
```

It prints one line per generation and an `EVAL` line every ten, and writes
the run to `target/train-runs/<run-id>`. `--help` lists the options.

To practise only on chosen saved courses, with no generated terrain:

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
random nudges and learns from feedback at every moment) instead of by
evolution, add `--learner reinforcement`; change its settings with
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

`--every` scores every saved generation instead of the newest brain.

Every evaluation also reports the standard test: 32 courses with fixed
seeds and the standard terrain settings, sized to the robot, 5 tries each,
the same for every run of every robot, so it is the one score to compare
any two brains by. A new run's test courses are those same fixed courses
(`fixed_test_courses`), so with the default settings the standard test is
its validation set and the `EVAL` line shows it only when the two differ
(`| standard test 20.6/32 = 64.4% always 17 ever 23 ...`). `score` prints it
as a `STANDARD` line for any saved run, including runs from before it
existed.

To search over body structures (evolving bodies, stage 2): a few bodies
live at once, each with its own brain; every round each trains some
generations, all are compared on the new-terrain courses with several tries
each, the worst are retired and changed copies of the better ones take
their places (a new bone on a motor, a part removed or split, a copied limb,
a sensor added or removed, a part resized). The design itself is body 0 and
stays as the control:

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

To let the run tune the body's proportions as well as the brain, add
`--tune-body` (the default tuning; this needs evolution, the command line's
default learner); change its settings with `--set body.FIELD=...`:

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

## Layout

| Path | What |
|---|---|
| `crates/model` | Shared types, validation, wire protocol |
| `crates/physics` | Purpose-built physics engine (default) |
| `crates/sim` | Episodes: motors, sensors, termination; also runs on Rapier2D |
| `crates/terrain` | Procedural course generator |
| `crates/brain` | Neural network and optimisers |
| `crates/train` | Trainer, curriculum, evaluation, replays, CLI |
| `crates/server` | HTTP and WebSocket server |
| `web` | Browser front end (React, Canvas) |
| `presets` | Starter robots and courses |
