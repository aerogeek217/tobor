# Tobor

Build a 2D robot, draw courses, train a brain for it. Rust backend in `crates/`, browser front end in `web/`. How it works: [docs/design.md](docs/design.md).

This is a small project in Project Hub, key TOBOR. All work is tracked there: tickets, decisions and questions. Don't add planning files here.

## Checks

```powershell
npm --prefix web install   # in a new worktree
cargo test --workspace
npm --prefix web test
npm --prefix web run build
```

After a change in `crates/model`, run its tests and copy `target/ts-export/*.ts` to `web/src/protocol/`.

To try a change in the browser, start your own server with `--port 7743 --data-dir target/check-data`. For the web dev server set `TOBOR_BACKEND=http://127.0.0.1:7743`, or it talks to the owner's.

`tobor.bat` and `Tobor.exe` open a window on the owner's screen. Ask before you start one, and give `tobor.bat` another port with `TOBOR_PORT`.

## Never

- Push, or merge into `main`, without the owner's yes. The repository is public.
- Put real names, email addresses, user names, home paths or keys into files or commits. Use the git identity that the repository is set to.
- Touch `data/`, the owner's robots and brains. Copy it if a check needs it.
- Use port 7717, or stop a program you didn't start.
- Leave the main folder so that `tobor.bat` doesn't start. Work in a worktree.
