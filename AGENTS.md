## Browser tests

Never request real pointer lock during testing, even in headless browsers. Run `npx playwright test -c web` and put gameplay checks in `web/tests/play.spec.ts`, which simulates pointer lock. For ad hoc checks, use the same mock before clicking Play, pressing Enter, or resuming a duel.

## Training

Use Modal GPUs by default for training, experiments, and champion refinement. Keep heavy compute off the laptop unless the user explicitly requests a local run. `npm run refine` currently runs locally, so use a GPU-enabled Modal job for refinement.

Never add game-specific logic to the training process, unless the user approves it or it is a temporary measure to experiment. We prefer game-agnostic methods.

Use `npm run test:training` for local checks and `npm run train pilot-01` for a two-update Modal pilot. Pick a fresh name each time. Keep debugging runs at pilot size until the full pipeline works. Use larger budgets only for requested training or experiments.

After a disconnect, use `npm run train -- pilot-01 --recover fc-...` with the original name and printed call ID before starting a replacement.
