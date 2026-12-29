## Browser tests

Never request real pointer lock during testing, even in headless browsers. Run `npx playwright test -c web` and put gameplay checks in `web/tests/play.spec.ts`, which simulates pointer lock. For ad hoc checks, use the same mock before clicking Play, pressing Enter, or resuming a duel.

## Training

Use `npm run train -- NAME` with a fresh name for a normal run or experiment. This runs the complete 200-round league on a Modal GPU, using seed 72 by default. All 16 bots learn throughout. Only rounds 81 through 120 add counterfactual replay. The job includes final tournament selection. Skip separate fine-tuning, GRPO, and individual self-play.

Keep heavy compute on Modal unless the user explicitly requests a local run. Use `npm run test:training` for local checks and `npm run train -- NAME --pilot` for a two-round pipeline check. Keep debugging runs at pilot size. Use larger budgets only for requested training or experiments.

After a disconnect, use `npm run train -- NAME --recover fc-...` with the original name and printed call ID before starting a replacement.

Training leaves the game unchanged. Use `npm run export-bot -- runs/NAME --preview candidate` to try the winner at `/?bots=candidate`. For an approved release, `npm run export-bot -- runs/NAME` replaces the champion for all difficulties and the full roster. Tune Easy and Medium in `sim/src/bot.rs`. The browser passes the selected level on reset. See [training/README.md](training/README.md) for testing and deployment.

Never add game-specific logic to the training process unless the user approves it or it is temporary experimental code. Prefer game-agnostic methods.

## README

Keep the training infographic (`docs/mbot.png`) directly below the gameplay animation in `README.md`. Update it when the model or training process changes.
