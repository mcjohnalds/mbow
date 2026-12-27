## Training

Never add game-specific logic to the training process, unless the user approves it or it is a temporary measure to experiment. We prefer game-agnostic methods.

Use `npm run test:training` for local checks and `npm run train pilot-01` for a two-update Modal pilot. Pick a fresh name each time. Keep debugging runs at pilot size until the full pipeline works. Use larger budgets only for requested training or experiments.

After a disconnect, use `npm run train -- pilot-01 --recover fc-...` with the original name and printed call ID before starting a replacement.
