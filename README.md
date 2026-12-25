# mbow

[Play mbow](https://mcjohnalds.github.io/mbow/) against a transformer trained through self-play. The game and bot run entirely in your browser.

[![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)](https://mcjohnalds.github.io/mbow/demo.mp4)

[Watch the 10-second demo with sound](https://mcjohnalds.github.io/mbow/demo.mp4)

## Setup

Install Node.js 24. Use rustup to install Rust. Run all commands from the repository root.

```
rustup target add wasm32-unknown-unknown
npm ci
```

Run `npm run dev` to play locally. The repo includes a trained bot in `src/policy.bin`, so you can skip training and go straight to deployment.

## Train a new bot

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sign in to Modal once.

```
uvx modal@1.7.1 token new --activate --verify
```

Replace `duel-01` throughout with a unique run name. This command uses paid GPU time on Modal. Keep it running until both stages finish and the checkpoints download.

```
uvx modal@1.7.1 run -m training.remote --name duel-01
```

1. ME-ES evolves 16 opponents with different play styles and saves them in `runs/duel-01-opponents/`.
2. GRPO trains a fresh transformer against those opponents and recent versions of itself. It saves the highest-scoring checkpoint to `runs/duel-01/best.pt`.

Export that checkpoint to replace `src/policy.bin`. Restart the dev server to rebuild the game with the new bot.

```
uv run --python 3.12 --with-requirements training/requirements.txt python -m training.export runs/duel-01/best.pt
npm run dev
```

Commit `src/policy.bin` to `main` if you want to keep the new bot. See the [training guide](training/README.md) for opponent reuse, early stopping, and evaluation.

## Deploy to GitHub Pages

Run from the checkout you want to publish. Check that `origin` points to your GitHub repo and that you can push to it.

```
npm run build && npx --yes gh-pages@6.3.0 -d dist --nojekyll
```

This builds the game with the current `src/policy.bin` and publishes `dist/` to the `gh-pages` branch. Repeat the command for each release. Pushing to `main` alone leaves the live game unchanged.

For a new repo, after the first deploy, open **Settings → Pages**. Select **Deploy from a branch**, choose **gh-pages** and **/ (root)**, then click **Save**. GitHub shows the live URL on that page.
