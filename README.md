# mbow

[Play in your browser](https://mcjohnalds.github.io/mbow/) against a transformer trained through self-play.

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

![mbot uses a 38k-parameter transformer. Bots earn rewards for new tactics, then one bot trains to win against opponents from every playstyle group.](docs/mbot.png)

## Run locally

Requires Node.js 24 and [Rust](https://rustup.rs/). Includes a trained bot.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

## Train

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sign in to Modal once. Use a unique run name for each paid GPU run.

```
uvx modal@1.7.1 token new --activate --verify
npm run train duel-01
npm run export-bot runs/duel-01/best.pt
```

Export replaces `sim/src/policy.bin`. Restart the dev server to play. [Training guide](training/README.md)

## Deploy to GitHub Pages

```
npm run deploy
```

After the first deploy, select **Settings → Pages → Deploy from a branch → gh-pages → / (root)**.
