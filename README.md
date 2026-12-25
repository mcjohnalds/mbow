# mbow

AI for Minecraft bow duels.

[Play in browser](https://mcjohnalds.github.io/mbow/).

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

![mbot uses a 38k-parameter transformer. Bots earn rewards for new tactics, then one bot trains to win against opponents from every playstyle group.](docs/mbot.png)

## Run locally

Requires Node.js 24 and Rust.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

## Train

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sign in to Modal. Use a unique run name for each GPU run.

```
uvx modal@1.7.1 token new --activate --verify
npm run train duel-01
npm run export-bot runs/duel-01/best.pt
```

Export replaces `sim/src/policy.bin`. Restart the dev server to play. [Training guide](training/README.md)

## Deploy

```
npm run deploy
```
