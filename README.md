# mbow

AI for Minecraft bow duels.

[Play against Bot 0](https://mcjohnalds.github.io/mbow/) or [choose any of the 16 bots](https://mcjohnalds.github.io/mbow/?bots).

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

## Run locally

Requires Node.js 24 and Rust.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

## Train

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), sign in to Modal once, and use a new name for each run.

```
uvx modal@1.7.1 token new --activate --verify
npm run train pilot-01
```

The default two-update pilot checks training. Use `npm run train -- experiment-01 --experiment` to test a change for up to 200 updates. Both leave the game roster alone.

Use `npm run train -- duel-01 --updates 750` to train 16 bots from scratch with GRPO for up to 750 updates. Training expands memory as progress slows and reserves time for every memory length. [Training and playtesting](training/README.md)

## Deploy

```
npm run deploy
```
