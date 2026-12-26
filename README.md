# mbow

AI for Minecraft bow duels.

[Play in browser](https://mcjohnalds.github.io/mbow/).

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

![Original training experiment. mbot uses a 38k-parameter transformer. Bots earn rewards for new tactics, then one bot trains to win against opponents from every playstyle group.](docs/mbot.png)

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
npm run train duel-01
npm run dev
```

The default pilot trains 16 bots for up to 50 updates each and exports the final roster. Terminator switches between the top three every 2 to 5 seconds. [Longer runs and playtesting](training/README.md)

## Deploy

```
npm run deploy
```
