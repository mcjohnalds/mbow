# mbow

AI for Minecraft bow duels.

[Play in browser](https://mcjohnalds.github.io/mbow/).

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

![mbot uses a 38k-parameter transformer. Bots earn rewards for new tactics, then one bot trains to win against opponents from every playstyle group.](docs/mbot.png)

## Run game locally

Requires Node.js 24 and Rust.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

## Train

[Run experiments or train and deploy bots](training/README.md)
