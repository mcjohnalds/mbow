# mbow

AI for Minecraft bow duels.

[Play in browser](https://mcjohnalds.github.io/mbow/).

![Four simultaneous bow duels featuring eight trained bots](docs/demo.webp)

Choose WALL-E (easy, yellow), RoboCop (medium, blue), or Terminator (hard, red). The game starts on WALL-E. Changing difficulty while paused starts a fresh duel.

## Run game locally

Requires Node.js 24 and Rust.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

## Train on a Modal GPU

```
npm run train -- bow-01
```

Use a new name for each run. This trains 16 bots for 200 rounds with counterfactual replay in rounds 81 through 120. Training saves the tournament winner in `runs/bow-01/best.pt` and leaves the game unchanged.

The live game uses Bot 11 from the `critic-c72` experiment. Choose Terminator to play against it at full strength.

[Training setup, preview, and deployment](training/README.md)
