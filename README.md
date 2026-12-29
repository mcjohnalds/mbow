# mbow

[Play a Minecraft-style bow duel](https://mcjohnalds.github.io/mbow/) or [challenge any of the 16 bots](https://mcjohnalds.github.io/mbow/?bots).

Hold the right mouse button to draw, then release to shoot. A full draw takes one second. Press Esc to pause.

![Four simultaneous duels between bots from the current league](docs/demo.webp)

![A 148K-parameter transformer controls each bot. All 16 bots train for 200 rounds, test alternative actions in rounds 81 through 120, and compete in a round-robin tournament.](docs/mbot.png)

WALL-E (easy), RoboCop (medium), and Terminator (hard) all use the [same champion](training/README.md#current-champion). Terminator plays at full strength.

## Run locally

Install Node.js 24 and [Rust](https://rustup.rs/), then run these commands from the repository root.

```
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

Run `npm test` with Google Chrome installed to check the Rust simulation and browser gameplay.

[Train a league on Modal, compare bots, and publish a champion](training/README.md)
