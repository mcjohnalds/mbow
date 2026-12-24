# mbow

## 1. Browser playtest

Build a Minecraft-style game limited to bow duels. One human plays against one bot that does nothing.

Write the simulation in Rust and compile it to WebAssembly for the browser. The same simulation must also run headlessly at uncapped speed for training.

**Stop here for John's playtest before starting training.**

## 2. Training on Modal

Run the simulations and training on Modal. Use an existing library to train a transformer with GRPO and self-play against recent versions of itself.

## 3. Human challenge

Let people duel the trained bot in the browser and see whether it can beat the average Minecraft player.
