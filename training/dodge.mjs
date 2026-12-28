import { readFileSync } from 'node:fs'

const { instance } = await WebAssembly.instantiate(readFileSync('web/public/mbow.wasm'))
const sim = instance.exports
const agent = new Uint8Array(sim.memory.buffer, sim.policy_ptr(), sim.agent_len())
const state = new Float32Array(sim.memory.buffer, sim.snapshot(), sim.snapshot_len())
const size = sim.policy_len()
const bots = new Map()
if (process.argv.length > 2) {
  for (const file of process.argv.slice(2)) {
    const roster = readFileSync(file)
    if (roster.length !== 1 + 16 * size || roster[0] >= 16) throw Error('Expected a standalone roster')
    const start = 1 + roster[0] * size
    bots.set(file, roster.subarray(start, start + size))
  }
} else if (agent.subarray(size).some(Boolean)) {
  bots.set('base', agent.slice(0, size))
  bots.set('refined', agent.slice())
} else {
  bots.set('champion', agent.slice(0, size))
}
const rounds = 48

function play(game, mode, stats) {
  const fixed = mode === 'left' || mode === 'right'
  sim.reset(Math.imul(game + (fixed ? 911539 : 31949), 2654435761))
  const period = 21 + game % 6
  const offset = [0.025, 0.035, 0.045, 0.06][Math.floor(game / 6) % 4]
  let last = 0, shots = 0, shot
  for (let t = 0; t < 45 * sim.tick_rate(); t++) {
    sim.snapshot()
    if (!state[3] || !state[11]) break
    const x = state[8] - state[0], z = state[10] - state[2]
    const distance = Math.hypot(x, z)
    const fire = (t + 1) % period === 0
    if (fire) {
      const lead = { track: last || 1, alternate: shots % 2 ? -1 : 1, center: 0, left: -1, right: 1 }[mode]
      shot = { x, z, distance, lead, t }
      shots++
    }
    const yaw = Math.atan2(-x, -z) - (fire ? shot.lead * offset : 0)
    const pitch = Math.atan2(state[9] - 0.62, distance) + 0.08
    sim.step(0, 0, yaw, pitch, fire ? 0 : 4)
    if (shot && t === shot.t + 8) {
      sim.snapshot()
      const dx = state[8] - state[0] - shot.x
      const dz = state[10] - state[2] - shot.z
      const lateral = (dz * shot.x - dx * shot.z) / shot.distance
      const side = Math.abs(lateral) > 0.25 ? Math.sign(lateral) : 0
      if (last && side) {
        stats.pairs++
        if (side !== last) stats.switches++
      }
      if (side && side === -shot.lead) stats.away++
      stats.observed++
      last = side
    }
  }
  sim.snapshot()
  if (!state[3] && state[11]) stats.wins++
  else if (state[3] && !state[11]) stats.losses++
  else stats.draws++
}

for (const mode of ['track', 'alternate', 'center', 'left', 'right']) {
  for (const [bot, weights] of bots) {
    agent.fill(0)
    agent.set(weights)
    const stats = { mode, bot, wins: 0, losses: 0, draws: 0, switches: 0, pairs: 0, away: 0, observed: 0 }
    for (let game = 0; game < rounds; game++) play(game, mode, stats)
    console.log(JSON.stringify(stats))
  }
}
