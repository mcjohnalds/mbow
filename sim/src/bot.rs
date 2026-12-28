use super::{controls::*, *};
use std::array::from_fn;

const HISTORY: usize = 34;
const LAST: usize = HISTORY - 1;
const DECISION_TICKS: u32 = 3;

#[repr(C)]
struct Linear<const I: usize, const O: usize> {
    weight: [[f32; I]; O],
    bias: [f32; O],
}

impl<const I: usize, const O: usize> Linear<I, O> {
    fn apply(&self, input: &[f32; I]) -> [f32; O] {
        from_fn(|i| {
            self.bias[i]
                + self.weight[i]
                    .iter()
                    .zip(input)
                    .map(|(w, x)| w * x)
                    .sum::<f32>()
        })
    }
}

#[repr(C)]
struct Norm {
    scale: [f32; 128],
    bias: [f32; 128],
}

impl Norm {
    fn residual(&self, x: [f32; 128], y: [f32; 128]) -> [f32; 128] {
        let z: [f32; 128] = from_fn(|i| x[i] + y[i]);
        let mean = z.iter().sum::<f32>() / 128.;
        let variance = z.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 128.;
        let std = (variance + 1e-5).sqrt();
        from_fn(|i| (z[i] - mean) / std * self.scale[i] + self.bias[i])
    }
}

#[repr(C)]
struct Policy {
    position: [[f32; 128]; HISTORY],
    embed: Linear<FEATURES, 128>,
    qkv: Linear<128, 384>,
    project: Linear<128, 128>,
    norm1: Norm,
    expand: Linear<128, 256>,
    contract: Linear<256, 128>,
    norm2: Norm,
    output: Linear<128, 45>,
    local: u32,
    history: u32,
    reference: [f32; 5],
}

#[repr(C)]
struct Regret {
    strength: f32,
    input: Linear<FEATURES, 128>,
    hidden: Linear<128, 128>,
    output: Linear<128, 9>,
}

#[repr(C)]
struct Agent {
    policy: Policy,
    refinements: [Regret; 5],
}

const fn champion() -> Agent {
    let (id, data) = include_bytes!("../../web/public/bots.bin")
        .split_first()
        .unwrap();
    let (base, extra) = data.split_at(16 * size_of::<Policy>());
    let bots = base.as_chunks::<{ size_of::<Policy>() }>().0;
    let refinements = if extra.is_empty() {
        unsafe { std::mem::zeroed() }
    } else {
        let (weights, rest) = extra.as_chunks::<{ size_of::<[Regret; 5]>() }>();
        assert!(rest.is_empty() && weights.len() == 1);
        unsafe { std::mem::transmute(weights[0]) }
    };
    Agent {
        policy: unsafe { std::mem::transmute(bots[*id as usize]) },
        refinements,
    }
}

thread_local! {
    static POLICY: std::cell::RefCell<Agent> = const {
        std::cell::RefCell::new(champion())
    };
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Difficulty {
    Easy,
    Medium,
    Hard,
}

use Difficulty::*;

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn policy_ptr() -> *mut u8 {
    POLICY.with(|policy| policy.as_ptr().cast())
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn policy_len() -> usize {
    size_of::<Policy>()
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn agent_len() -> usize {
    size_of::<Agent>()
}

fn softmax<const N: usize>(x: [f32; N]) -> [f32; N] {
    let peak = x.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let weights = x.map(|v| (v - peak).exp());
    let sum = weights.iter().sum::<f32>();
    weights.map(|v| v / sum)
}

impl Difficulty {
    fn weights(self, head: usize, scores: [f32; 9], draw_ticks: u32) -> [f32; 9] {
        let (rank, max_gap, spread) = match (self, head) {
            (Easy, 2) => (1, 0.6, 0.22),
            (Medium, 2) => (0, 0., 0.14),
            (Easy, 3 | 4) => (2, 3.75, 2.5),
            (Medium, 3 | 4) => (0, 0., 2.5),
            _ => return softmax(scores),
        };
        let mut ranked = scores;
        ranked.sort_unstable_by(|a, b| b.total_cmp(a));
        let target = ranked[rank].max(ranked[0] - max_gap);
        let mut weights = softmax(scores.map(|score| {
            let tail = (ranked[0] - score - 6.).max(0.);
            -((score - target) / spread).powi(2) - 3. * tail * tail
        }));
        if head == 2 && draw_ticks > 0 {
            let release = (draw_ticks as f32 / DRAW_TICKS as f32).powf(2.5);
            weights[0] += (weights[1] + weights[2]) * (1. - release);
            weights[1] *= release;
            weights[2] *= release;
        }
        weights
    }
}

impl Policy {
    fn logits(&self, frames: &[Observation; HISTORY]) -> [f32; 45] {
        let first = HISTORY - (self.history as usize).clamp(1, HISTORY);
        let mut qkv = [[0.; 384]; HISTORY];
        let mut last = [0.; 128];
        for t in first..HISTORY {
            let x = self.embed.apply(&frames[t]);
            last = from_fn(|i| x[i] + self.position[t][i]);
            qkv[t] = self.qkv.apply(&last);
        }
        let mut context = [0.; 128];
        for start in (0..128).step_by(32) {
            let mut scores = [f32::NEG_INFINITY; HISTORY];
            for t in first..HISTORY {
                scores[t] = (start..start + 32)
                    .map(|i| qkv[LAST][i] * qkv[t][128 + i])
                    .sum::<f32>()
                    / 32f32.sqrt();
            }
            let weights = softmax(scores);
            for i in start..start + 32 {
                context[i] = (first..HISTORY).map(|t| weights[t] * qkv[t][256 + i]).sum();
            }
        }
        let x = self.norm1.residual(last, self.project.apply(&context));
        let hidden = self.expand.apply(&x).map(|v| v.max(0.));
        let out = self.norm2.residual(x, self.contract.apply(&hidden));
        self.output.apply(&out)
    }
}

impl Agent {
    fn logits(&self, frames: &[Observation; HISTORY]) -> [f32; 45] {
        let mut logits = self.policy.logits(frames);
        for ((net, head), valid) in self
            .refinements
            .iter()
            .zip(logits.chunks_exact_mut(9))
            .zip(HEADS)
        {
            if net.strength == 0. {
                continue;
            }
            let x = net.input.apply(&frames[LAST]).map(|v| v.max(0.));
            let hidden = net.hidden.apply(&x).map(|v| v.max(0.));
            let regret = net.output.apply(&hidden).map(|v| 1. / (1. + (-v).exp()));
            let peak = regret[..valid].iter().copied().fold(0., f32::max);
            for (logit, penalty) in head[..valid].iter_mut().zip(regret) {
                *logit = *logit * (1. - peak) - net.strength * penalty;
            }
        }
        logits
    }
}

pub(super) struct Bot {
    difficulty: Difficulty,
    frames: [Observation; HISTORY],
    rng: Random,
    seed: u32,
    action: Action,
    redraw: bool,
    shots: u32,
    draw_after: u32,
    movement: [u8; 2],
    next_move: u32,
    leaving_wall: bool,
}

impl Bot {
    pub(super) fn new(seed: u32, difficulty: Difficulty) -> Self {
        Self {
            difficulty,
            frames: [[0.; FEATURES]; HISTORY],
            seed,
            rng: Random((seed ^ 0xbc8ec817).max(1)),
            action: Action::default(),
            redraw: false,
            shots: 0,
            draw_after: 0,
            movement: [0; 2],
            next_move: 0,
            leaving_wall: false,
        }
    }

    fn observation(&self, game: &Duel, local: bool) -> Observation {
        let visible = |shot: u32| match self.difficulty {
            Easy => false,
            Medium => {
                Random(self.seed.wrapping_add(shot.wrapping_mul(0x9e3779b9))).next() < 1 << 31
            }
            Hard => true,
        };
        let mut obs = observe_with_arrows(game, 1, local, |arrow| visible(arrow.shot));
        if self.difficulty != Hard && local {
            obs[12..14].fill(0.);
        }
        if !visible(game.players[0].shots + 1) {
            obs[18] = 0.;
        }
        obs
    }

    fn steady_movement(&mut self, game: &Duel, decision: &mut Decision) {
        let age = self.frames[LAST][33];
        if game.ticks >= self.next_move || (age > 0. && age * 8. <= DECISION_TICKS as f32) {
            let pause = if self.difficulty == Easy { 2 } else { 1 };
            if age == 0. && self.rng.next() < u32::MAX / 3 * pause {
                self.movement = [4, 0];
            } else {
                self.movement.copy_from_slice(&decision[..2]);
            }
            self.next_move = game.ticks + 5 * DECISION_TICKS;
        }
        decision[..2].copy_from_slice(&self.movement);
    }

    fn steer_from_wall(&mut self, pos: Vec3) {
        let clearance = (WIDTH - pos.0.abs()).min(DEPTH - pos.2.abs()) - RADIUS;
        self.leaving_wall = clearance < if self.leaving_wall { 3. } else { 1. };
        if self.leaving_wall && self.frames[LAST][33] == 0. {
            let (sin, cos) = self.action.yaw.sin_cos();
            let distance = pos.0.hypot(pos.2);
            self.action.forward = (pos.0 * sin + pos.2 * cos) / distance;
            self.action.right = (pos.2 * sin - pos.0 * cos) / distance;
        }
    }

    pub(super) fn act(&mut self, game: &Duel) -> Action {
        if game.ticks.is_multiple_of(DECISION_TICKS) {
            let logits = POLICY.with_borrow(|agent| {
                let obs = self.observation(game, agent.policy.local != 0);
                if game.ticks == 0 {
                    self.frames.fill(obs);
                } else {
                    self.frames.rotate_left(1);
                    self.frames[LAST] = obs;
                }
                agent.logits(&self.frames)
            });
            let scores = logits.as_chunks::<9>().0;
            let mut decision: Decision = from_fn(|head| {
                let weights =
                    self.difficulty
                        .weights(head, scores[head], game.players[1].draw_ticks);
                let mut roll = self.rng.next() as f64 / 4294967296.;
                let mut last = 0;
                for (i, p) in weights.into_iter().enumerate() {
                    if p > 0. {
                        last = i as u8;
                    }
                    roll -= p as f64;
                    if roll < 0. {
                        break;
                    }
                }
                last
            });
            if self.difficulty != Hard {
                self.steady_movement(game, &mut decision);
            }
            self.action = decode(game, 1, decision);
            if self.difficulty != Hard {
                self.steer_from_wall(game.players[1].pos);
            }
            self.redraw = decision[2] != 2;
        } else {
            self.action.draw = self.redraw;
        }
        if self.shots != game.players[1].shots {
            self.shots = game.players[1].shots;
            self.draw_after = game.ticks
                + match self.difficulty {
                    Easy => 2 * HZ,
                    Medium => HZ / 10,
                    Hard => 0,
                };
        }
        self.action.draw &= game.ticks >= self.draw_after;
        self.action
    }
}

#[test]
fn steers_inward_at_every_wall_without_changing_aim() {
    let mut bot = Bot::new(7, Medium);
    for x in [-WIDTH + RADIUS, WIDTH - RADIUS] {
        for z in [-DEPTH + RADIUS, DEPTH - RADIUS] {
            let pos = Vec3(x, 0., z);
            bot.action.yaw = 1.2;
            bot.steer_from_wall(pos);
            let (sin, cos) = bot.action.yaw.sin_cos();
            assert!(x * (bot.action.right * cos - bot.action.forward * sin) < 0.);
            assert!(z * (-bot.action.right * sin - bot.action.forward * cos) < 0.);
            assert_eq!(bot.action.yaw, 1.2);
            bot.steer_from_wall(Vec3::default());
            assert!(!bot.leaving_wall);
        }
    }
}

#[test]
fn medium_sees_the_draw_and_arrow_together() {
    let bot = Bot::new(7, Medium);
    let mut seen = 0;
    for shot in 0..16 {
        let mut game = Duel::default();
        game.players[0].shots = shot;
        game.players[0].draw_ticks = DRAW_TICKS;
        let draw = bot.observation(&game, true)[18] > 0.;
        game.step([Action::default(); 2]);
        assert_eq!(bot.observation(&game, true)[33] > 0., draw);
        seen += draw as usize;
    }
    assert!(seen > 0 && seen < 16);
}

#[test]
fn wall_steering_yields_to_a_dodge_then_resumes() {
    let mut bot = Bot::new(7, Medium);
    let pos = Vec3(WIDTH - RADIUS, 0., 0.);
    bot.steer_from_wall(pos);
    bot.action.forward = 1.;
    bot.action.right = 0.;
    bot.frames[LAST][33] = 1. / 8.;
    bot.steer_from_wall(pos);
    assert_eq!((bot.action.forward, bot.action.right), (1., 0.));
    bot.frames[LAST][33] = 0.;
    bot.steer_from_wall(pos);
    assert!(bot.action.right < 0.);
}

#[test]
fn visible_arrow_interrupts_a_movement_pause() {
    let mut bot = Bot::new(7, Medium);
    bot.rng = Random(1);
    let mut game = Duel::default();
    bot.steady_movement(&game, &mut [3, 0, 0, 0, 0]);
    game.ticks = 4 * DECISION_TICKS;
    let mut next = [5, 2, 1, 3, 4];
    bot.steady_movement(&game, &mut next);
    assert_eq!(next, [4, 0, 1, 3, 4]);
    bot.frames[LAST][33] = 1. / 8.;
    next[0] = 5;
    bot.steady_movement(&game, &mut next);
    assert_eq!(next[0], 5);
}

#[test]
fn cooldown_delays_redrawing_after_each_shot() {
    for (level, delay) in [(Easy, 40), (Medium, 2), (Hard, 0)] {
        let mut bot = Bot::new(1, level);
        let mut game = Duel::default();
        for ready in [50, 101] {
            game.players[1].shots += 1;
            for tick in ready - delay..=ready {
                game.ticks = tick;
                bot.redraw = true;
                assert_eq!(bot.act(&game).draw, tick == ready);
            }
        }
    }
}

#[test]
fn difficulty_only_changes_aim_and_bow_sampling() {
    let scores = [8., 6., 4., 2., 0., -1., -2., -3., -4.];
    for head in 0..5 {
        assert_eq!(Hard.weights(head, scores, 1), softmax(scores));
    }
    for level in [Easy, Medium] {
        for head in 0..2 {
            assert_eq!(level.weights(head, scores, 1), softmax(scores));
        }
        let aim = level.weights(3, scores, 0);
        assert_eq!(aim, level.weights(4, scores, 0));
        assert!(aim[4] < 0.01);
        assert_eq!(level.weights(3, [2.; 9], 0), [1. / 9.; 9]);
        let isolated = [12., 4., 3., 2., 1., 0., -1., -2., -3.];
        assert!(level.weights(3, isolated, 0)[0] > 0.99);
    }
    assert!(Easy.weights(3, scores, 0)[2] > Easy.weights(3, scores, 0)[0]);
    assert!(Medium.weights(3, scores, 0)[0] > Medium.weights(3, scores, 0)[2]);
}

#[test]
fn bow_release_chance_increases_smoothly_with_draw() {
    let mut scores = [-1e9; 9];
    scores[..3].copy_from_slice(&[4., 3.5, 2.]);
    assert!(Easy.weights(2, scores, DRAW_TICKS)[1] > 0.8);
    assert!(Medium.weights(2, scores, DRAW_TICKS)[0] > 0.99);
    scores[1] = scores[0];
    for level in [Easy, Medium] {
        let mut previous = 0.;
        for ticks in 1..=DRAW_TICKS {
            let weights = level.weights(2, scores, ticks);
            assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
            assert!(weights[1] > previous);
            assert!(weights[2] < 0.0001);
            assert_eq!(weights[3..], [0.; 6]);
            previous = weights[1];
        }
        assert_eq!(previous, 0.5);
    }
}

#[test]
fn exported_policy_matches_pytorch() {
    let frames =
        from_fn(|t| from_fn(|i| (t * FEATURES + i) as f32 * 2. / (HISTORY * FEATURES) as f32 - 1.));
    POLICY.with_borrow(|agent| {
        let result = agent.logits(&frames);
        for (i, expected) in [6, 9, 18, 30, 38].into_iter().zip(agent.policy.reference) {
            assert!((result[i] - expected).abs() < 1e-4, "{i} {}", result[i]);
        }
    });
}

#[test]
fn bot_remembers_the_last_34_decisions() {
    let mut bot = Bot::new(7, Hard);
    let mut game = Duel::default();
    let mut expected = Vec::new();
    for tick in 0..(HISTORY as u32 + 2) * DECISION_TICKS {
        if tick.is_multiple_of(DECISION_TICKS) {
            expected.push(observe(&game, 1, true));
        }
        bot.act(&game);
        if tick == 0 {
            assert_eq!(bot.frames, [expected[0]; HISTORY]);
        }
        let mut player = Action::default();
        player.right = if tick < 40 { 1. } else { -1. };
        game.advance([player, Action::default()], false);
    }
    assert_eq!(bot.frames, expected[2..]);
}
