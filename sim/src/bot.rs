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

const fn champion() -> Policy {
    let (id, data) = include_bytes!("../../web/public/bots.bin")
        .split_first()
        .unwrap();
    let (bots, extra) = data.as_chunks::<{ size_of::<Policy>() }>();
    assert!(extra.is_empty() && bots.len() == 16);
    unsafe { std::mem::transmute(bots[*id as usize]) }
}

thread_local! {
    static POLICY: std::cell::RefCell<Policy> = const {
        std::cell::RefCell::new(champion())
    };
}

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

fn softmax<const N: usize>(x: [f32; N]) -> [f32; N] {
    let peak = x.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let weights = x.map(|v| (v - peak).exp());
    let sum = weights.iter().sum::<f32>();
    weights.map(|v| v / sum)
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

pub(super) struct Bot {
    frames: [Observation; HISTORY],
    rng: Random,
    action: Action,
    redraw: bool,
}

impl Bot {
    pub(super) fn new(seed: u32) -> Self {
        Self {
            frames: [[0.; FEATURES]; HISTORY],
            rng: Random((seed ^ 0xbc8ec817).max(1)),
            action: Action::default(),
            redraw: false,
        }
    }

    pub(super) fn act(&mut self, game: &Duel) -> Action {
        if game.ticks.is_multiple_of(DECISION_TICKS) {
            let logits = POLICY.with_borrow(|policy| {
                let obs = observe(game, 1, policy.local != 0);
                if game.ticks == 0 {
                    self.frames.fill(obs);
                } else {
                    self.frames.rotate_left(1);
                    self.frames[LAST] = obs;
                }
                policy.logits(&self.frames)
            });
            let decision: Decision = from_fn(|head| {
                let mut roll = self.rng.next() as f64 / 4294967296.;
                let probs = softmax(logits.as_chunks::<9>().0[head]);
                let mut last = 0;
                for (i, p) in probs.into_iter().enumerate() {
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
            self.action = decode(game, 1, decision);
            self.redraw = decision[2] != 2;
        } else {
            self.action.draw = self.redraw;
        }
        self.action
    }
}

#[test]
fn exported_policy_matches_pytorch() {
    let frames =
        from_fn(|t| from_fn(|i| (t * FEATURES + i) as f32 * 2. / (HISTORY * FEATURES) as f32 - 1.));
    POLICY.with_borrow(|policy| {
        let result = policy.logits(&frames);
        for (i, expected) in [6, 9, 18, 30, 38].into_iter().zip(policy.reference) {
            assert!((result[i] - expected).abs() < 1e-4, "{i} {}", result[i]);
        }
    });
}

#[test]
fn bot_remembers_the_last_34_decisions() {
    let mut bot = Bot::new(7);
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

#[test]
fn trained_bot_defeats_stationary_archer() {
    let mut wins = 0;
    for seed in 1..=16 {
        let mut game = Duel {
            rng: Random(seed),
            ..Duel::default()
        };
        let mut bot = Bot::new(seed);
        while !game.finished() && game.ticks < HZ * 12 {
            let player = Action {
                draw: game.ticks >= 2 * HZ,
                ..Action::default()
            };
            game.step([player, bot.act(&game)]);
        }
        wins += u32::from(game.finished());
    }
    assert!(wins >= 14, "{wins} wins");
}
