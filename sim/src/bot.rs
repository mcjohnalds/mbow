use super::{controls::*, *};
use std::array::from_fn;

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
    scale: [f32; 64],
    bias: [f32; 64],
}

impl Norm {
    fn residual(&self, x: [f32; 64], y: [f32; 64]) -> [f32; 64] {
        let z: [f32; 64] = from_fn(|i| x[i] + y[i]);
        let mean = z.iter().sum::<f32>() / 64.;
        let variance = z.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 64.;
        let std = (variance + 1e-5).sqrt();
        from_fn(|i| (z[i] - mean) / std * self.scale[i] + self.bias[i])
    }
}

#[repr(C)]
struct Policy {
    position: [[f32; 64]; 4],
    embed: Linear<32, 64>,
    qkv: Linear<64, 192>,
    project: Linear<64, 64>,
    norm1: Norm,
    expand: Linear<64, 128>,
    contract: Linear<128, 64>,
    norm2: Norm,
    output: Linear<64, 45>,
    local: u32,
    reference: [f32; 5],
}

thread_local! {
    static POLICY: std::cell::RefCell<Policy> = const {
        std::cell::RefCell::new(unsafe { std::mem::transmute(*include_bytes!("policy.bin")) })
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
    fn logits(&self, frames: &[Observation; 4]) -> [f32; 45] {
        let tokens: [[f32; 64]; 4] = from_fn(|t| {
            let x = self.embed.apply(&frames[t]);
            from_fn(|i| x[i] + self.position[t][i])
        });
        let qkv = tokens.map(|x| self.qkv.apply(&x));
        let mut context = [0.; 64];
        for start in (0..64).step_by(16) {
            let scores: [f32; 4] = from_fn(|t| {
                (start..start + 16)
                    .map(|i| qkv[3][i] * qkv[t][64 + i])
                    .sum::<f32>()
                    / 4.
            });
            let weights = softmax(scores);
            for i in start..start + 16 {
                context[i] = (0..4).map(|t| weights[t] * qkv[t][128 + i]).sum();
            }
        }
        let x = self.norm1.residual(tokens[3], self.project.apply(&context));
        let hidden = self.expand.apply(&x).map(|v| v.max(0.));
        let out = self.norm2.residual(x, self.contract.apply(&hidden));
        self.output.apply(&out)
    }
}

pub(super) struct Bot {
    frames: [Observation; 4],
    rng: Random,
    action: Action,
    redraw: bool,
}

impl Bot {
    pub(super) fn new(seed: u32) -> Self {
        Self {
            frames: [[0.; 32]; 4],
            rng: Random((seed ^ 0xbc8ec817).max(1)),
            action: Action::default(),
            redraw: false,
        }
    }

    pub(super) fn act(&mut self, game: &Duel) -> Action {
        if game.ticks.is_multiple_of(3) {
            let logits = POLICY.with_borrow(|policy| {
                let obs = observe(game, 1, policy.local != 0);
                if game.ticks == 0 {
                    self.frames.fill(obs);
                } else {
                    self.frames.rotate_left(1);
                    self.frames[3] = obs;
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
    let frames = from_fn(|t| from_fn(|i| (t * 32 + i) as f32 / 64. - 1.));
    POLICY.with_borrow(|policy| {
        let result = policy.logits(&frames);
        for (i, expected) in [6, 9, 18, 30, 38].into_iter().zip(policy.reference) {
            assert!((result[i] - expected).abs() < 1e-4, "{i} {}", result[i]);
        }
    });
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
