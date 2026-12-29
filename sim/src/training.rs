use super::{controls::*, *};
use rayon::prelude::*;

#[unsafe(no_mangle)]
unsafe extern "C" fn create_batch(seeds: *const u32, n: usize) -> *mut Vec<Duel> {
    let seeds = unsafe { std::slice::from_raw_parts(seeds, n) };
    let games = seeds
        .iter()
        .map(|&seed| Duel {
            rng: Random(seed.max(1)),
            ..Duel::default()
        })
        .collect();
    Box::into_raw(Box::new(games))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn free_batch(batch: *mut Vec<Duel>) {
    drop(unsafe { Box::from_raw(batch) });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn step_batch(
    batch: *mut Vec<Duel>,
    decisions: *const Decision,
    out: *mut Observation,
    local_first: bool,
    local_second: bool,
) {
    let games = unsafe { &mut *batch };
    let n = games.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * 2) };
    let decisions =
        (!decisions.is_null()).then(|| unsafe { std::slice::from_raw_parts(decisions, n * 2) });
    let (first, second) = out.split_at_mut(n);
    (games, first, second)
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .for_each(|(i, (game, left, right))| {
            if let Some(input) = decisions.filter(|_| !game.finished()) {
                let pair = [input[i], input[n + i]];
                advance(game, pair);
            }
            *left = observe(game, 0, local_first);
            *right = observe(game, 1, local_second);
        });
}

fn advance(game: &mut Duel, pair: [Decision; 2]) {
    let mut actions = [decode(game, 0, pair[0]), decode(game, 1, pair[1])];
    game.step(actions);
    for side in 0..2 {
        actions[side].draw = pair[side][2] != 2;
    }
    game.step(actions);
    game.step(actions);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn alternatives(
    seeds: *const u32,
    n: usize,
    steps: usize,
    horizon: usize,
    hold: usize,
    side: usize,
    input: *const [Decision; 2],
    output: *mut [[f32; 9]; 5],
) {
    let seeds = unsafe { std::slice::from_raw_parts(seeds, n) };
    let input = unsafe { std::slice::from_raw_parts(input, n * steps) };
    let output = unsafe { std::slice::from_raw_parts_mut(output, n * steps) };
    output
        .par_chunks_mut(steps)
        .enumerate()
        .for_each(|(i, results)| {
            let mut game = Duel {
                rng: Random(seeds[i].max(1)),
                ..Duel::default()
            };
            let tape = &input[i * steps..(i + 1) * steps];
            for (t, out) in results.iter_mut().enumerate() {
                if game.finished() {
                    break;
                }
                let window = &tape[t..(t + horizon).min(steps)];
                for (head, count) in HEADS.into_iter().enumerate() {
                    for choice in 0..count {
                        let mut branch = game.clone();
                        for (k, mut actions) in window.iter().copied().enumerate() {
                            if k < hold {
                                actions[side][head] = choice as u8;
                            }
                            advance(&mut branch, actions);
                        }
                        let [me, other] = [side, 1 - side].map(|j| branch.players[j].health as f32);
                        out[head][choice] = (me - other) / 20.;
                    }
                }
                advance(&mut game, tape[t]);
            }
        });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn successors(
    seeds: *const u32,
    n: usize,
    steps: usize,
    side: usize,
    input: *const [Decision; 2],
    ticks: *const [i64; 2],
    samples: usize,
    output: *mut [Observation; 2],
) {
    let seeds = unsafe { std::slice::from_raw_parts(seeds, n) };
    let input = unsafe { std::slice::from_raw_parts(input, n * steps) };
    let ticks = unsafe { std::slice::from_raw_parts(ticks, n * samples) };
    let width = HEADS.iter().sum::<usize>();
    let output = unsafe { std::slice::from_raw_parts_mut(output, n * samples * width) };
    output
        .par_chunks_mut(samples * width)
        .enumerate()
        .for_each(|(i, out)| {
            let mut game = Duel {
                rng: Random(seeds[i].max(1)),
                ..Duel::default()
            };
            let tape = &input[i * steps..(i + 1) * steps];
            let mut t = 0;
            for (j, row) in out.chunks_mut(width).enumerate() {
                let [tick, end] = ticks[i * samples + j].map(|v| v as usize);
                while t < tick {
                    advance(&mut game, tape[t]);
                    t += 1;
                }
                let mut index = 0;
                for (head, count) in HEADS.into_iter().enumerate() {
                    for choice in 0..count {
                        let mut branch = game.clone();
                        let mut pair = tape[t];
                        pair[side][head] = choice as u8;
                        advance(&mut branch, pair);
                        for &next in &tape[t + 1..end] {
                            if branch.finished() {
                                break;
                            }
                            advance(&mut branch, next);
                        }
                        row[index] = [side, 1 - side].map(|player| observe(&branch, player, true));
                        index += 1;
                    }
                }
            }
        });
}
