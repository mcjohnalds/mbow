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
                let mut actions = [decode(game, 0, pair[0]), decode(game, 1, pair[1])];
                game.step(actions);
                for side in 0..2 {
                    actions[side].draw = pair[side][2] != 2;
                }
                game.step(actions);
                game.step(actions);
            }
            *left = observe(game, 0, local_first);
            *right = observe(game, 1, local_second);
        });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn trajectory_frame(
    batch: *const Vec<Duel>,
    side: usize,
    out: *mut [[f32; 9]; 2],
) {
    let games = unsafe { &*batch };
    let out = unsafe { std::slice::from_raw_parts_mut(out, games.len()) };
    let sign = if side == 0 { 1. } else { -1. };
    for (game, frame) in games.iter().zip(out) {
        for (state, i) in frame.iter_mut().zip([side, 1 - side]) {
            let p = &game.players[i];
            let (v, age) = game.last_shot[i].map_or((Vec3::default(), -1.), |(v, tick)| {
                (v, (game.ticks - tick) as f32 / HZ as f32)
            });
            *state = [
                sign * p.pos.0 / WIDTH,
                p.pos.1,
                sign * p.pos.2 / DEPTH,
                p.draw_ticks as f32 / DRAW_TICKS as f32,
                p.health as f32 / 20.,
                sign * v.0 / 3.,
                v.1 / 3.,
                sign * v.2 / 3.,
                age,
            ];
        }
    }
}
