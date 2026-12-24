use super::*;

type Decision = [u8; 5];
type Observation = [f32; 32];

fn observe(game: &Duel, side: usize) -> Observation {
    let mut obs = [0.; 32];
    let me = game.players[side];
    let enemy = game.players[1 - side];
    for (out, p) in obs.as_chunks_mut::<11>().0.iter_mut().zip([me, enemy]) {
        out.copy_from_slice(&[
            p.pos.0 / WIDTH,
            p.pos.1,
            p.pos.2 / DEPTH,
            p.movement.0 * 4.,
            p.movement.1 * 2.,
            p.movement.2 * 4.,
            p.health as f32 / 20.,
            p.draw_ticks as f32 / DRAW_TICKS as f32,
            p.grounded as u8 as f32,
            p.hurt as f32 / 10.,
            p.sneaking as u8 as f32,
        ]);
    }
    let Vec3(x, _, z) = enemy.pos - me.pos;
    let d = x.hypot(z).max(0.001);
    let lateral = |p: Archer| (x * p.movement.2 - z * p.movement.0) * 4. / d;
    obs[22..27].copy_from_slice(&[d / 16., x / d, z / d, lateral(me), lateral(enemy)]);
    if let Some(arrow) = game
        .arrows
        .iter()
        .filter(|a| a.state == 1 && a.owner != side)
        .min_by_key(|a| a.age)
    {
        let Vec3(x, y, z) = arrow.pos - me.pos;
        obs[27..].copy_from_slice(&[
            x / 16.,
            y / 4.,
            z / 16.,
            arrow.velocity.0 / 3.,
            arrow.velocity.2 / 3.,
        ]);
    }
    obs
}

fn decode(game: &Duel, side: usize, [movement, stance, bow, yaw, pitch]: Decision) -> Action {
    let me = game.players[side];
    let Vec3(x, y, z) = game.players[1 - side].pos - me.pos;
    let yaw_offset = [-0.13, -0.06, -0.025, 0., 0.025, 0.06, 0.13][yaw.min(6) as usize];
    let pitch_offset = [-0.12, -0.06, 0., 0.04, 0.08, 0.14, 0.23][pitch.min(6) as usize];
    Action {
        forward: (movement / 3) as f32 - 1.,
        right: (movement % 3) as f32 - 1.,
        jump: stance == 1,
        sneak: stance == 2,
        sprint: true,
        draw: bow == 0,
        yaw: (-x).atan2(-z) + if bow == 0 { 0. } else { yaw_offset },
        pitch: (y + HEIGHT / 2. - EYE + 0.1 + if stance == 2 { 0.35 } else { 0. })
            .atan2(x.hypot(z))
            + pitch_offset,
    }
}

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
) {
    let games = unsafe { &mut *batch };
    let n = games.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * 2) };
    let decisions =
        (!decisions.is_null()).then(|| unsafe { std::slice::from_raw_parts(decisions, n * 2) });
    for (i, game) in games.iter_mut().enumerate() {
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
        out[i] = observe(game, 0);
        out[n + i] = observe(game, 1);
    }
}
