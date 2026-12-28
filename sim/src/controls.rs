use super::*;
use std::f32::consts::FRAC_PI_2;

pub(super) const HEADS: [usize; 5] = [9, 3, 3, 9, 9];
pub(super) type Decision = [u8; 5];
pub(super) const FEATURES: usize = 34;
pub(super) type Observation = [f32; FEATURES];

#[cfg(any(not(target_arch = "wasm32"), test))]
pub(super) fn observe(game: &Duel, side: usize, local: bool) -> Observation {
    observe_with_arrows(game, side, local, |_| true)
}

pub(super) fn observe_with_arrows(
    game: &Duel,
    side: usize,
    local: bool,
    visible: impl Fn(&Arrow) -> bool,
) -> Observation {
    let mut obs = [0.; FEATURES];
    let me = game.players[side];
    let enemy = game.players[1 - side];
    let Vec3(x, y, z) = enemy.pos - me.pos;
    let d = x.hypot(z).max(0.001);
    let (fx, fz) = if x == 0. && z == 0. {
        (0., -1.)
    } else {
        (x / d, z / d)
    };
    let project = |v: Vec3| Vec3(fx * v.2 - fz * v.0, v.1, fx * v.0 + fz * v.2);
    let players = [(me, d / 16., 1.), (enemy, y, -1.)];
    for (out, (p, offset, sign)) in obs.as_chunks_mut::<11>().0.iter_mut().zip(players) {
        let movement = if local {
            let facing = project(p.facing * sign);
            out[..3].copy_from_slice(&[offset, facing.0.atan2(facing.2), p.pitch]);
            project(p.movement)
        } else {
            out[..3].copy_from_slice(&[p.pos.0 / WIDTH, p.pos.1, p.pos.2 / DEPTH]);
            p.movement
        };
        out[3..].copy_from_slice(&[
            movement.0 * 4.,
            movement.1 * 2.,
            movement.2 * 4.,
            p.health as f32 / 20.,
            p.draw_ticks as f32 / DRAW_TICKS as f32,
            p.grounded as u8 as f32,
            p.hurt as f32 / 10.,
            p.sneaking as u8 as f32,
        ]);
    }
    let arrow = game
        .arrows
        .iter()
        .filter(|a| a.state == 1 && a.owner != side && a.in_arena() && visible(a))
        .min_by_key(|a| a.age);
    if local {
        let wall = |dx: f32, dz: f32| {
            let axis = |pos: f32, dir: f32, limit: f32| {
                if dir == 0. {
                    f32::INFINITY
                } else {
                    (limit - RADIUS - dir.signum() * pos) / dir.abs()
                }
            };
            axis(me.pos.0, dx, WIDTH).min(axis(me.pos.2, dz, DEPTH)) / 16.
        };
        obs[22..26].copy_from_slice(&[wall(fx, fz), wall(-fx, -fz), wall(-fz, fx), wall(fz, -fx)]);
        if let Some(a) = arrow {
            let p = project(a.pos - me.pos);
            let v = project(a.velocity);
            obs[26..32].copy_from_slice(&[
                p.0 / 16.,
                p.1 / 4.,
                p.2 / 16.,
                v.0 / 3.,
                v.1 / 3.,
                v.2 / 3.,
            ]);
        }
    } else {
        let lateral = |p: Archer| (x * p.movement.2 - z * p.movement.0) * 4. / d;
        obs[22..27].copy_from_slice(&[d / 16., fx, fz, lateral(me), lateral(enemy)]);
        if let Some(a) = arrow {
            let Vec3(x, y, z) = a.pos - me.pos;
            obs[27..32].copy_from_slice(&[
                x / 16.,
                y / 4.,
                z / 16.,
                a.velocity.0 / 3.,
                a.velocity.2 / 3.,
            ]);
        }
    }
    obs[32] = game.ticks as f32 / (120 * HZ) as f32;
    obs[33] = arrow.map_or(0., |a| a.age.min(8) as f32 / 8.);
    obs
}

pub(super) fn decode(
    game: &Duel,
    side: usize,
    [movement, stance, bow, yaw, pitch]: Decision,
) -> Action {
    const LIMIT: f32 = 70_f32.to_radians();
    const YAW: [f32; 9] = [-0.13, -0.06, -0.025, 0., 0.025, 0.06, 0.13, -LIMIT, LIMIT];
    const PITCH: [f32; 9] = [-0.12, -0.06, 0., 0.04, 0.08, 0.14, 0.23, -LIMIT, LIMIT];
    let me = game.players[side];
    let Vec3(x, y, z) = game.players[1 - side].pos - me.pos;
    let yaw_offset = YAW[yaw.min(8) as usize];
    let pitch_offset = PITCH[pitch.min(8) as usize];
    let elevation =
        (y + HEIGHT / 2. - EYE + 0.1 + if stance == 2 { 0.35 } else { 0. }).atan2(x.hypot(z));
    Action {
        forward: (movement / 3) as f32 - 1.,
        right: (movement % 3) as f32 - 1.,
        jump: stance == 1,
        sneak: stance == 2,
        sprint: true,
        draw: bow == 0,
        yaw: (-x).atan2(-z) + if bow == 0 { 0. } else { yaw_offset },
        pitch: (elevation + pitch_offset).clamp(-FRAC_PI_2, FRAC_PI_2),
    }
}
