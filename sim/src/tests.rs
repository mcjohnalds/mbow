use super::*;

const IDLE: Action = Action {
    forward: 0.,
    right: 0.,
    yaw: 0.,
    pitch: 0.,
    sprint: false,
    jump: false,
    draw: false,
    sneak: false,
};

fn run(g: &mut Duel, a: Action, ticks: u32) {
    for _ in 0..ticks {
        g.step([a, IDLE]);
    }
}

#[test]
fn short_draw_does_not_fire() {
    let mut g = Duel::default();
    run(&mut g, Action { draw: true, ..IDLE }, 2);
    run(&mut g, IDLE, 120);
    assert_eq!(g.players[0].shots, 0);
}

#[test]
fn charged_hits_end_round() {
    let mut g = Duel::default();
    for _ in 0..4 {
        let hp = g.players[1].health;
        run(&mut g, Action { draw: true, ..IDLE }, HZ);
        run(
            &mut g,
            Action {
                pitch: 0.05,
                ..IDLE
            },
            20,
        );
        assert!((hp.saturating_sub(10)..=hp.saturating_sub(6)).contains(&g.players[1].health));
        if g.finished() {
            break;
        }
    }
    assert!(g.finished());

    let ticks = g.ticks;
    run(&mut g, IDLE, 30);
    assert_eq!(ticks, g.ticks);
}

#[test]
fn arrows_pass_through_either_winner_and_land_after_the_duel() {
    for winner in 0..2 {
        let mut g = Duel::default();
        let loser = 1 - winner;
        let death_pos = g.players[loser].pos;
        g.players[loser].health = 0;
        g.players[loser].draw_ticks = DRAW_TICKS;
        g.players[winner].health = 1;
        g.players[winner].pos = Vec3::default();
        g.next = 1;
        g.arrows[0] = Arrow {
            owner: loser,
            state: 1,
            pos: Vec3(0., 1., 1.),
            velocity: Vec3(0., -0.5, -2.),
            ..Arrow::default()
        };
        let movement = Action { right: 1., ..IDLE };
        let draw = Action {
            draw: true,
            ..movement
        };
        g.advance([draw; 2], false);
        assert!(g.players[winner].pos.0 > 0.);
        assert_eq!(g.players[winner].health, 1);
        assert_eq!(g.arrows[0].pos, Vec3(0., 0.5, -1.));
        for _ in 1..DRAW_TICKS {
            g.advance([draw; 2], false);
        }
        g.advance([movement; 2], false);
        assert_eq!(g.arrows[0].state, 2);
        assert_eq!(g.players[loser].pos, death_pos);
        assert_eq!(g.players[loser].shots, 0);
        assert_eq!(g.players[winner].shots, 1);
        assert_eq!(g.arrows[1].owner, winner);
        assert_eq!(g.arrows[1].state, 1);
    }
}

#[test]
fn missed_shots_keep_flying_beyond_the_arena() {
    for velocity in [Vec3(2., 0., 0.), Vec3(0., 0., -2.)] {
        let mut g = Duel::default();
        g.arrows[0] = Arrow {
            state: 1,
            pos: Vec3(0., 6., 0.),
            velocity,
            ..Arrow::default()
        };
        run(&mut g, IDLE, 10);
        let arrow = g.arrows[0];
        assert!(!arrow.in_arena());
        assert_eq!(arrow.state, 1);
        assert_eq!(&controls::observe(&g, 1, true)[26..32], &[0.; 6]);
        run(&mut g, IDLE, 10);
        assert_eq!(g.arrows[0].state, 2);
        assert!(g.arrows[0].pos.1.abs() < 0.001);
    }
}

#[test]
fn arrow_drops_and_sticks() {
    let mut g = Duel::default();
    run(&mut g, Action { draw: true, ..IDLE }, 8);
    run(&mut g, IDLE, 60);
    assert_eq!(g.arrows[0].state, 2);
    assert!(g.arrows[0].pos.1.abs() < 0.001);
    assert_eq!(g.players[1].health, 20);
}

#[test]
fn walking_sprinting_and_drawing() {
    for (sprint, draw, expected) in [
        (false, false, 4.32),
        (true, false, 5.61),
        (true, true, 0.86),
    ] {
        let mut g = Duel::default();
        let a = Action {
            forward: 1.,
            sprint,
            draw,
            ..IDLE
        };
        run(&mut g, a, 10);
        let start = g.players[0].pos.2;
        run(&mut g, a, HZ);
        assert!((start - g.players[0].pos.2 - expected).abs() < 0.02);
    }
}

#[test]
fn jump_land_and_stop_at_boundary() {
    let mut g = Duel::default();
    run(&mut g, Action { jump: true, ..IDLE }, 6);
    assert!(g.players[0].pos.1 > 1.);
    run(
        &mut g,
        Action {
            forward: -1.,
            sprint: true,
            ..IDLE
        },
        180,
    );
    assert_eq!(g.players[0].pos, Vec3(0., 0., DEPTH - RADIUS));
}

#[test]
fn can_move_away_from_wall_immediately_while_drawing() {
    let mut g = Duel::default();
    run(
        &mut g,
        Action {
            forward: -1.,
            jump: true,
            ..IDLE
        },
        2 * HZ,
    );
    assert_eq!(g.players[0].pos.2, DEPTH - RADIUS);
    run(
        &mut g,
        Action {
            forward: 1.,
            draw: true,
            ..IDLE
        },
        1,
    );
    assert!(g.players[0].pos.2 < DEPTH - RADIUS);
}

#[test]
fn side_wall_preserves_motion_along_it() {
    let mut g = Duel::default();
    g.players[0].pos = Vec3(-WIDTH + RADIUS, 0., 0.);
    run(
        &mut g,
        Action {
            right: -1.,
            forward: 1.,
            ..IDLE
        },
        1,
    );
    assert_eq!(g.players[0].velocity.0, 0.);
    assert!(g.players[0].velocity.2 < 0.);
}

#[test]
fn both_slots_can_shoot() {
    let mut g = Duel::default();
    for _ in 0..HZ {
        g.step([IDLE, Action { draw: true, ..IDLE }]);
    }
    g.step([
        IDLE,
        Action {
            yaw: std::f32::consts::PI,
            pitch: 0.05,
            ..IDLE
        },
    ]);
    run(&mut g, IDLE, 20);
    assert!((10..=14).contains(&g.players[0].health));
}

#[test]
fn full_draw_has_spread_and_variable_critical_damage() {
    let mut rng = Random(4895);
    let mut shooter = Archer::spawn(0.);
    let mut bonuses = [false; 5];
    let mut extremes = (0f32, 0f32);
    for _ in 0..512 {
        shooter.draw_ticks = 20;
        let mut arrow = shooter.shoot(IDLE, 0, &mut rng).unwrap();
        let Vec3(x, y, z) = arrow.velocity;
        for offset in [x, y, z + 3.] {
            assert!(offset.abs() < 0.051683);
        }
        extremes = (extremes.0.min(x), extremes.1.max(x));
        arrow.velocity = Vec3(0., 0., -2.92);
        bonuses[(arrow.damage(&mut rng) - 6) as usize] = true;
        arrow.critical = false;
        assert_eq!(arrow.damage(&mut rng), 6);
    }
    assert!(extremes.0 < -0.035 && extremes.1 > 0.035);
    assert!(bonuses.into_iter().all(|seen| seen));
}

#[test]
fn strafing_and_airborne_shots_inherit_actual_displacement() {
    for jump in [false, true] {
        let mut still = Duel::default();
        let mut moving = Duel::default();
        let draw = Action { draw: true, ..IDLE };
        run(&mut still, draw, 20);
        run(&mut moving, draw, 19);
        let before = moving.players[0].pos;
        run(
            &mut moving,
            Action {
                jump,
                right: 1.,
                ..draw
            },
            1,
        );
        let movement = moving.players[0].pos - before;
        run(&mut moving, IDLE, 1);
        run(&mut still, IDLE, 1);
        let delta = moving.arrows[0].pos - still.arrows[0].pos;
        assert!((delta.0 - 2. * movement.0).abs() < 1e-5);
        assert!((delta.1 - 2. * movement.1).abs() < 1e-5);
    }
}

#[test]
fn diagonal_draw_preserves_each_axis() {
    let mut g = Duel::default();
    run(
        &mut g,
        Action {
            forward: 1.,
            right: 1.,
            draw: true,
            ..IDLE
        },
        1,
    );
    let pos = g.players[0].pos;
    assert!((pos.0 - 0.0196).abs() < 1e-6);
    assert!((SPAWN_Z - pos.2 - 0.0196).abs() < 1e-6);
}

#[test]
fn glancing_hits_gain_margin_until_tick_eight() {
    let b = Archer::spawn(0.).bounds();
    for (age, x, hit) in [
        (2, 0.31, false),
        (3, 0.34, true),
        (4, 0.41, false),
        (8, 0.59, true),
        (12, 0.61, false),
    ] {
        let arrow = Arrow {
            pos: Vec3(x, 1., 1.),
            velocity: Vec3(0., 0., -2.),
            age,
            ..Arrow::default()
        };
        assert_eq!(arrow.contact(b, 2.).is_some(), hit);
        assert!(arrow.contact(b, 0.1).is_none());
    }
}

#[test]
fn stronger_hit_during_cooldown_only_adds_excess_damage() {
    let mut g = Duel::default();
    let dir = Vec3(1., 0., 0.);
    let target = &mut g.players[1];
    target.velocity = Vec3(0.2, 0., 0.1);
    assert!(target.hit(4, dir));
    assert_eq!(target.velocity, Vec3(0.5, 0.4, 0.05));
    run(&mut g, IDLE, 9);
    let airborne = g.players[1].velocity;
    assert!(!g.players[1].hit(4, dir));
    assert!(g.players[1].hit(7, dir));
    assert_eq!(g.players[1].health, 13);
    assert_eq!(g.players[1].velocity, airborne);
    run(&mut g, IDLE, 1);
    let vertical = g.players[1].velocity.1;
    assert!(!g.players[1].grounded);
    assert!(g.players[1].hit(5, dir));
    assert_eq!(g.players[1].health, 8);
    assert_eq!(g.players[1].velocity.1, vertical);
}

#[test]
fn aim_offsets_reach_seventy_degrees_on_both_axes() {
    let mut game = Duel::default();
    game.players[1].pos = Vec3(3., 1., 8.);
    let center = controls::decode(&game, 0, [4, 0, 1, 3, 2]);
    for (index, degrees) in [(7, -70.), (8, 70.)] {
        let aim = controls::decode(&game, 0, [4, 0, 1, index, index]);
        assert!(((aim.yaw - center.yaw).to_degrees() - degrees).abs() < 0.001);
        assert!(((aim.pitch - center.pitch).to_degrees() - degrees).abs() < 0.001);
    }
}

#[test]
fn two_latest_visible_enemy_arrows_survive_slot_wraparound() {
    let mut game = Duel::default();
    game.next = SLOTS - 1;
    for ticks in [DRAW_TICKS, 3, 3] {
        run(&mut game, Action { draw: true, ..IDLE }, ticks);
        run(
            &mut game,
            Action {
                pitch: 0.06,
                ..IDLE
            },
            1,
        );
    }
    let obs = controls::observe(&game, 1, true);
    assert_eq!([obs[33], obs[40]], [1. / 8., 5. / 8.]);
    let skip_latest = controls::observe_with_arrows(&game, 1, true, |a| a.shot != 3);
    assert_eq!(&skip_latest[26..32], &obs[34..40]);
    assert_eq!([skip_latest[33], skip_latest[40]], [5. / 8., 1.]);
    assert!(skip_latest[39] < -0.8);
    assert_eq!(&controls::observe(&game, 0, true)[33..], &[0.; 8]);
    game.arrows[0].state = 2;
    game.arrows[SLOTS - 1].pos.0 = WIDTH + 1.;
    assert_eq!(&controls::observe(&game, 1, true)[34..], &[0.; 7]);
}

#[test]
fn local_view_tracks_motion_aim_walls_and_arrows_through_half_turn() {
    let mut g = Duel::default();
    assert_eq!(
        controls::observe(&g, 0, true),
        controls::observe(&g, 1, true)
    );
    g.players[0].pos = Vec3(2., 0., 3.);
    g.players[1].pos = Vec3(2., 1., -5.);
    g.players[0].movement = Vec3(0.25, 0., -0.125);
    g.players[1].movement = Vec3(-0.125, 0.25, 0.);
    g.players[1].facing = Vec3(-1., 0., 0.);
    g.players[1].pitch = 0.1;
    g.arrows[0] = Arrow {
        owner: 1,
        state: 1,
        pos: Vec3(3., 2., -1.),
        velocity: Vec3(-1.5, -0.75, 3.),
        ..Arrow::default()
    };
    let obs = controls::observe(&g, 0, true);
    assert_eq!(&obs[..6], &[0.5, 0., 0., 1., 0., 0.5]);
    assert_eq!(
        &obs[11..17],
        &[1., std::f32::consts::FRAC_PI_2, 0.1, -0.5, 0.5, 0.]
    );
    assert_eq!(
        &obs[22..26],
        &[18.7 / 16., 12.7 / 16., 9.7 / 16., 13.7 / 16.]
    );
    assert_eq!(&obs[26..32], &[0.0625, 0.5, 0.25, -0.5, -0.25, -1.]);
    let rotate = |v: Vec3| Vec3(-v.0, v.1, -v.2);
    for p in &mut g.players {
        p.pos = rotate(p.pos);
        p.facing = rotate(p.facing);
        p.movement = rotate(p.movement);
    }
    g.arrows[0].pos = rotate(g.arrows[0].pos);
    g.arrows[0].velocity = rotate(g.arrows[0].velocity);
    assert_eq!(controls::observe(&g, 0, true), obs);
}
