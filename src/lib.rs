use std::ops::{Add, Mul, Sub};

#[cfg(any(target_arch = "wasm32", test))]
mod bot;
mod controls;

pub const HZ: u32 = 20;

const RADIUS: f32 = 0.3;
const HEIGHT: f32 = 1.8;
const EYE: f32 = 1.62;
const SLOTS: usize = 64;
const DRAW_TICKS: u32 = 20;
pub const WIDTH: f32 = 12.0;
pub const DEPTH: f32 = 16.0;
const SPAWN_Z: f32 = DEPTH - 2.;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
#[repr(C)]
pub struct Vec3(pub f32, pub f32, pub f32);

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn spread(&mut self) -> f32 {
        let difference = self.next() as f64 - self.next() as f64;
        (difference * 0.0172275 / 4294967296.) as f32
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1, self.2 + rhs.2)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1, self.2 - rhs.2)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, k: f32) -> Self {
        Self(self.0 * k, self.1 * k, self.2 * k)
    }
}

#[derive(Clone, Copy, Default)]
pub struct Action {
    pub forward: f32,
    pub right: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub sprint: bool,
    pub jump: bool,
    pub draw: bool,
    pub sneak: bool,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Block {
    pub min: Vec3,
    pub max: Vec3,
}

impl Block {
    fn expanded(self, margin: f32) -> Self {
        let offset = Vec3(margin, margin, margin);
        Self {
            min: self.min - offset,
            max: self.max + offset,
        }
    }

    fn touches(&self, p: Vec3) -> bool {
        p.0 + RADIUS > self.min.0
            && p.0 - RADIUS < self.max.0
            && p.2 + RADIUS > self.min.2
            && p.2 - RADIUS < self.max.2
    }
    fn intersect(&self, p: Vec3, delta: Vec3) -> Option<f32> {
        let mut lo = 0f32;
        let mut hi = 1f32;
        for (a, d, min, max) in [
            (p.0, delta.0, self.min.0, self.max.0),
            (p.1, delta.1, self.min.1, self.max.1),
            (p.2, delta.2, self.min.2, self.max.2),
        ] {
            if d == 0. {
                if a < min || a > max {
                    return None;
                }
            } else {
                let t0 = (min - a) / d;
                let t1 = (max - a) / d;
                lo = lo.max(t0.min(t1));
                hi = hi.min(t0.max(t1));
                if lo > hi {
                    return None;
                }
            }
        }
        Some(lo)
    }
}

#[derive(Clone, Copy)]
pub struct Archer {
    pub pos: Vec3,
    pub velocity: Vec3,
    movement: Vec3,
    facing: Vec3,
    pitch: f32,
    pub health: u32,
    pub draw_ticks: u32,
    pub grounded: bool,
    pub shots: u32,
    pub sneaking: bool,
    pub hurt: u32,
    last_damage: u32,
}

impl Archer {
    fn spawn(z: f32) -> Self {
        Self {
            pos: Vec3(0., 0., z),
            velocity: Vec3::default(),
            movement: Vec3::default(),
            facing: Vec3(0., 0., -z.signum()),
            pitch: 0.,
            health: 20,
            draw_ticks: 0,
            grounded: true,
            shots: 0,
            sneaking: false,
            hurt: 0,
            last_damage: 0,
        }
    }
    fn bounds(&self) -> Block {
        let r = RADIUS;
        Block {
            min: self.pos - Vec3(r, 0., r),
            max: self.pos + Vec3(r, if self.sneaking { 1.5 } else { HEIGHT }, r),
        }
    }
    fn advance(&mut self, a: Action, other: Option<Block>) {
        self.hurt = self.hurt.saturating_sub(1);
        let (sin, cos) = a.yaw.sin_cos();
        self.facing = Vec3(-sin, 0., -cos);
        self.pitch = a.pitch;
        self.sneaking = a.sneak;
        let sprint = a.sprint && a.forward > 0. && !a.draw && !a.sneak;
        let mut acceleration: f32 = if self.grounded { 0.1 } else { 0.02 };
        if sprint {
            acceleration *= 1.3;
        }
        let mut input: f32 = 0.98;
        if a.draw {
            input *= 0.2;
        }
        if a.sneak {
            input *= 0.3;
        }
        let scale = acceleration * input.min(1. / a.forward.hypot(a.right).max(1.));
        let friction = if self.grounded { 0.546 } else { 0.91 };
        let v = &mut self.velocity;
        if v.0 * v.0 + v.2 * v.2 < 0.003 * 0.003 {
            v.0 = 0.;
            v.2 = 0.;
        }
        if v.1.abs() < 0.003 {
            v.1 = 0.;
        }
        v.0 += (a.right * cos - a.forward * sin) * scale;
        v.2 += (-a.forward * cos - a.right * sin) * scale;
        if a.jump && self.grounded {
            v.1 = 0.42;
            if sprint {
                v.0 -= 0.2 * sin;
                v.2 -= 0.2 * cos;
            }
        }
        let p = &mut self.pos;
        let start = *p;
        p.0 = (p.0 + v.0).clamp(-WIDTH + RADIUS, WIDTH - RADIUS);
        if other.is_some_and(|b| b.touches(*p) && !b.touches(start)) {
            p.0 = start.0;
            v.0 = 0.;
        }
        let prev = *p;
        p.2 = (p.2 + v.2).clamp(-DEPTH + RADIUS, DEPTH - RADIUS);
        if other.is_some_and(|b| b.touches(*p) && !b.touches(prev)) {
            p.2 = prev.2;
            v.2 = 0.;
        }
        p.1 = (p.1 + v.1).max(0.);
        self.grounded = p.1 == 0.;
        self.movement = *p - start;
        if self.grounded {
            self.movement.1 = 0.;
        }
        v.0 *= friction;
        v.2 *= friction;
        v.1 = if self.grounded {
            0.
        } else {
            (v.1 - 0.08) * 0.98
        };
    }
    fn shoot(&mut self, a: Action, owner: usize, rng: &mut Random) -> Option<Arrow> {
        if a.draw {
            self.draw_ticks = (self.draw_ticks + 1).min(DRAW_TICKS);
            return None;
        }
        let t = std::mem::take(&mut self.draw_ticks) as f32 / DRAW_TICKS as f32;
        let power = (t * t + 2. * t) / 3.;
        if power < 0.1 {
            return None;
        }
        self.shots += 1;
        let (sy, cy) = a.yaw.sin_cos();
        let (sp, cp) = a.pitch.sin_cos();
        let direction =
            Vec3(-sy * cp, sp, -cy * cp) + Vec3(rng.spread(), rng.spread(), rng.spread());
        Some(Arrow {
            pos: self.pos + Vec3(0., EYE - 0.1 - if self.sneaking { 0.35 } else { 0. }, 0.),
            velocity: direction * (power * 3.) + self.movement,
            owner,
            state: 1,
            age: 0,
            critical: t == 1.,
        })
    }

    fn hit(&mut self, damage: u32, direction: Vec3) -> bool {
        if self.hurt > 0 {
            if damage <= self.last_damage {
                return false;
            }
            self.health = self.health.saturating_sub(damage - self.last_damage);
        } else {
            self.health = self.health.saturating_sub(damage);
            self.hurt = 10;
            let push = 0.4 / direction.0.hypot(direction.2).max(0.001);
            let v = &mut self.velocity;
            v.0 = v.0 * 0.5 + direction.0 * push;
            v.2 = v.2 * 0.5 + direction.2 * push;
            if self.grounded {
                v.1 = (0.4 + v.1 * 0.5).min(0.4);
            }
        }
        self.last_damage = damage;
        true
    }
}

#[derive(Default, Clone, Copy)]
pub struct Arrow {
    pub pos: Vec3,
    pub velocity: Vec3,
    pub owner: usize,
    pub state: u32,
    pub age: u32,
    pub critical: bool,
}

impl Arrow {
    fn contact(&self, bounds: Block, limit: f32) -> Option<Vec3> {
        let p = self.pos;
        let d = self.velocity;
        if let Some(t) = bounds.intersect(p, d).filter(|&t| t < limit) {
            return Some(p + d * t);
        }
        let margin = self.age.saturating_sub(2).min(6) as f32 * 0.05;
        if margin == 0. {
            return None;
        }
        let t = bounds
            .expanded(margin)
            .intersect(p, d)
            .filter(|&t| t < limit)?;
        let near = p + d * t;
        let inward = (bounds.min + bounds.max) * 0.5 - near;
        Some(near + inward * bounds.intersect(near, inward)?)
    }

    fn damage(&self, rng: &mut Random) -> u32 {
        let Vec3(x, y, z) = self.velocity;
        let base = (2. * x.hypot(y).hypot(z)).ceil() as u32;
        if self.critical {
            base + rng.next() % (base / 2 + 2)
        } else {
            base
        }
    }
}

pub struct Duel {
    pub players: [Archer; 2],
    pub arrows: [Arrow; SLOTS],
    pub ticks: u32,
    respawn_ticks: u32,
    next: usize,
    rng: Random,
}

impl Default for Duel {
    fn default() -> Self {
        Self {
            players: [Archer::spawn(SPAWN_Z), Archer::spawn(-SPAWN_Z)],
            arrows: [Arrow::default(); SLOTS],
            ticks: 0,
            respawn_ticks: 0,
            next: 0,
            rng: Random(0x5134bb79),
        }
    }
}

impl Duel {
    pub fn finished(&self) -> bool {
        self.players.iter().any(|p| p.health == 0)
    }

    pub fn step(&mut self, actions: [Action; 2]) {
        if self.finished() {
            return;
        }
        self.advance(actions);
    }

    pub fn play(&mut self, action: Action) {
        if self.players[1].health == 0 {
            self.respawn_ticks += 1;
            if self.respawn_ticks == HZ {
                let mut bot = Archer::spawn(-SPAWN_Z);
                if bot.bounds().touches(self.players[0].pos) {
                    bot = Archer::spawn(SPAWN_Z);
                }
                self.players[1] = bot;
                self.respawn_ticks = 0;
                for arrow in &mut self.arrows {
                    if arrow.state == 3 && arrow.owner == 0 {
                        arrow.state = 0;
                    }
                }
            }
        }
        self.advance([action, Action::default()]);
    }

    fn advance(&mut self, actions: [Action; 2]) {
        self.ticks += 1;
        for (i, a) in actions.into_iter().enumerate() {
            if self.players[i].health == 0 {
                continue;
            }
            let opponent = &self.players[1 - i];
            let other = (opponent.health > 0).then(|| opponent.bounds());
            if let Some(arrow) = self.players[i].shoot(a, i, &mut self.rng) {
                self.arrows[self.next] = arrow;
                self.next = (self.next + 1) % SLOTS;
            }
            self.players[i].advance(a, other);
        }
        for arrow in &mut self.arrows {
            if arrow.state == 0 {
                continue;
            }
            arrow.age += 1;
            if arrow.age > HZ * 12 {
                arrow.state = 0;
                continue;
            }
            if arrow.state != 1 {
                continue;
            }
            let p = arrow.pos;
            let d = arrow.velocity;
            let impact = if p.1 + d.1 <= 0. { -p.1 / d.1 } else { 2. };
            let target = &mut self.players[1 - arrow.owner];
            if target.health > 0
                && let Some(point) = arrow.contact(target.bounds(), impact)
            {
                if target.hit(arrow.damage(&mut self.rng), d) {
                    arrow.pos = point - target.pos;
                    arrow.state = 3;
                } else {
                    arrow.velocity = d * -0.1;
                    arrow.pos = p;
                    arrow.critical = false;
                    arrow.age = 0;
                }
            } else if impact <= 1. {
                arrow.pos = p + d * impact;
                arrow.state = 2;
            } else {
                arrow.pos = p + d;
                arrow.velocity = arrow.velocity * 0.99;
                arrow.velocity.1 -= 0.05;
                if arrow.pos.0.abs() > WIDTH || arrow.pos.2.abs() > DEPTH {
                    arrow.state = 0;
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::RefCell;
    thread_local! {
        static BOT: RefCell<bot::Bot> = RefCell::new(bot::Bot::new(1));
        static GAME: RefCell<Duel> = RefCell::new(Duel::default());
        static VIEW: RefCell<[f32; 16+SLOTS*8]> = const { RefCell::new([0.; 16+SLOTS*8]) };
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn reset(seed: u32) {
        BOT.with_borrow_mut(|b| *b = bot::Bot::new(seed));
        GAME.with_borrow_mut(|g| {
            *g = Duel {
                rng: Random(seed.max(1)),
                ..Duel::default()
            }
        });
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn step(forward: f32, right: f32, yaw: f32, pitch: f32, keys: u32) {
        let action = Action {
            forward,
            right,
            yaw,
            pitch,
            sprint: keys & 1 != 0,
            jump: keys & 2 != 0,
            draw: keys & 4 != 0,
            sneak: keys & 8 != 0,
        };
        GAME.with_borrow_mut(|g| {
            if keys & 16 != 0 {
                g.play(action);
            } else {
                let opponent = BOT.with_borrow_mut(|bot| bot.act(g));
                g.step([action, opponent]);
            }
        });
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn cancel_draw() {
        GAME.with_borrow_mut(|g| g.players[0].draw_ticks = 0);
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn tick_rate() -> u32 {
        HZ
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn snapshot() -> *const f32 {
        GAME.with_borrow(|g| {
            VIEW.with_borrow_mut(|v| {
                for (p, out) in g.players.iter().zip(v.chunks_exact_mut(8)) {
                    out.copy_from_slice(&[
                        p.pos.0,
                        p.pos.1,
                        p.pos.2,
                        p.health as f32,
                        p.draw_ticks as f32 / DRAW_TICKS as f32,
                        p.shots as f32,
                        if p.sneaking { 1. } else { 0. },
                        p.hurt as f32,
                    ]);
                }
                for (a, out) in g.arrows.iter().zip(v[16..].chunks_exact_mut(8)) {
                    out.copy_from_slice(&[
                        a.pos.0,
                        a.pos.1,
                        a.pos.2,
                        a.velocity.0,
                        a.velocity.1,
                        a.velocity.2,
                        if a.state == 3 && a.owner == 1 {
                            0.
                        } else {
                            a.state as f32
                        },
                        a.age as f32,
                    ]);
                }
                v.as_ptr()
            })
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn snapshot_len() -> usize {
        16 + SLOTS * 8
    }
}

#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
mod training;
