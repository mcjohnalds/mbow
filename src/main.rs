use mbow::{Action, Duel, HZ};
use std::time::Instant;

fn main() {
    let steps: u64 = std::env::args()
        .nth(1)
        .map_or(1_000_000, |n| n.parse().expect("expected step count"));
    let start = Instant::now();
    let mut duel = Duel::default();
    let mut wins = 0;
    for _ in 0..steps {
        let aim = Action {
            draw: duel.ticks % (HZ + 1) < HZ,
            pitch: -0.025,
            ..Action::default()
        };
        duel.step([aim, Action::default()]);
        if duel.finished() {
            wins += 1;
            duel = Duel::default();
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{steps} steps, {wins} wins, {:.0} steps/s ({:.0}x real time)",
        steps as f64 / seconds,
        steps as f64 / seconds / HZ as f64
    );
}
