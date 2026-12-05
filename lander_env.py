"""
LunarLander environment for the designated-zone landing task (no controller, no optimizer).

This is the environment part of lander_fuzzy_pso.py on its own: simulator setup,
target zone, episode loop and scoring are identical, so results are comparable.

Setup:
    pip install numpy "gymnasium[box2d]"
    (if box2d fails to build: pip install swig, then retry)

Usage:
    python lander_env.py                          # random actions, 10 episodes, center pad
    python lander_env.py --pilot nothing --render # watch the lander fall with engines off
    python lander_env.py --pilot heuristic        # Gymnasium's built-in pilot (known to work)
    python lander_env.py --zone random            # random target zone each episode

To plug in your own controller, write a class with an act(obs, target_x) method that
returns np.array([main, side]), each in [-1, 1], and pass it to run_episode / evaluate.

Observation (8 numbers):  x, y, vx, vy, angle, angular_velocity, left_leg, right_leg
    x = 0 is the center pad; the screen edges are x = -1 and x = +1; y = 0 is pad height.
Action (2 numbers):
    main: fires the main engine when > 0 (throttle 50%-100% for 0..1)
    side: fires the left or right engine when |side| > 0.5
"""
import argparse
import numpy as np


# Task settings

PAD_HALF_WIDTH = 0.2      # a landing counts as "in zone" within this distance of the target
ZONE_RANGE = 0.5          # random targets are drawn from [-ZONE_RANGE, ZONE_RANGE]
MAX_STEPS = 1000          # episode time limit
REWARD = {"zone_bonus": 50.0, "dist_penalty": 100.0}   # fitness weights


# Environment

def make_env(render=False):
    import gymnasium as gym
    kw = dict(render_mode="human") if render else {}
    for name in ("LunarLander-v3", "LunarLander-v2"):
        try:
            return gym.make(name, continuous=True, **kw)
        except Exception:
            continue
    raise RuntimeError("Could not create LunarLander. Is gymnasium[box2d] installed?")

def target_for(seed, zone):
    """Target zone for an episode: 0 (center pad) or a random x drawn from the seed."""
    if zone == "random":
        return np.random.default_rng(seed).uniform(-ZONE_RANGE, ZONE_RANGE)
    return 0.0

def run_episode(env, pilot, seed, zone="center", verbose=False):
    """Fly one episode. Returns (score, landed, landed_in_zone)."""
    target = target_for(seed, zone)
    obs, _ = env.reset(seed=int(seed))
    fuel, r, steps = 0.0, 0.0, 0
    for steps in range(1, MAX_STEPS + 1):
        a = pilot.act(obs, target)
        fuel += (0.3 if a[0] > 0 else 0.0) + (0.03 if abs(a[1]) > 0.5 else 0.0)
        obs, r, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            break
    # Gymnasium gives exactly +100 when the lander comes to rest, -100 on crash / off-screen
    landed, crashed = r == 100, r == -100
    dist = abs(obs[0] - target)
    score = (100 if landed else -100 if crashed else -50) - REWARD["dist_penalty"] * dist - fuel
    in_zone = landed and dist < PAD_HALF_WIDTH
    if in_zone:
        score += REWARD["zone_bonus"]
    if verbose:
        how = "LANDED " if landed else "CRASHED" if crashed else "TIMEOUT"
        if crashed and abs(obs[0]) >= 1.0: how = "OFF-SCREEN"
        print(f"  seed {seed}: {how:10s} steps {steps:4d} | fuel {fuel:6.1f} | "
              f"final x {obs[0]:+.2f} (target {target:+.2f}) y {obs[1]:.2f} "
              f"speed ({obs[2]:+.2f},{obs[3]:+.2f}) angle {obs[4]:+.2f} | score {score:7.1f}")
    return score, landed, in_zone

def evaluate(env, pilot, seeds, zone="center", verbose=False):
    """Average score, landing rate and in-zone rate over several episodes."""
    res = [run_episode(env, pilot, s, zone, verbose and i < 10) for i, s in enumerate(seeds)]
    return tuple(float(np.mean([r[k] for r in res])) for k in range(3))


# Simple pilots for testing the environment

class RandomPilot:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
    def act(self, obs, target_x):
        return self.rng.uniform(-1, 1, size=2)

class DoNothingPilot:
    def act(self, obs, target_x):
        return np.array([-1.0, 0.0])

class HeuristicPilot:
    """Gymnasium's built-in hand-coded pilot. Always aims for the center pad."""
    def __init__(self, env):
        from gymnasium.envs.box2d.lunar_lander import heuristic
        self.h, self.env = heuristic, env.unwrapped
    def act(self, obs, target_x):
        return np.asarray(self.h(self.env, obs), dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", choices=["random", "nothing", "heuristic"], default="random")
    ap.add_argument("--zone", choices=["center", "random"], default="center")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()

    env = make_env(a.render)
    pilot = {"random": lambda: RandomPilot(),
             "nothing": lambda: DoNothingPilot(),
             "heuristic": lambda: HeuristicPilot(env)}[a.pilot]()
    seeds = range(10_000, 10_000 + a.episodes)   # same test episodes as lander_fuzzy_pso.py
    f, land, zone = evaluate(env, pilot, seeds, a.zone, verbose=True)
    print(f"score {f:.1f} | landed {land:.0%} | in zone {zone:.0%}")
    env.close()

if __name__ == "__main__":
    main()
