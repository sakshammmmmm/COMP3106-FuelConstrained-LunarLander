import argparse
import os
import gymnasium as gym
import numpy as np
import torch

from dqn_agent import DQNAgent
from env_wrapper import FuelConstrainedLunarLander


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactive Demo for Flexible Fuel-Constrained LunarLander-v3"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="aware",
        choices=["blind", "aware", "random"],
        help="Agent type: 'blind' (8D unconstrained), 'aware' (9D fuel-aware), or 'random'",
    )
    parser.add_argument(
        "--fuel",
        type=float,
        default=150.0,
        help="Maximum fuel capacity F_max (use -1 for infinite fuel)",
    )
    parser.add_argument(
        "--cutoff-mode",
        type=str,
        default="hard",
        choices=["hard", "reserve"],
        help="Fuel depletion behavior: 'hard' (zero thrust at 0) or 'reserve' (50%% burn below threshold)",
    )
    parser.add_argument(
        "--reserve-threshold",
        type=float,
        default=0.15,
        help="Fuel fraction threshold for emergency reserve mode (default: 0.15)",
    )
    parser.add_argument(
        "--fuel-penalty-scale",
        type=float,
        default=1.0,
        help="Multiplier for per-step thruster fuel reward penalty (1.0=default, 0.0=relaxed)",
    )
    parser.add_argument("--main-burn", type=float, default=1.0, help="Main engine burn per step")
    parser.add_argument("--side-burn", type=float, default=0.3, help="Side thruster burn per step")
    parser.add_argument("--episodes", type=int, default=2, help="Number of episodes to run")
    parser.add_argument("--no-render", action="store_true", help="Disable GUI window")
    parser.add_argument("--seed", type=int, default=42, help="Starting random seed")
    return parser.parse_args()


def load_agent(mode, fuel):
    if mode == "random":
        return None
    state_dim = 9 if mode == "aware" else 8
    agent = DQNAgent(state_dim=state_dim, action_dim=4)

    if mode == "blind":
        candidates = ["models/dqn_unconstrained_best.pth", "models/dqn_blind_best.pth"]
    else:
        cap = int(fuel) if fuel > 0 else 150
        candidates = [
            f"models/dqn_fuel_{cap}_best.pth",
            "models/dqn_fuel_150_best.pth",
            "models/dqn_fuel_100_best.pth",
            "models/dqn_fuel_250_best.pth",
        ]

    for path in candidates:
        if os.path.exists(path):
            agent.load(path)
            if hasattr(agent, "epsilon"):
                agent.epsilon = 0.0
            print(f"[INFO] Loaded checkpoint: {path}")
            return agent

    raise FileNotFoundError(f"Could not find trained weights among: {candidates}")


def main():
    args = parse_args()
    max_fuel = None if args.fuel < 0 else args.fuel
    fuel_aware = args.mode == "aware"

    render_mode = None if args.no_render else "human"
    base_env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = FuelConstrainedLunarLander(
        base_env,
        max_fuel=max_fuel,
        fuel_aware=fuel_aware,
        main_burn=args.main_burn,
        side_burn=args.side_burn,
        cutoff_mode=args.cutoff_mode,
        reserve_threshold=args.reserve_threshold,
        fuel_penalty_scale=args.fuel_penalty_scale,
    )

    agent = load_agent(args.mode, args.fuel)
    print(
        f"[CONFIG] mode={args.mode} | F_max={max_fuel or 'inf'} | "
        f"cutoff={args.cutoff_mode} | penalty_scale={args.fuel_penalty_scale}"
    )

    for ep in range(1, args.episodes + 1):
        state, info = env.reset(seed=args.seed + ep)
        total_reward = 0.0
        steps = 0
        announced_empty = False
        announced_reserve = False

        while True:
            if args.mode == "random":
                action = env.action_space.sample()
            else:
                if hasattr(agent, "epsilon"):
                    agent.epsilon = 0.0
                action = agent.select_action(state)

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            if info.get("in_reserve") and not announced_reserve:
                print(f"  [Step {steps}] LOW FUEL: Entering emergency reserve throttle mode!")
                announced_reserve = True

            if info.get("out_of_fuel") and not announced_empty:
                print(f"  [Step {steps}] OUT OF FUEL! Engines disabled.")
                announced_empty = True

            if terminated or truncated:
                fuel_pct = info["fuel_ratio"] * 100.0
                safe = total_reward >= 200.0
                status = "SAFE LANDING" if safe else ("OUT-OF-FUEL CRASH" if info["out_of_fuel"] else "HARD/OFF-PAD")
                print(
                    f"Episode {ep}/{args.episodes} | {status} | "
                    f"Reward: {total_reward:7.2f} | Steps: {steps:3d} | Fuel Left: {fuel_pct:5.1f}%"
                )
                break

    env.close()


if __name__ == "__main__":
    main()
