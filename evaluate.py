import os
import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from env_wrapper import FuelConstrainedLunarLander
from dqn_agent import DQNAgent


def evaluate_policy(
    agent_type: str,
    model_path: str | None,
    max_fuel: float,
    fuel_blind: bool,
    num_episodes: int = 100,
    base_seed: int = 10_000,
):
    base_env = gym.make("LunarLander-v3")
    env = FuelConstrainedLunarLander(base_env, max_fuel=max_fuel, fuel_blind=fuel_blind)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = None
    if agent_type != "random":
        agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)
        agent.load(model_path)

    rewards = []
    safe_landings = 0
    out_of_fuel_crashes = 0
    remaining_fuel_pcts = []
    sample_trajectory = None

    for ep in range(num_episodes):
        state, info = env.reset(seed=base_seed + ep)
        ep_reward = 0.0
        done = False
        traj = {"x": [], "y": [], "thrust": [], "fuel": []}

        while not done:
            if agent_type == "random":
                action = env.action_space.sample()
            else:
                action = agent.select_action(state, eval_mode=True)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if ep == 0:  # Save first test episode trajectory for qualitative plotting
                traj["x"].append(next_state[0])
                traj["y"].append(next_state[1])
                traj["thrust"].append(info["effective_action"])
                traj["fuel"].append(info["fuel_pct"])

            state = next_state
            ep_reward += reward

        # Safe landing criterion in LunarLander-v3: episode reward >= 200 and both legs touching
        both_legs_touching = bool(state[6] == 1.0 and state[7] == 1.0)
        is_safe = (ep_reward >= 200.0) or (both_legs_touching and ep_reward > 100.0)

        if is_safe:
            safe_landings += 1
        elif info["fuel_depleted"]:
            out_of_fuel_crashes += 1

        rewards.append(ep_reward)
        remaining_fuel_pcts.append(info["fuel_pct"])

        if ep == 0:
            sample_trajectory = traj

    env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "safe_landing_rate": (safe_landings / num_episodes) * 100.0,
        "mean_remaining_fuel_pct": float(np.mean(remaining_fuel_pcts)),
        "oof_crash_rate": (out_of_fuel_crashes / num_episodes) * 100.0,
        "sample_trajectory": sample_trajectory,
    }


def generate_plots(summary_df: pd.DataFrame, trajectories: dict):
    # 1. Learning Curves
    if os.path.exists("results/training_logs.csv"):
        logs = pd.read_csv("results/training_logs.csv")
        plt.figure(figsize=(9, 5))
        labels = {
            "dqn_unconstrained": "Unconstrained DQN (F_max = inf)",
            "dqn_fuel_250": "Fuel-Aware DQN (F_max = 250)",
            "dqn_fuel_150": "Fuel-Aware DQN (F_max = 150)",
            "dqn_fuel_100": "Fuel-Aware DQN (F_max = 100)",
        }
        for cfg, label in labels.items():
            sub = logs[logs["config"] == cfg]
            if not sub.empty:
                plt.plot(sub["episode"], sub["moving_avg_50"], label=label, linewidth=2)

        plt.axhline(200, color="black", linestyle="--", linewidth=1, label="Solved Threshold (200)")
        plt.title("Training Convergence Across Propellant Capacities (50-Episode Moving Average)")
        plt.xlabel("Training Episode")
        plt.ylabel("Mean Cumulative Reward")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/learning_curves.png", dpi=300)
        plt.close()

    # 2. Fuel-Blind vs Fuel-Aware Success Trade-Off
    plt.figure(figsize=(8, 5))
    fuel_caps = ["100", "150", "250"]
    blind_rates = [
        summary_df[(summary_df["Agent"] == "Fuel-Blind DQN") & (summary_df["Fuel Cap"] == c)]["Safe Landing (%)"].values[0]
        for c in fuel_caps
    ]
    aware_rates = [
        summary_df[(summary_df["Agent"] == "Fuel-Aware DQN") & (summary_df["Fuel Cap"] == c)]["Safe Landing (%)"].values[0]
        for c in fuel_caps
    ]

    x = np.arange(len(fuel_caps))
    width = 0.35
    plt.bar(x - width / 2, blind_rates, width, label="Fuel-Blind DQN (Trained on Infinite Fuel)", color="#d9534f")
    plt.bar(x + width / 2, aware_rates, width, label="Fuel-Aware DQN (Proposed)", color="#2b7bba")

    plt.xticks(x, [f"F_max = {c}" for c in fuel_caps])
    plt.ylabel("Safe Landing Success Rate (%)")
    plt.title("Safe Landing Rate Under Hard Fuel Constraints (100 Test Episodes)")
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fuel_tradeoff.png", dpi=300)
    plt.close()

    # 3. Qualitative Trajectory & Fuel Depletion Comparison (at F_max = 150)
    if "blind_150" in trajectories and "aware_150" in trajectories:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

        for key, label, color in [
            ("blind_150", "Fuel-Blind DQN", "#d9534f"),
            ("aware_150", "Fuel-Aware DQN", "#2b7bba"),
        ]:
            t = trajectories[key]
            ax1.plot(t["x"], t["y"], label=label, color=color, linewidth=2)
            ax2.plot(range(len(t["fuel"])), t["fuel"], label=label, color=color, linewidth=2)

        ax1.scatter([0], [0], color="green", marker="^", s=100, zorder=5, label="Landing Pad (0,0)")
        ax1.set_title("Descent Trajectory (x, y) at F_max = 150")
        ax1.set_xlabel("Horizontal Position (x)")
        ax1.set_ylabel("Altitude (y)")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.set_title("Propellant Reserve Over Time (F_max = 150)")
        ax2.set_xlabel("Simulation Step")
        ax2.set_ylabel("Remaining Fuel (%)")
        ax2.set_ylim(-5, 105)
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("results/trajectory_comparison.png", dpi=300)
        plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    rows = []
    trajectories = {}

    test_suite = [
        ("Random Policy", None, 100.0, False, "100"),
        ("Random Policy", None, 150.0, False, "150"),
        ("Random Policy", None, 250.0, False, "250"),
        ("Fuel-Blind DQN", "models/dqn_unconstrained_best.pth", 100.0, True, "100"),
        ("Fuel-Blind DQN", "models/dqn_unconstrained_best.pth", 150.0, True, "150"),
        ("Fuel-Blind DQN", "models/dqn_unconstrained_best.pth", 250.0, True, "250"),
        ("Fuel-Blind DQN", "models/dqn_unconstrained_best.pth", np.inf, True, "inf"),
        ("Fuel-Aware DQN", "models/dqn_fuel_100_best.pth", 100.0, False, "100"),
        ("Fuel-Aware DQN", "models/dqn_fuel_150_best.pth", 150.0, False, "150"),
        ("Fuel-Aware DQN", "models/dqn_fuel_250_best.pth", 250.0, False, "250"),
    ]

    for agent_name, path, cap, blind, cap_label in test_suite:
        kind = "random" if agent_name == "Random Policy" else "dqn"
        metrics = evaluate_policy(kind, path, max_fuel=cap, fuel_blind=blind, num_episodes=100)

        if agent_name == "Fuel-Blind DQN" and cap_label == "150":
            trajectories["blind_150"] = metrics["sample_trajectory"]
        elif agent_name == "Fuel-Aware DQN" and cap_label == "150":
            trajectories["aware_150"] = metrics["sample_trajectory"]

        rows.append({
            "Agent": agent_name,
            "Fuel Cap": cap_label,
            "Mean Reward": round(metrics["mean_reward"], 2),
            "Std Reward": round(metrics["std_reward"], 2),
            "Safe Landing (%)": round(metrics["safe_landing_rate"], 1),
            "Remaining Fuel (%)": round(metrics["mean_remaining_fuel_pct"], 1),
            "Out-of-Fuel Crash (%)": round(metrics["oof_crash_rate"], 1),
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv("results/evaluation_summary.csv", index=False)
    print("\n=== 100-EPISODE EVALUATION SUMMARY ===")
    print(summary_df.to_string(index=False))

    generate_plots(summary_df, trajectories)
    print("\nSaved tables and plots to results/")


if __name__ == "__main__":
    main()
