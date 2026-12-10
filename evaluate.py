import csv
import os
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from dqn_agent import DQNAgent
from env_wrapper import FuelConstrainedLunarLander


def evaluate_policy(
    agent,
    max_fuel,
    fuel_aware,
    cutoff_mode="hard",
    fuel_penalty_scale=1.0,
    num_episodes=100,
    start_seed=10000,
):
    base_env = gym.make("LunarLander-v3")
    env = FuelConstrainedLunarLander(
        base_env,
        max_fuel=max_fuel,
        fuel_aware=fuel_aware,
        cutoff_mode=cutoff_mode,
        fuel_penalty_scale=fuel_penalty_scale,
    )

    if agent is not None and hasattr(agent, "epsilon"):
        agent.epsilon = 0.0

    rewards = []
    safe_landings = 0
    remaining_fuels = []
    oof_crashes = 0

    for i in range(num_episodes):
        state, info = env.reset(seed=start_seed + i)
        ep_reward = 0.0
        while True:
            if agent is None:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                rewards.append(ep_reward)
                if ep_reward >= 200.0:
                    safe_landings += 1
                remaining_fuels.append(info["fuel_ratio"] * 100.0)
                if info["out_of_fuel"] and ep_reward < 200.0:
                    oof_crashes += 1
                break

    env.close()
    return {
        "mean_reward": round(float(np.mean(rewards)), 2),
        "std_reward": round(float(np.std(rewards)), 2),
        "safe_pct": round(100.0 * safe_landings / num_episodes, 1),
        "fuel_pct": round(float(np.mean(remaining_fuels)), 1),
        "oof_pct": round(100.0 * oof_crashes / num_episodes, 1),
    }


def main():
    os.makedirs("results", exist_ok=True)

    blind_agent = DQNAgent(state_dim=8, action_dim=4)
    blind_path = (
        "models/dqn_unconstrained_best.pth"
        if os.path.exists("models/dqn_unconstrained_best.pth")
        else "models/dqn_blind_best.pth"
    )
    blind_agent.load(blind_path)
    if hasattr(blind_agent, "epsilon"):
        blind_agent.epsilon = 0.0

    aware_agents = {}
    for cap in (100, 150, 250):
        ag = DQNAgent(state_dim=9, action_dim=4)
        p = f"models/dqn_fuel_{cap}_best.pth"
        ag.load(p if os.path.exists(p) else "models/dqn_fuel_150_best.pth")
        if hasattr(ag, "epsilon"):
            ag.epsilon = 0.0
        aware_agents[cap] = ag

    rows = []
    # 1. Random baseline
    for cap in (100, 150, 250):
        res = evaluate_policy(None, cap, fuel_aware=False)
        rows.append(["Random Policy", cap, "hard", 1.0, res["mean_reward"], res["std_reward"], res["safe_pct"], res["fuel_pct"], res["oof_pct"]])

    # 2. Fuel-Blind baseline
    for cap in (100, 150, 250, None):
        res = evaluate_policy(blind_agent, cap, fuel_aware=False)
        cap_label = "inf" if cap is None else cap
        rows.append(["Fuel-Blind DQN", cap_label, "hard", 1.0, res["mean_reward"], res["std_reward"], res["safe_pct"], res["fuel_pct"], res["oof_pct"]])

    # 3. Fuel-Aware (Hard Cutoff - Standard)
    for cap in (100, 150, 250):
        res = evaluate_policy(aware_agents[cap], cap, fuel_aware=True, cutoff_mode="hard", fuel_penalty_scale=1.0)
        rows.append(["Fuel-Aware DQN", cap, "hard", 1.0, res["mean_reward"], res["std_reward"], res["safe_pct"], res["fuel_pct"], res["oof_pct"]])

    # 4. Flexible Feature Extensions (Reserve Cutoff & Relaxed Fuel Penalty)
    for cap in (100, 150, 250):
        res_res = evaluate_policy(aware_agents[cap], cap, fuel_aware=True, cutoff_mode="reserve", fuel_penalty_scale=1.0)
        rows.append(["Fuel-Aware (Reserve)", cap, "reserve", 1.0, res_res["mean_reward"], res_res["std_reward"], res_res["safe_pct"], res_res["fuel_pct"], res_res["oof_pct"]])

        res_rel = evaluate_policy(aware_agents[cap], cap, fuel_aware=True, cutoff_mode="reserve", fuel_penalty_scale=0.0)
        rows.append(["Fuel-Aware (Reserve+Relaxed)", cap, "reserve", 0.0, res_rel["mean_reward"], res_rel["std_reward"], res_rel["safe_pct"], res_rel["fuel_pct"], res_rel["oof_pct"]])

    csv_path = "results/evaluation_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Agent",
            "Fuel Cap",
            "Cutoff Mode",
            "Penalty Scale",
            "Mean Reward",
            "Std Reward",
            "Safe Landing (%)",
            "Remaining Fuel (%)",
            "Out-of-Fuel Crash (%)",
        ])
        writer.writerows(rows)

    print("\n=== 100-EPISODE EVALUATION SUMMARY ===")
    for r in rows:
        print(f"{r[0]:28s} | Cap={str(r[1]):4s} | Mode={r[2]:7s} | Safe={r[6]:5.1f}% | FuelLeft={r[7]:5.1f}% | OOF={r[8]:5.1f}%")

    # Generate Figure 4: Flexibility Ablation Chart
    caps = [100, 150, 250]
    hard_safe = [r[6] for r in rows if r[0] == "Fuel-Aware DQN"]
    res_safe = [r[6] for r in rows if r[0] == "Fuel-Aware (Reserve)"]
    rel_safe = [r[6] for r in rows if r[0] == "Fuel-Aware (Reserve+Relaxed)"]

    x = np.arange(len(caps))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
    ax.bar(x - width, hard_safe, width, label="Hard Cutoff (Standard)", color="#2b7bba")
    ax.bar(x, res_safe, width, label="Reserve Throttle Mode (15% Threshold)", color="#2ca02c")
    ax.bar(x + width, rel_safe, width, label="Reserve + Relaxed Penalty (scale=0.0)", color="#ff7f0e")

    ax.set_ylabel("Safe Landing Success Rate (%)")
    ax.set_title("Impact of Flexible Cutoff & Reward Relaxation (100 Test Episodes)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F_max = {c}" for c in caps])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/flexibility_comparison.png")
    plt.close()
    print("\n[SAVED] results/evaluation_summary.csv & results/flexibility_comparison.png")


if __name__ == "__main__":
    main()
