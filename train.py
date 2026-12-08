import os
import gymnasium as gym
import numpy as np
import pandas as pd
from env_wrapper import FuelConstrainedLunarLander
from dqn_agent import DQNAgent


def train_configuration(
    config_name: str,
    max_fuel: float,
    fuel_blind: bool = False,
    episodes: int = 800,
    seed: int = 42,
):
    print(f"\n--- Training {config_name} (max_fuel={max_fuel}, fuel_blind={fuel_blind}) ---")
    base_env = gym.make("LunarLander-v3")
    env = FuelConstrainedLunarLander(base_env, max_fuel=max_fuel, fuel_blind=fuel_blind)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=1e-3,
        gamma=0.99,
        buffer_capacity=50_000,
        batch_size=64,
        target_update_freq=1000,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.994,
        seed=seed,
    )

    logs = []
    best_avg_reward = -np.inf
    recent_rewards = []

    for ep in range(1, episodes + 1):
        state, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, eval_mode=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, float(done))
            agent.update()

            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        recent_rewards.append(total_reward)
        if len(recent_rewards) > 50:
            recent_rewards.pop(0)
        moving_avg = float(np.mean(recent_rewards))

        logs.append({
            "config": config_name,
            "episode": ep,
            "reward": total_reward,
            "moving_avg_50": moving_avg,
            "remaining_fuel_pct": info["fuel_pct"],
            "fuel_depleted": int(info["fuel_depleted"]),
            "epsilon": agent.epsilon,
        })

        if ep >= 50 and moving_avg > best_avg_reward:
            best_avg_reward = moving_avg
            agent.save(f"models/{config_name}_best.pth")

        if ep % 100 == 0 or ep == 1:
            print(
                f"Ep {ep:4d}/{episodes} | Reward: {total_reward:7.2f} | "
                f"50-Ep Avg: {moving_avg:7.2f} | Fuel Left: {info['fuel_pct']:5.1f}% | "
                f"Eps: {agent.epsilon:.3f}"
            )

    agent.save(f"models/{config_name}_final.pth")
    env.close()
    return pd.DataFrame(logs)


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    configs = [
        # 1. Unconstrained (infinite fuel) baseline - also acts as Fuel-Blind model
        {"config_name": "dqn_unconstrained", "max_fuel": np.inf, "fuel_blind": True, "episodes": 800},
        # 2. Fuel-Aware DQN models across tight, moderate, and generous fuel caps
        {"config_name": "dqn_fuel_100", "max_fuel": 100.0, "fuel_blind": False, "episodes": 900},
        {"config_name": "dqn_fuel_150", "max_fuel": 150.0, "fuel_blind": False, "episodes": 900},
        {"config_name": "dqn_fuel_250", "max_fuel": 250.0, "fuel_blind": False, "episodes": 800},
    ]

    all_logs = []
    for cfg in configs:
        df = train_configuration(**cfg, seed=42)
        all_logs.append(df)

    combined_df = pd.concat(all_logs, ignore_index=True)
    combined_df.to_csv("results/training_logs.csv", index=False)
    print("\nTraining complete! Models saved to models/ and logs saved to results/training_logs.csv")


if __name__ == "__main__":
    main()
