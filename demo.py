import argparse
import time
import gymnasium as gym
from env_wrapper import FuelConstrainedLunarLander
from dqn_agent import DQNAgent


def run_visual_demo(mode: str, max_fuel: float, episodes: int, seed: int):
    if mode == "blind":
        model_path = "models/dqn_unconstrained_best.pth"
        fuel_blind = True
        title = f"FUEL-BLIND DQN (F_max={max_fuel})"
    else:
        cap_int = int(max_fuel)
        model_path = f"models/dqn_fuel_{cap_int}_best.pth"
        fuel_blind = False
        title = f"FUEL-AWARE DQN (F_max={max_fuel})"

    base_env = gym.make("LunarLander-v3", render_mode="human")
    env = FuelConstrainedLunarLander(base_env, max_fuel=max_fuel, fuel_blind=fuel_blind)

    agent = DQNAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n)
    agent.load(model_path)

    print(f"\n==========================================")
    print(f"RUNNING DEMO: {title}")
    print(f"==========================================")

    for ep in range(1, episodes + 1):
        state, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        step_count = 0
        done = False

        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step_count += 1

            if step_count % 25 == 0 or info["fuel_depleted"]:
                status = "OUT OF FUEL!" if info["fuel_depleted"] else f"Fuel: {info['fuel_pct']:5.1f}%"
                print(f"  [Ep {ep} | Step {step_count:3d}] {status} | Cumulative Reward: {total_reward:7.2f}")

            time.sleep(0.015)

        outcome = "SAFE LANDING" if total_reward >= 200 else ("CRASH (OUT OF FUEL)" if info["fuel_depleted"] else "CRASH / INCOMPLETE")
        print(f"--> Episode {ep} Result: {outcome} | Final Score: {total_reward:.2f} | Fuel Left: {info['fuel_pct']:.1f}%\n")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COMP 3106 Live Demonstration Script")
    parser.add_argument("--mode", choices=["blind", "aware"], default="aware", help="Choose 'blind' or 'aware' agent")
    parser.add_argument("--fuel", type=float, default=150.0, choices=[100.0, 150.0, 250.0], help="Fuel tank limit")
    parser.add_argument("--episodes", type=int, default=2, help="Number of visual episodes to run")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducibility")
    args = parser.parse_args()

    run_visual_demo(mode=args.mode, max_fuel=args.fuel, episodes=args.episodes, seed=args.seed)
