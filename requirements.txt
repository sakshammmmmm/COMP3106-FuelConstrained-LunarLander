import gymnasium as gym
from gymnasium import spaces
import numpy as np


class FuelConstrainedLunarLander(gym.Wrapper):
    """
    Custom Gymnasium wrapper for LunarLander-v3 enforcing a hard finite propellant budget.
    
    Modifications:
    1. Tracks remaining fuel F_t in [0, max_fuel].
    2. Deducts 1.0 unit for main engine (action 2) and 0.3 units for side thrusters (actions 1, 3).
    3. Overrides thruster actions to 0 (do nothing) once F_t <= 0.
    4. Appends normalized remaining fuel (F_t / max_fuel) to the 8D observation -> 9D state vector.
    """

    MAIN_ENGINE_COST = 1.0
    SIDE_ENGINE_COST = 0.3

    def __init__(self, env: gym.Env, max_fuel: float = 150.0, fuel_blind: bool = False):
        """
        Args:
            env: Base Gymnasium LunarLander-v3 environment.
            max_fuel: Maximum propellant capacity. Use np.inf for unconstrained baseline.
            fuel_blind: If True, returns standard 8D observation (for evaluating infinite-fuel
                        agents inside a fuel-constrained environment).
        """
        super().__init__(env)
        self.max_fuel = float(max_fuel)
        self.fuel_blind = fuel_blind
        self.current_fuel = self.max_fuel

        # Expand observation space from 8D to 9D unless running in fuel-blind ablation mode
        if not self.fuel_blind:
            low = np.append(self.env.observation_space.low, 0.0).astype(np.float32)
            high = np.append(self.env.observation_space.high, 1.0).astype(np.float32)
            self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _get_obs(self, base_obs: np.ndarray) -> np.ndarray:
        if self.fuel_blind:
            return base_obs.astype(np.float32)

        if np.isinf(self.max_fuel):
            norm_fuel = 1.0
        else:
            norm_fuel = np.clip(self.current_fuel / self.max_fuel, 0.0, 1.0)

        return np.append(base_obs, norm_fuel).astype(np.float32)

    def reset(self, **kwargs):
        base_obs, info = self.env.reset(**kwargs)
        self.current_fuel = self.max_fuel
        info["remaining_fuel"] = self.current_fuel
        info["fuel_depleted"] = False
        return self._get_obs(base_obs), info

    def step(self, action: int):
        # Enforce hard resource termination: if out of fuel, override thrusters to 'do nothing' (0)
        if self.current_fuel <= 0.0:
            effective_action = 0
        else:
            effective_action = action
            if effective_action == 2:  # Main engine
                self.current_fuel = max(0.0, self.current_fuel - self.MAIN_ENGINE_COST)
            elif effective_action in (1, 3):  # Left or right orientation engine
                self.current_fuel = max(0.0, self.current_fuel - self.SIDE_ENGINE_COST)

        base_obs, reward, terminated, truncated, info = self.env.step(effective_action)

        # Track telemetry for evaluation metrics
        info["remaining_fuel"] = self.current_fuel
        info["fuel_pct"] = 100.0 if np.isinf(self.max_fuel) else (self.current_fuel / self.max_fuel) * 100.0
        info["fuel_depleted"] = (self.current_fuel <= 0.0)
        info["effective_action"] = effective_action

        return self._get_obs(base_obs), reward, terminated, truncated, info
