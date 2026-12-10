import gymnasium as gym
import numpy as np


class FuelConstrainedLunarLander(gym.Wrapper):
    """
    Flexible fuel-constrained wrapper for LunarLander-v3.

    Supports:
      - Finite propellant tank capacity (`max_fuel`, or None/np.inf for unconstrained)
      - Custom main and side thruster burn rates (`main_burn`, `side_burn`)
      - Two depletion regimes (`cutoff_mode`):
          * 'hard'    : Thrusters cut off completely when remaining fuel hits 0.
          * 'reserve' : Below `reserve_threshold` (e.g., 15% fuel), enters low-burn
                        emergency reserve mode (50% burn rate) so the lander retains
                        control authority until total exhaustion.
      - Adjustable fuel-cost reward shaping (`fuel_penalty_scale`) to relax or
        tighten the effective negative reward of firing thrusters.
      - Optional 9D state augmentation appending normalized fuel f_t = F_t / F_max.
    """

    def __init__(
        self,
        env,
        max_fuel=150.0,
        fuel_aware=True,
        main_burn=1.0,
        side_burn=0.3,
        cutoff_mode="hard",
        reserve_threshold=0.15,
        fuel_penalty_scale=1.0,
    ):
        super().__init__(env)
        if cutoff_mode not in ("hard", "reserve"):
            raise ValueError(f"cutoff_mode must be 'hard' or 'reserve', got {cutoff_mode}")

        self.max_fuel = None if (max_fuel is None or np.isinf(max_fuel)) else float(max_fuel)
        self.fuel_aware = bool(fuel_aware)
        self.main_burn = float(main_burn)
        self.side_burn = float(side_burn)
        self.cutoff_mode = cutoff_mode
        self.reserve_threshold = float(reserve_threshold)
        self.fuel_penalty_scale = float(fuel_penalty_scale)

        self.remaining_fuel = self.max_fuel if self.max_fuel is not None else np.inf
        self.out_of_fuel_steps = 0
        self.reserve_steps = 0

        low = self.env.observation_space.low
        high = self.env.observation_space.high
        if self.fuel_aware:
            low = np.append(low, 0.0).astype(np.float32)
            high = np.append(high, 1.0).astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _fuel_ratio(self):
        if self.max_fuel is None or self.max_fuel <= 0:
            return 1.0
        return float(np.clip(self.remaining_fuel / self.max_fuel, 0.0, 1.0))

    def _augment_obs(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if self.fuel_aware:
            return np.append(obs, np.float32(self._fuel_ratio()))
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.remaining_fuel = self.max_fuel if self.max_fuel is not None else np.inf
        self.out_of_fuel_steps = 0
        self.reserve_steps = 0
        info["remaining_fuel"] = self.remaining_fuel
        info["fuel_ratio"] = self._fuel_ratio()
        info["cutoff_mode"] = self.cutoff_mode
        return self._augment_obs(obs), info

    def step(self, action):
        action = int(action)
        executed_action = action
        in_reserve = False

        if self.max_fuel is not None:
            ratio = self._fuel_ratio()
            if self.remaining_fuel <= 1e-6:
                executed_action = 0
                if action != 0:
                    self.out_of_fuel_steps += 1
            else:
                burn = 0.0
                if action == 2:
                    burn = self.main_burn
                elif action in (1, 3):
                    burn = self.side_burn

                if self.cutoff_mode == "reserve" and ratio <= self.reserve_threshold and burn > 0.0:
                    in_reserve = True
                    burn *= 0.5
                    self.reserve_steps += 1

                self.remaining_fuel = max(0.0, self.remaining_fuel - burn)

        obs, reward, terminated, truncated, info = self.env.step(executed_action)

        # Relax or tighten thruster fuel penalty if fuel_penalty_scale != 1.0
        if self.fuel_penalty_scale != 1.0 and executed_action != 0:
            base_penalty = 0.30 if executed_action == 2 else 0.03
            reward += base_penalty * (1.0 - self.fuel_penalty_scale)

        info["remaining_fuel"] = self.remaining_fuel
        info["fuel_ratio"] = self._fuel_ratio()
        info["out_of_fuel"] = bool(self.max_fuel is not None and self.remaining_fuel <= 1e-6)
        info["in_reserve"] = in_reserve
        info["executed_action"] = executed_action
        return self._augment_obs(obs), reward, terminated, truncated, info
