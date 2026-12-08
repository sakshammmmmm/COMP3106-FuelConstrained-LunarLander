# Fuel-Constrained Autonomous Lunar Landing via Deep Q-Networks

**Course:** COMP 3106 A – Introduction to Artificial Intelligence (Fall 2026)  
**Author:** Saksham Mahajan (101286250)  

## Overview
This repository implements a Deep Q-Network (DQN) agent trained to solve a custom **fuel-constrained** variant of Gymnasium's `LunarLander-v3` environment. Unlike standard benchmarks with unlimited propellant, `FuelConstrainedLunarLander` enforces a hard fuel cap ($F_{\max}$), appends normalized remaining fuel to the observation vector ($\mathbb{R}^9$), and disables thruster control once propellant reaches zero.

## Repository Structure
- `env_wrapper.py` — Custom Gymnasium wrapper implementing finite propellant mechanics and 9D state augmentation.
- `dqn_agent.py` — PyTorch MLP Q-Network, Experience Replay buffer, Target Network, and $\epsilon$-greedy policy.
- `train.py` — Trains the unconstrained baseline and fuel-aware DQN agents across $F_{\max} \in \{100, 150, 250\}$.
- `evaluate.py` — Runs 100-episode seeded validation suites and generates quantitative CSV tables and plots.
- `demo.py` — Interactive visual runner for live side-by-side demonstrations.

## Setup & Usage
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
