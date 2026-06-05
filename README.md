# Q-Learning GridWorld

A reinforcement learning agent trained from scratch using Q-Learning to find the optimal path in a 4x4 grid.

## How It Works

The project simulates a 4x4 grid environment (16 states) where an agent learns to navigate to one of two terminal states:
*   **Terminal States:** Top-left corner (0) and Bottom-right corner (15).
*   **Rewards:** The agent receives a reward of **-1** for every step taken, encouraging it to find the shortest path to an exit.
*   **Grid Physics:** The agent can move Up, Down, Left, or Right. If it attempts to move out of bounds, it remains in its current state but still incurs the -1 penalty.

## Reinforcement Learning Concepts

This implementation uses several core RL concepts to train the agent:

*   **Q-Learning:** An off-policy TD control algorithm used to find the optimal action-selection policy.
*   **Bellman Equation:** The mathematical foundation for updating Q-values based on expected future rewards.
*   **Epsilon-Greedy Exploration:** A strategy to balance exploration (trying new actions) and exploitation (using known best actions).
*   **Epsilon Decay:** Gradually reducing the exploration rate over time as the agent becomes more confident in its learned policy.

## The Q-Learning Formula

The agent updates its knowledge (Q-values) using the following update rule:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

Where:
*   $Q(s, a)$ is the current Q-value for state $s$ and action $a$.
*   $\alpha$ is the learning rate.
*   $r$ is the reward received.
*   $\gamma$ is the discount factor.
*   $\max_{a'} Q(s', a')$ is the maximum predicted reward for the next state.

## How to Run

Ensure you have NumPy installed:

```bash
pip install numpy
```

Run the training script:

```bash
python grid-world.py
```

## Sample Output

After training, the agent's learned policy can be visualized as a grid of optimal moves.

**Policy Grid (Arrows):**
```text
  .   ←   ←   ↓
  ↑   ↖   ←   ↓
  ↑   ↑   ↘   ↓
  ↑   →   →   .
```
*(Note: . represents terminal states)*

**Steps-to-Exit Table:**
```text
[[0, 1, 2, 3],
 [1, 2, 3, 2],
 [2, 3, 2, 1],
 [3, 2, 1, 0]]
```

## Key Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| Episodes | 10,000 | Number of training iterations |
| Learning Rate ($\alpha$) | 0.1 | Determines how much new info overrides old info |
| Discount Factor ($\gamma$) | 0.9 | Importance of future rewards |
| Initial $\epsilon$ | 1.0 | Initial probability of exploration |
| Decay Rate | 0.995 | Rate at which exploration decreases |
| Min $\epsilon$ | 0.01 | Minimum exploration floor |

## Reflections

Building this project from scratch using only NumPy provided a deep understanding of how Q-tables function without the "magic" of high-level ML libraries. The most interesting observation was how the epsilon decay rate significantly impacts convergence speed—decaying too fast leads to suboptimal paths, while decaying too slowly wastes computation on random movements.

## Tech Stack

*   **Language:** Python
*   **Libraries:** NumPy
