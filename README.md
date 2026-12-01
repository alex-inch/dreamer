# dreamer

Dreamer world-model RL implementation in JAX / Flax NNX, supporting both vector state and image observations.

## Installation

Add directly from GitHub with `uv`:

```bash
uv add "dreamer @ git+https://github.com/alex-inch/dreamer.git"
```

With hardware acceleration extras:

```bash
uv add "dreamer[cuda] @ git+https://github.com/alex-inch/dreamer.git"
# or on Apple Silicon:
uv add "dreamer[mps] @ git+https://github.com/alex-inch/dreamer.git"
```

## Quick start

```python
import gymnasium as gym
from dreamer import Dreamer, DreamerConfig

env = gym.make("Pendulum-v1")
agent = Dreamer.from_env(env, config=DreamerConfig(observation_type="state"))

obs, _ = env.reset(seed=0)
action = agent.predict(obs, is_first=True)
next_obs, reward, terminated, truncated, _ = env.step(action)
agent.observe(obs, action, next_obs, reward, terminated, truncated)
metrics = agent.train()
```
