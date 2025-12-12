"""
Gym-compatible wrapper for Car Arena environment.
Allows training with stable-baselines3 and other RL libraries.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any
from .arena_env import CarArenaEnv


class CarArenaGymEnv(gym.Env):
    """
    Single-agent Gym wrapper for Car Arena.
    Other cars are controlled by simple bots.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        use_image_obs: bool = False,
        num_opponents: int = 1,
        max_steps: int = 1500,
        seed: int = 42
    ):
        """
        Args:
            render_mode: 'human' for visualization, None for headless
            use_image_obs: If True, observation is image (CNN), else state vector (MLP)
            num_opponents: Number of opponent bots
            max_steps: Maximum steps per episode
            seed: Random seed
        """
        super().__init__()

        self.render_mode = render_mode
        self.use_image_obs = use_image_obs
        self.num_opponents = num_opponents
        self.max_steps = max_steps
        self._seed = seed

        # Create underlying environment
        self.env = CarArenaEnv(
            num_cars=1 + num_opponents,
            render=(render_mode == "human"),
            seed=seed,
            max_steps=max_steps
        )

        # Action space: [throttle, brake, steering, shoot]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )

        # Observation space
        # State vector: 21 values (включая ammo и can_shoot), Depth: 50x85 pixels, Grayscale: 50x85
        if use_image_obs:
            # Grayscale (50, 85) + Depth (50, 85) + state (21,)
            self.observation_space = spaces.Dict({
                'image': spaces.Box(0, 255, (50, 85, 2), dtype=np.uint8),  # Grayscale + Depth
                'state': spaces.Box(-np.inf, np.inf, (21,), dtype=np.float32)
            })
        else:
            # State vector (21,) + flattened depth features (85,) = 106
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(106,), dtype=np.float32
            )

        self.agent_idx = 0  # Our agent is always index 0
        self._opponent_agents = self._create_opponents()

    def _create_opponents(self):
        """Create simple opponent agents."""
        from .base_agent import RandomAgent

        opponents = []
        for i in range(self.num_opponents):
            opponents.append(RandomAgent(name=f"Bot_{i}"))
        return opponents

    def _get_obs(self, raw_obs: Dict) -> np.ndarray:
        """Convert raw observation to gym observation."""
        obs = raw_obs[self.agent_idx]

        if self.use_image_obs:
            # Combine grayscale and depth
            grayscale = obs['grayscale']  # (50, 85)
            depth = obs['depth']  # (50, 85)
            depth_normalized = np.clip(depth / 20.0 * 255, 0, 255).astype(np.uint8)
            # Stack grayscale and depth as 2-channel image
            image = np.stack([grayscale, depth_normalized], axis=-1)
            return {'image': image, 'state': obs['state']}
        else:
            # Flatten state + depth features
            state = obs['state']  # (19,)
            depth = obs['depth']  # (50, 85)

            # Extract depth features: mean of each column (85 values)
            depth_features = np.clip(depth.mean(axis=0) / 20.0, 0, 1).astype(np.float32)

            return np.concatenate([state, depth_features])

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment."""
        if seed is not None:
            self._seed = seed
            self.env._rng.seed(seed)
            np.random.seed(seed)

        raw_obs = self.env.reset()

        for opp in self._opponent_agents:
            opp.reset()

        obs = self._get_obs(raw_obs)
        info = {}

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step."""
        # Prepare actions for all cars
        actions = {self.agent_idx: action}

        # Get opponent actions using stored observations from previous step
        for i, opp in enumerate(self._opponent_agents, start=1):
            if i < len(self.env.cars) and self.env.cars[i].alive:
                # Simple opponent behavior - just go forward with random steering
                actions[i] = np.array([0.6, 0.0, np.random.uniform(-0.3, 0.3)], dtype=np.float32)
            else:
                actions[i] = np.zeros(3, dtype=np.float32)

        # Step environment
        raw_obs, rewards, dones, info = self.env.step(actions)

        # Get our agent's observation and reward
        obs = self._get_obs(raw_obs)
        reward = rewards[self.agent_idx]
        terminated = dones[self.agent_idx]
        truncated = self.env.steps_done >= self.max_steps

        # Additional info
        car = self.env.cars[self.agent_idx]
        step_info = {
            'energy': car.energy,
            'score': car.score,
            'alive': car.alive,
            'steps': self.env.steps_done
        }

        return obs, reward, terminated, truncated, step_info

    def render(self):
        """Render the environment."""
        if self.render_mode == "rgb_array":
            # Return camera view (grayscale)
            obs = self.env._get_observations()
            return obs[self.agent_idx]['grayscale']
        return None

    def close(self):
        """Close the environment."""
        self.env.close()


class CarArenaVecEnv:
    """Vectorized environment for parallel training."""

    def __init__(self, num_envs: int = 4, **kwargs):
        self.num_envs = num_envs
        self.envs = [CarArenaGymEnv(seed=42 + i, **kwargs) for i in range(num_envs)]

    def reset(self):
        obs_list = []
        for env in self.envs:
            obs, _ = env.reset()
            obs_list.append(obs)
        return np.stack(obs_list)

    def step(self, actions):
        obs_list, rewards, terminateds, truncateds, infos = [], [], [], [], []
        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
            obs_list.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)
        return np.stack(obs_list), np.array(rewards), np.array(terminateds), np.array(truncateds), infos

    def close(self):
        for env in self.envs:
            env.close()


# Register with gymnasium
def register_env():
    """Register Car Arena environment with gymnasium."""
    try:
        gym.register(
            id='CarArena-v0',
            entry_point='gym_wrapper:CarArenaGymEnv',
            max_episode_steps=1500,
        )
    except:
        pass  # Already registered


if __name__ == "__main__":
    # Test the wrapper
    print("Testing Gym wrapper...")

    env = CarArenaGymEnv(render_mode=None, use_image_obs=False, num_opponents=1)
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")

    total_reward = 0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 20 == 0:
            print(f"Step {step}: reward={reward:.2f}, energy={info['energy']:.1f}, score={info['score']:.1f}")

        if terminated or truncated:
            print(f"Episode ended at step {step}")
            break

    print(f"Total reward: {total_reward:.2f}")
    env.close()
    print("Test complete!")
