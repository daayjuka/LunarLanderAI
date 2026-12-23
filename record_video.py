import argparse
import os

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from main import make_agent, MODEL_DIR
from agents import DQNAgent, QLearningAgent

VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--agent", choices=["dqn", "qlearning"],
                        default="dqn")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    model_path = os.path.join(MODEL_DIR, args.model)

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    env = gym.make("LunarLander-v3", render_mode="rgb_array")

    env = RecordVideo(
        env,
        video_folder=VIDEO_DIR,
        episode_trigger=lambda episode: episode == 0,
        name_prefix=os.path.splitext(args.model)[0]
    )

    try:
        agent = make_agent(args.agent, env, args.seed)

        assert isinstance(agent, (DQNAgent, QLearningAgent))

        agent.load(model_path)
        agent.epsilon = 0.0

        obs, _ = env.reset(seed=args.seed)
        done = False
        total_reward = 0.0

        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated

        print(f"Total reward: {total_reward:.2f}")

    finally:
        env.close()

    print("Video saved to videos/ folder.")


if __name__ == "__main__":
    main()