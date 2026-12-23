def custom_reward(reward, next_obs):
    """
    Adds penalties for unsafe landing behaviour
    while preserving the original environment reward.
    """
    height = next_obs[1]
    velocity_x = next_obs[2]
    velocity_y = next_obs[3]
    angle = next_obs[4]

    penalty = 0.0

    # Apply additional penalties near the ground
    if height < 0.3:

        # Excessive downward velocity
        if velocity_y < -0.5:
            penalty += 0.5

        # Excessive horizontal velocity
        if abs(velocity_x) > 0.3:
            penalty += 0.3

        # Excessive tilt
        if abs(angle) > 0.2:
            penalty += 0.3

    return reward - penalty


GROUND_ENGINE_PENALTY = 0.3


def ground_engine_penalty(reward, obs, action):
    """
    Penalises firing any engine while both legs are already on the ground,
    so that the agent learns to shut down after touchdown.
    """
    if obs[6] and obs[7] and action != 0:
        return reward - GROUND_ENGINE_PENALTY
    return reward
