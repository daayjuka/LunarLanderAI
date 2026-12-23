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