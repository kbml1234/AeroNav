from src.astar import astar
from src.drone_env import ACTIONS

# (row change, col change) to action number
DIRECTION_TO_ACTION = {change: action for action, change in ACTIONS.items()}


def next_action(grid, pos, goal):
    # replan every step so A* recovers after a gust
    route = astar(grid, pos, goal)
    if route == None or len(route) < 2:
        return None
    first = route[0]
    second = route[1]
    change = (second[0] - first[0], second[1] - first[1])
    action = DIRECTION_TO_ACTION[change]
    return action


def run_astar_episode(env, map_seed):
    env.reset(options={"map_seed": map_seed})
    while True:
        action = next_action(env.grid, env.pos, env.goal)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            if terminated:
                end = info["event"]
            else:
                end = "timeout"
            result = {"moves": env.steps, "ending": end}
            return result
