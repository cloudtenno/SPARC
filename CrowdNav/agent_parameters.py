import numpy as np

# Dictionary with individual agent parameters keyed by agent id.
# You can customize each agent's parameters here.
AGENT_PARAMS = {
    0: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    1: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    2: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    3: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    4: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    5: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    6: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    7: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    8: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    9: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    10: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    11: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    12: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    13: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    },
    14: {
        'comfort_distance': 0.7,
        'reaction_time': 0.5,
        'aggressiveness': 1.0,
        'time_urgency': 1.2,
        'group': None,
        'risk_tolerance': 1.0,
        'preferred_lateral_passing_distance': 1.0,
        'attentiveness': 1.0,
        'preferred_moving_speed': 0.5,
        'decision_uncertainty': 0.1
    }
}

import numpy as np

def assign_positions(num_agents, agent_params, offset=0.6, group_as_single_agent=False):
    positions = {}
    group_agents = {}

    # Collect agents by group.
    for agent_id in range(num_agents):
        params = agent_params.get(agent_id, {})
        group = params.get('group', None)
        if group is not None:
            group_agents.setdefault(group, []).append(agent_id)

    # For each group, assign common starting positions and offset goals.
    for group, agents in group_agents.items():
        group_start = np.random.uniform(0, 10, size=2)
        group_goal = np.random.uniform(0, 10, size=2)
        if group_as_single_agent:
            for agent_id in agents:
                positions[agent_id] = (group_start, group_goal)
        else:
            n = len(agents)
            for i, agent_id in enumerate(agents):
                dx = (i - (n - 1) / 2) * offset
                # Offset along the x-axis.
                goal = group_goal + np.array([dx, 0])
                # Ensure the goal remains within [0, 10] in both dimensions.
                goal = np.clip(goal, 0, 10)
                positions[agent_id] = (group_start, goal)

    # For agents with no group, assign independent random start and goal positions.
    for agent_id in range(num_agents):
        params = agent_params.get(agent_id, {})
        group = params.get('group', None)
        if group is None:
            start = np.random.uniform(0, 10, size=2)
            goal = np.random.uniform(0, 10, size=2)
            goal = np.clip(goal, 0, 10)
            positions[agent_id] = (start, goal)

    return positions
