import gym
from gym import spaces
import numpy as np
import rvo2
from collections import deque
import math

# ------------------------------------------------------------------ #
#  default ("ground‑truth") params & helper
# ------------------------------------------------------------------ #
from agent_parameters import AGENT_PARAMS, assign_positions


class CrowdSimEnv(gym.Env):

    def __init__(self,
                 num_humans=10,
                 num_states=16,
                 continuous=True,
                 robot_enabled=False):
        super().__init__()

        # ---- global constants --------------------------------------------
        self.time_step = 0.1
        self.human_radius = 0.30
        self.human_max_speed = 0.15
        self.num_humans = num_humans
        self.num_states = num_states
        self.continuous = continuous

        # ---- parameter source -------------------------------------------
        # if caller did not supply, fall back to ground‑truth defaults
        self.agent_params = AGENT_PARAMS
        print(f'Environment using agent parameters: {self.agent_params}')

        # ---- optional fixed robot ---------------------------------------
        self.robot_enabled = robot_enabled
        if robot_enabled:
            self.robot_position = np.array([5.0, 5.0])
        self.robot_size = 0.3  # for group goal offset

        # ---- create RVO simulator ---------------------------------------
        self.sim = rvo2.PyRVOSimulator(
            self.time_step, 15, 10, 5.0, 5.0,
            self.human_radius, self.human_max_speed
        )

        # -----------------------------------------------------------------
        # initialise humans and their *individual* parameters
        # -----------------------------------------------------------------
        self.humans = []          # [(start, goal), …]
        self.human_params = []    # [dict, dict, …]

        positions = assign_positions(num_agents=self.num_humans,
                                     agent_params=self.agent_params)

        for i in range(self.num_humans):
            start, goal = positions[i]
            self.humans.append((tuple(start), tuple(goal)))

            if i in self.agent_params:
                self.human_params.append(self.agent_params[i])
            else:
                # sensible default fall‑back
                self.human_params.append({
                    'comfort_distance': 2,
                    'reaction_time': 0.5,
                    'aggressiveness': 1.0,
                    'time_urgency': 1.2,
                    'group': None,
                    'risk_tolerance': 1.0,
                    'preferred_lateral_passing_distance': 0.3,
                    'attentiveness': 1.0,
                    'preferred_moving_speed': 0.5,
                    'decision_uncertainty': 0.1
                })

                print(f'Warning: agent {i} not in AGENT_PARAMS, using default parameters.')

            self.sim.addAgent(tuple(start))

        # ---- gym spaces --------------------------------------------------
        self.observation_space = spaces.Box(low=0, high=10,
                                            shape=(self.num_humans * 2,),
                                            dtype=np.float32)
        self.action_space = spaces.Box(low=-self.human_max_speed,
                                       high=self.human_max_speed,
                                       shape=(self.num_humans * 2,),
                                       dtype=np.float32)

        # ---- data holders ------------------------------------------------
        self.trajectory = {i: deque(maxlen=10_000) for i in range(self.num_humans)}
        self.agent_states = {i: deque(maxlen=self.num_states) for i in range(self.num_humans)}
        self.prev_velocities = [np.zeros(2) for _ in range(self.num_humans)]
        self.frame_number = 0
        self.group_leaders = {}          # {group_id: agent_id}

    # =========================== public helpers ============================ #
    def get_human_radius(self):
        return self.human_radius

    def get_human_params(self):
        return self.human_params

    # ============================ gym API ================================= #
    def reset(self):
        # re‑randomise start/goal pairs
        positions = assign_positions(self.num_humans, self.agent_params)
        self.humans.clear()
        for i in range(self.num_humans):
            start, goal = positions[i]
            self.humans.append((tuple(start), tuple(goal)))
            self.sim.setAgentPosition(i, tuple(start))
            self.trajectory[i].clear()
            self.agent_states[i].clear()
            self.prev_velocities[i] = np.zeros(2)

        # group goal adjustment (unchanged)
        groups = {}
        for i, p in enumerate(self.human_params):
            g = p.get('group')
            if g is not None:
                groups.setdefault(g, []).append(i)

        for g, idxs in groups.items():
            base_goal = np.array(self.humans[idxs[0]][1])
            base_pos = np.array(self.humans[idxs[0]][0])
            direction = base_goal - base_pos
            direction = direction / (np.linalg.norm(direction) + 1e-6)
            for j, i in enumerate(idxs):
                offset = j * self.robot_size * direction
                new_goal = np.clip(base_goal + offset, 0, 10)
                self.humans[i] = (self.humans[i][0], tuple(new_goal))

        self.frame_number = 0
        self.group_leaders.clear()
        return self._get_obs()
    
    def update_individual_goal(self, agent_id):
        # Set new goal for an individual agent based on current position.
        current_position = np.array(self.sim.getAgentPosition(agent_id))
        new_goal = np.clip(np.random.uniform(0, 10, size=2), 0, 10)
        self.humans[agent_id] = (tuple(current_position), tuple(new_goal))

    def update_group_goal(self, group, agents, offset=0.6):
        # Generate a new base goal for the group and update each agent's goal with offset.
        new_base_goal = np.clip(np.random.uniform(0, 10, size=2), 0, 10)
        self.group_leaders = {}
        n = len(agents)
        for idx, agent_id in enumerate(agents):
            dx = (idx - (n - 1) / 2) * offset
            new_goal = new_base_goal + np.array([dx, 0])
            new_goal = np.clip(new_goal, 0, 10)
            current_position = np.array(self.sim.getAgentPosition(agent_id))
            self.humans[agent_id] = (tuple(current_position), tuple(new_goal))

    def update_goals(self):
        # 1) Individual agents (not in any group)
        for i in range(self.num_humans):
            if self.human_params[i].get('group', None) is None:
                current_position = np.array(self.sim.getAgentPosition(i))
                goal = np.array(self.humans[i][1])
                # If the agent is close to its goal, pick a new one
                if np.linalg.norm(current_position - goal) < self.human_radius:
                    self.update_individual_goal(i)

        # 2) Group agents
        group_to_agents = {}
        for i in range(self.num_humans):
            group = self.human_params[i].get('group', None)
            if group is not None:
                group_to_agents.setdefault(group, []).append(i)

        # For each group, check whether *any* member is within self.human_radius*3 of the LEADER'S goal
        for group, agents in group_to_agents.items():
            leader = self.group_leaders.get(group)
            if leader is None:
                # In case no leader has been chosen yet; skip or assign a random one if you prefer
                # leader = np.random.choice(agents)
                # self.group_leaders[group] = leader
                continue

            leader_goal = np.array(self.humans[leader][1])
            # Check if ANY agent is close to the LEADER's goal
            any_member_close = False
            for agent_id in agents:
                current_position = np.array(self.sim.getAgentPosition(agent_id))
                dist_to_leader_goal = np.linalg.norm(current_position - leader_goal)
                if dist_to_leader_goal < self.human_radius * 1.5:
                    any_member_close = True
                    break

            # If any member is close to the leader's goal, update the entire group's goal
            if any_member_close:
                self.update_group_goal(group, agents)

    def _apply_human_repulsion(self, agent_id, current_position, desired_velocity):
        # Retrieve the group for the current agent (if any)
        group_id = self.human_params[agent_id].get('group', None)
        for other_id in range(self.num_humans):
            if other_id == agent_id:
                continue
            # If the current agent is part of a group,
            # ignore repulsion from other agents in the same group.
            if group_id is not None and self.human_params[other_id].get('group', None) == group_id:
                continue

            other_position = np.array(self.sim.getAgentPosition(other_id))
            distance = np.linalg.norm(current_position - other_position)
            threshold = (
                self.human_params[agent_id]['comfort_distance'] +
                self.human_params[agent_id]['preferred_lateral_passing_distance']
            )
            if distance < threshold:
                repulsion_direction = (current_position - other_position) / (distance + 1e-6)
                repulsion_strength = (
                    self.human_params[agent_id]['aggressiveness'] *
                    self.human_params[agent_id]['risk_tolerance'] *
                    self.human_params[agent_id]['attentiveness'] *
                    (threshold - distance)
                )
                desired_velocity += repulsion_direction * repulsion_strength
        return desired_velocity

    
    def step(self, action=None):
        # --- GROUP CONTROL SECTION ---
        group_to_agents = {}
        for i in range(self.num_humans):
            group = self.human_params[i].get('group', None)
            if group is not None:
                group_to_agents.setdefault(group, []).append(i)

        # If group leaders have not been assigned, do so randomly.
        if not hasattr(self, 'group_leaders'):
            self.group_leaders = {}
        for group, agents in group_to_agents.items():
            if group not in self.group_leaders:
                self.group_leaders[group] = np.random.choice(agents)

        # Process each group.
        for group, agents in group_to_agents.items():
            leader = self.group_leaders[group]
            leader_pos = np.array(self.sim.getAgentPosition(leader))
            leader_goal = np.array(self.humans[leader][1])
            any_member_reached = False
            for agent_id in agents:
                agent_pos = np.array(self.sim.getAgentPosition(agent_id))
                dist_to_leader_goal = np.linalg.norm(agent_pos - leader_goal)
                # You can adjust this threshold as you like:
                if dist_to_leader_goal < self.human_radius * 1.5:
                    any_member_reached = True
                    break

            if any_member_reached:
                # Entire group is considered to have reached the goal -> stop
                for agent_id in agents:
                    self.sim.setAgentPrefVelocity(agent_id, (0.0, 0.0))
                # Skip any further processing for this group in this timestep
                continue

            # If no one in the group is near the goal, proceed with normal group logic:
            leader_params = self.human_params[leader]  # For convenience

            # --- Leader does "full" planning toward its goal ---
            leader_goal_vector = leader_goal - leader_pos
            distance_to_goal = np.linalg.norm(leader_goal_vector)
            if distance_to_goal > 1e-6:
                leader_desired_direction = leader_goal_vector / distance_to_goal
            else:
                leader_desired_direction = np.array([0.0, 0.0])
            preferred_speed = leader_params['preferred_moving_speed']
            time_urgency = leader_params['time_urgency']
            leader_desired_speed = min(preferred_speed * time_urgency, self.human_max_speed)
            leader_desired_velocity = leader_desired_direction * leader_desired_speed

            # Add decision uncertainty for the leader
            uncertainty_std = leader_params['decision_uncertainty']
            noise_angle = np.random.normal(0, uncertainty_std)
            cos_a = math.cos(noise_angle)
            sin_a = math.sin(noise_angle)
            rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            leader_desired_velocity = rotation_matrix.dot(leader_desired_velocity)

            # Repulsion from robot (if present)
            if hasattr(self, 'robot_position'):
                distance_to_robot = np.linalg.norm(leader_pos - self.robot_position)
                threshold = leader_params['comfort_distance'] + leader_params['preferred_lateral_passing_distance']
                if distance_to_robot < threshold:
                    repulsion_direction = (leader_pos - self.robot_position) / (distance_to_robot + 1e-6)
                    repulsion_strength = (
                        leader_params['aggressiveness'] *
                        leader_params['risk_tolerance'] *
                        leader_params['attentiveness'] *
                        (threshold - distance_to_robot)
                    )
                    leader_desired_velocity += repulsion_direction * repulsion_strength

            # Apply human-human repulsion
            leader_desired_velocity = self._apply_human_repulsion(leader, leader_pos, leader_desired_velocity)

            # Reaction time blending
            reaction_time = leader_params['reaction_time']
            alpha = min(self.time_step / reaction_time, 1.0)
            blended_velocity_leader = alpha * leader_desired_velocity + (1 - alpha) * self.prev_velocities[leader]
            self.prev_velocities[leader] = blended_velocity_leader
            self.sim.setAgentPrefVelocity(leader, tuple(blended_velocity_leader))

            # --- Followers: follow the leader using the LEADER'S params ---
            for i in agents:
                if i == leader:
                    continue 
                follower_current_pos = np.array(self.sim.getAgentPosition(i))
                direction_to_goal = leader_goal - follower_current_pos
                norm_dir = np.linalg.norm(direction_to_goal)
                if norm_dir > 1e-6:
                    desired_direction = direction_to_goal / norm_dir
                else:
                    desired_direction = np.array([0.0, 0.0])

                # Use the leader's parameters for speed, etc.
                follower_desired_speed = min(preferred_speed * time_urgency, self.human_max_speed)
                follower_desired_velocity = desired_direction * follower_desired_speed

                # Repulsion from robot (if applicable)
                if hasattr(self, 'robot_position'):
                    distance_to_robot_follower = np.linalg.norm(follower_current_pos - self.robot_position)
                    threshold_follower = leader_params['comfort_distance'] + leader_params['preferred_lateral_passing_distance']
                    if distance_to_robot_follower < threshold_follower:
                        repulsion_direction_follower = (follower_current_pos - self.robot_position) / (distance_to_robot_follower + 1e-6)
                        repulsion_strength_follower = (
                            leader_params['aggressiveness'] *
                            leader_params['risk_tolerance'] *
                            leader_params['attentiveness'] *
                            (threshold_follower - distance_to_robot_follower)
                        )
                        follower_desired_velocity += repulsion_direction_follower * repulsion_strength_follower

                # Human-human repulsion (using leader params)
                follower_desired_velocity = self._apply_human_repulsion(i, follower_current_pos, follower_desired_velocity)

                # ---- NEW COHESION FORCE ----
                # Add a force if follower gets too far from the leader.
                follow_threshold = 0.5   # Define the maximum allowed distance (tweak as needed)
                follow_force_gain = 3  # Tuning parameter for how strong the pull should be
                distance_to_leader = np.linalg.norm(leader_pos - follower_current_pos)
                if distance_to_leader > follow_threshold:
                    cohesion_direction = (leader_pos - follower_current_pos) / distance_to_leader
                    # The extra force magnitude increases as the distance exceeds the threshold.
                    extra_force = follow_force_gain * (distance_to_leader - follow_threshold)
                    follower_desired_velocity += cohesion_direction * extra_force

                # Reaction time blending (using the leader’s reaction time)
                alpha_follower = min(self.time_step / reaction_time, 1.0)
                blended_velocity_follower = (
                    alpha_follower * follower_desired_velocity +
                    (1 - alpha_follower) * self.prev_velocities[i]
                )
                self.prev_velocities[i] = blended_velocity_follower
                self.sim.setAgentPrefVelocity(i, tuple(blended_velocity_follower))


        # --- INDIVIDUAL AGENTS (Not in any group) ---
        for i in range(self.num_humans):
            if self.human_params[i].get('group', None) is None:
                current_position = np.array(self.sim.getAgentPosition(i))
                goal = np.array(self.humans[i][1])
                goal_vector = goal - current_position
                distance_to_goal = np.linalg.norm(goal_vector)
                if distance_to_goal > 1e-6:
                    desired_direction = goal_vector / distance_to_goal
                else:
                    desired_direction = np.array([0.0, 0.0])

                preferred_speed = self.human_params[i]['preferred_moving_speed']
                time_urgency = self.human_params[i]['time_urgency']
                desired_speed = min(preferred_speed * time_urgency, self.human_max_speed)
                desired_velocity = desired_direction * desired_speed

                # Decision uncertainty
                uncertainty_std = self.human_params[i]['decision_uncertainty']
                noise_angle = np.random.normal(0, uncertainty_std)
                cos_a = math.cos(noise_angle)
                sin_a = math.sin(noise_angle)
                rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                desired_velocity = rotation_matrix.dot(desired_velocity)

                # Robot repulsion
                if hasattr(self, 'robot_position'):
                    distance_to_robot = np.linalg.norm(current_position - self.robot_position)
                    threshold = (self.human_params[i]['comfort_distance'] +
                                self.human_params[i]['preferred_lateral_passing_distance'])
                    if distance_to_robot < threshold:
                        repulsion_direction = (current_position - self.robot_position) / (distance_to_robot + 1e-6)
                        repulsion_strength = (
                            self.human_params[i]['aggressiveness'] *
                            self.human_params[i]['risk_tolerance'] *
                            self.human_params[i]['attentiveness'] *
                            (threshold - distance_to_robot)
                        )
                        desired_velocity += repulsion_direction * repulsion_strength

                # Human-human repulsion
                desired_velocity = self._apply_human_repulsion(i, current_position, desired_velocity)

                # Reaction time
                reaction_time = self.human_params[i]['reaction_time']
                alpha = min(self.time_step / reaction_time, 1.0)
                blended_velocity = alpha * desired_velocity + (1 - alpha) * self.prev_velocities[i]
                self.prev_velocities[i] = blended_velocity
                self.sim.setAgentPrefVelocity(i, tuple(blended_velocity))

        # Advance the simulation
        self.sim.doStep()

        if self.continuous:
            self.update_goals()

        obs = self._get_obs()
        reward = self._compute_reward()
        done = self._check_done()
        info = {}

        self.frame_number += 1
        self._save_trajectory()
        self._calculate_current_state()

        return obs, reward, done, info


    def _get_obs(self):
        obs = []
        for i in range(self.num_humans):
            obs.extend(self.sim.getAgentPosition(i))
        return np.array(obs)

    def _compute_reward(self):
        reward = 0
        for i, human in enumerate(self.humans):
            if np.linalg.norm(np.array(self.sim.getAgentPosition(i)) - np.array(human[1])) < self.human_radius:
                reward += 1  # Reward for reaching the goal.
        return reward

    def _check_done(self):
        return False

    def _save_trajectory(self):
        for i in range(self.num_humans):
            position = self.sim.getAgentPosition(i)
            self.trajectory[i].append((self.frame_number, i + 1, position[0], position[1]))

    def _calculate_current_state(self):
        for agent_id, traj in self.trajectory.items():
            if len(traj) < 2:
                continue
            states = []
            for j in range(1, len(traj)):
                frame_id, _, x, y = traj[j]
                prev_frame_id, _, prev_x, prev_y = traj[j - 1]
                delta_t = self.time_step
                Xd = (x - prev_x) / delta_t
                Yd = (y - prev_y) / delta_t
                if j >= 2:
                    _, _, prev_prev_x, prev_prev_y = traj[j - 2]
                    Xdd = ((x - prev_x) / delta_t - (prev_x - prev_prev_x) / delta_t) / delta_t
                    Ydd = ((y - prev_y) / delta_t - (prev_y - prev_prev_y) / delta_t) / delta_t
                else:
                    Xdd, Ydd = 0.0, 0.0
                H = np.arctan2(Yd, Xd)
                current_state = {
                    "frame_id": frame_id,
                    "X": x,
                    "Y": y,
                    "Xd": Xd,
                    "Yd": Yd,
                    "Xdd": Xdd,
                    "Ydd": Ydd,
                    "H": H
                }
                states.append(current_state)
            if states:
                self.agent_states[agent_id].extend(states[-self.num_states:])

    def get_trajectory_data(self):
        data = []
        for i in range(self.num_humans):
            data.extend(list(self.trajectory[i]))
        return data

    def get_current_states(self):
        return self.agent_states
