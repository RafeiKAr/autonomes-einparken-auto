
import gymnasium as gym
import numpy as np
import random

from gymnasium import spaces
from shapely.geometry import Polygon

from .geometry import compute_vehicle_polygon, update_state
from .rendering import render


# ==========================================
# Gym Environment Klasse
# ==========================================

class ParkingEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # Fahrzeugparameter
        self.car_length = 4.6
        self.car_width = 1.6

        self.agent_length = 4.6
        self.agent_width = 1.6

        self.sidewalk_y = 0.4

        # Umgebung
        self.environment_polygon = Polygon([
            (-10, 2), (10, 2), (10, -10), (-10, -10)
        ])

        self.gehweg_polygon = Polygon([
            (-10, 2), (10, 2), (10, 0), (-10, 0)
        ])

        # Parklücke
        self.car_dist = 7

        self.ziel_bereich = [
            (-(self.car_dist / 2) + 0.2, -0.2),
            ((self.car_dist / 2) - 0.2, -0.2),
            ((self.car_dist / 2) - 0.2, -2.8),
            (-(self.car_dist / 2) + 0.2, -2.8)
        ]

        self.ziel_polygon = Polygon(self.ziel_bereich)

        # Parkende Autos
        self.parked_cars = [
            (-(self.car_dist / 2) - (self.car_length / 2), -1.2),
            ((self.car_dist / 2) + (self.car_length / 2), -1.2)
        ]

        # Startzustände
        self.start_positions = [
            (0, -5, 0),
            (2, -5, np.pi / 2),
            (-2, -5, 0)
        ]

        # Observation Space
        self.observation_space = spaces.Box(
            low=np.array([-10, -10, -np.pi]),
            high=np.array([10, 2, np.pi]),
            dtype=np.float32
        )

        # Action Space
        self.steering_angles = np.deg2rad(np.arange(-45, 50, 5))
        self.velocities = np.array([-3, -2, -1, 1, 2, 3]) / 3.6

        self.action_space = spaces.MultiDiscrete([
            len(self.steering_angles),
            len(self.velocities)
        ])

        self.reset()

    # ==========================================

    def reset(self, seed=None, options=None):

        self.state = np.array(random.choice(self.start_positions))
        self.steps = 0

        self.agent_polygon, self.agent_points = compute_vehicle_polygon(
            *self.state,
            self.agent_length,
            self.agent_width
        )

        return self.state, {}

    # ==========================================

    def step(self, action):

        steer_i, vel_i = action

        steering = self.steering_angles[steer_i]
        speed = self.velocities[vel_i]

        self.state = update_state(self.state, speed, steering, self.agent_length)

        self.agent_polygon, self.agent_points = compute_vehicle_polygon(
            *self.state,
            self.agent_length,
            self.agent_width
        )

        self.steps += 1

        reward = -1
        terminated = False
        truncated = False

        if not self.agent_polygon.within(self.environment_polygon):
            reward = -20
            truncated = True

        elif self.agent_polygon.intersects(self.gehweg_polygon):
            reward = -100
            truncated = True

        elif self.agent_polygon.within(self.ziel_polygon):
            reward = 0
            terminated = True

        return self.state, reward, terminated, truncated, self.steps

    # ==========================================

    def render(self, block):
        render(self, block)
