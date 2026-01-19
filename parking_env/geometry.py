import numpy as np
from shapely.geometry import Polygon


# ==========================================
# Fahrzeug-Geometrie & Bewegung
# ==========================================

def compute_vehicle_polygon(x, y, theta, length, width):
    """
    Erzeugt ein rotiertes Fahrzeugrechteck als Polygon
    """

    L = length / 2
    W = width / 2

    corners = np.array([
        [L, W],
        [-L, W],
        [-L, -W],
        [L, -W]
    ])

    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])

    rotated = corners @ R.T + np.array([x, y])
    points = np.vstack([rotated, rotated[0]])

    return Polygon(points), points



def update_state(state, speed, steering_angle, car_length):
    """
    Berechnet neuen Zustand basierend auf Ackermann-Approximation
    """

    x0, y0, theta0 = state

    theta = theta0 + (np.tan(steering_angle) * speed / car_length)
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    x = x0 + speed * np.cos(theta)
    y = y0 + speed * np.sin(theta)

    
    return np.array([x, y, theta])
