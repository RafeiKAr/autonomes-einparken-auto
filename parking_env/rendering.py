
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Rendering: Visualisierung der Umgebung
# ==========================================

def render(env, block=True):

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    # Gehweg
    plt.fill_between([-10, 10], 0, 2, color="gray", alpha=0.5, label='Gehweg')

    # Parkende Autos
    for i, (car_x, car_y) in enumerate(env.parked_cars):
        rect = plt.Rectangle(
            (car_x - env.car_length / 2,
             car_y - env.car_width / 2),
            env.car_length,
            env.car_width,
            fc='blue', edgecolor='black',
            label='Geparktes Auto' if i == 0 else ""
        )
        ax.add_patch(rect)

    # Zielbereich
    ziel = np.array(env.ziel_bereich + [env.ziel_bereich[0]])
    plt.plot(ziel[:, 0], ziel[:, 1], "g--", alpha=0.5, label='Ziel-Parkbereich')

    # Agent
    pts = env.agent_points
    plt.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=2, label='Agentenfahrzeug')
    plt.fill(pts[:, 0], pts[:, 1], "red", alpha=0.5)

    plt.xlim(-10, 10)
    plt.ylim(-10, 2)
    plt.xlabel('X-Position (m)')
    plt.ylabel('Y-Position (m)')
    plt.title(f'Parkumgebung\nstep:{env.steps} & Abstand:{env.car_dist}')

    # Legenden-Duplikate vermeiden
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())

    plt.grid(True)

    if block:
        plt.show()
    else:
        plt.draw()
        plt.pause(0.3)
