from parking_env import ParkingEnv
#from .rendering import render


# Test der Umgebung mit Visualisierung
rewards = [0]
new_state = None
done = False
truncated = False
terminated = False

env = ParkingEnv()
state, _ = env.reset()
env.render(block=False)
step = 0
done = False

while not done:
    action = env.action_space.sample()
    new_state, reward, terminated, truncated, step = env.step(action)
    print(f"Steps: +{step}") if step % 10000 == 0 else None
    done = terminated
    rewards[0] += reward

if done:
    print(f"\n\nEnd_State:{new_state}  \ndone: {done} \nRewards: {rewards} \nStep:{step}")
    env.render(block=True)

