import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
from datetime import datetime
import pygame 

# НАЛАШТУВАННЯ
ENV_NAME = "CliffWalking-v1"
TRAIN_EPISODES = 4000
MAX_STEPS = 200
LEARNING_RATE = 0.15
DISCOUNT_RATE = 0.99
EPSILON_START = 1.0
EPSILON_DECAY = 0.001
EPSILON_MIN = 0.02

MAX_WATCH_TIME_UNTRAINED = 15.0  # секунд для нетренованого агента


# ФУНКЦІЇ
def save_plots(rewards, folder="rl_experiments"):
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{folder}/cliffwalking_qlearning_{timestamp}.png"

    plt.figure(figsize=(11, 5))
    plt.plot(rewards, color='lightblue', alpha=0.4, label='Raw Reward per Episode')
    
    window = 100
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards)), moving_avg, color='darkblue', lw=2.4, label=f'Moving Avg ({window} eps)')
    
    plt.title(f"Q-Learning on {ENV_NAME} — Learning Curve")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"📈 Графік збережено: {filename}")

def watch_agent(q_table=None, delay=0.35, episodes=3):
    env = gym.make(ENV_NAME, render_mode="human")
    
    is_untrained = q_table is None
    max_time = MAX_WATCH_TIME_UNTRAINED if is_untrained else 999999.0
    
    # Для нетренованого агента робимо швидший delay, щоб побачити більше рухів
    actual_delay = 0.05 if is_untrained else delay
    
    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        start_time = time.time()
        
        mode_text = 'ВИПАДКОВИЙ' if is_untrained else 'тренований'
        print(f"\n▶ Епізод {ep} ({mode_text} агент)")
        
        while not done:
            elapsed = time.time() - start_time
            if is_untrained and elapsed >= max_time:
                print(f"  Кроків: {steps} | Нагорода: {total_reward}")
                break
            
            if q_table is None:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            state = next_state
            done = terminated or truncated
            
            time.sleep(actual_delay)
            
            if steps >= 1500:
                print(f"   Досягнуто 1500 кроків — примусово завершено")
                break
        
        # Пауза, щоб побачити фінальний стан
        time.sleep(1.0)
        
        print(f"   Епізод {ep} завершено | Кроків: {steps} | Нагорода: {total_reward}")
        
        # Явно оновлюємо екран перед закриттям епізоду
        env.render()
        
        try:
            pygame.display.quit()
            pygame.quit()
        except:
            pass
    
    env.close()

    try:
        pygame.quit()
        print("Pygame закрито")
    except:
        pass
    
    time.sleep(0.5)  

def train_agent():
    env = gym.make(ENV_NAME)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    q_table = np.zeros((n_states, n_actions))
    
    epsilon = EPSILON_START
    rewards_history = []
    
    print(f" Тренуємо Q-learning на {ENV_NAME} | {TRAIN_EPISODES} епізодів")
    
    for episode in tqdm(range(TRAIN_EPISODES)):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        
        for _ in range(MAX_STEPS):
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            best_next = np.max(q_table[next_state])
            q_table[state, action] += LEARNING_RATE * (
                reward + DISCOUNT_RATE * best_next - q_table[state, action]
            )
            
            state = next_state
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        rewards_history.append(episode_reward)
        epsilon = max(EPSILON_MIN, epsilon - EPSILON_DECAY)
    
    env.close()
    return q_table, rewards_history

# ЗАПУСК
if __name__ == "__main__":
    print(f"{ENV_NAME} — Q-learning demo\n")
    
    # 1. Нетренований агент
    input("Натисни Enter, щоб подивитись НЕТРЕНОВАНОГО агента...")
    watch_agent(q_table=None, delay=0.35, episodes=1)
    
    # 2. Тренування
    input("\nНатисни Enter, щоб почати ТРЕНУВАННЯ...")
    q_table, rewards = train_agent()
    
    print("\nТренування завершено!")
    save_plots(rewards)
    
    # 3. Тренований агент
    while True:
        resp = input("\nНатисни Enter, щоб подивитись ТРЕНОВАНОГО агента (q — вихід) ").strip().lower()
        if resp in ['q', 'quit', 'вихід', 'exit']:
            break
        watch_agent(q_table=q_table, delay=0.25, episodes=1)