import cv2
import mediapipe as mp
import pygame
import sys
import random
import time

# ========== Hand tracking setup ==========
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ========== Snake game setup (pygame) ==========
pygame.init()

GRID_SIZE = 20          
GRID_WIDTH = 30         
GRID_HEIGHT = 20        
WINDOW_WIDTH = GRID_WIDTH * GRID_SIZE
WINDOW_HEIGHT = GRID_HEIGHT * GRID_SIZE

screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Snake with Finger Control (Index finger direction)")
clock = pygame.time.Clock()
font = pygame.font.SysFont("arial", 24)

# Colors (R, G, B)
BLACK = (0, 0, 0)
GREEN = (0, 180, 0)
RED = (200, 0, 0)
WHITE = (255, 255, 255)

def draw_text(surface, text, pos, color=WHITE):
    img = font.render(text, True, color)
    surface.blit(img, pos)

def random_food_position(snake):
    while True:
        x = random.randint(0, GRID_WIDTH - 1)
        y = random.randint(0, GRID_HEIGHT - 1)
        if (x, y) not in snake:
            return (x, y)

def reset_game():
    snake = [(GRID_WIDTH // 2, GRID_HEIGHT // 2)]
    direction = (1, 0)  
    food = random_food_position(snake)
    score = 0
    return snake, direction, food, score

snake, direction, food, score = reset_game()
last_direction_change = 0.0

# ========== Camera setup ==========
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    sys.exit(1)

def get_finger_direction(frame, results):
    """
    Use index finger tip relative to wrist to decide direction.
    Returns one of: (1,0), (-1,0), (0,-1), (0,1) or None if no hand.
    """
    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]
    h, w, _ = frame.shape

    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]


    wx, wy = wrist.x * w, wrist.y * h
    tx, ty = tip.x * w, tip.y * h

    dx = tx - wx
    dy = ty - wy

   
    if abs(dx) < 15 and abs(dy) < 15:
        return None

    
    if abs(dx) > abs(dy):
        
        if dx > 0:
            return (1, 0)   # Right
        else:
            return (-1, 0)  # Left
    else:
        
        if dy < 0:
            return (0, -1)  # Up
        else:
            return (0, 1)   # Down

def main_loop():
    global snake, direction, food, score, last_direction_change

    running = True
    game_over = False

    while running:
        # --- Handle Pygame events ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # --- Read frame from webcam and detect hand ---
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam")
            break

        frame = cv2.flip(frame, 1)  # mirror for more natural control
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS
                )

        new_dir = get_finger_direction(frame, results)

        # Display status on camera window
        direction_name = ""
        if direction == (1, 0):
            direction_name = "RIGHT"
        elif direction == (-1, 0):
            direction_name = "LEFT"
        elif direction == (0, -1):
            direction_name = "UP"
        elif direction == (0, 1):
            direction_name = "DOWN"

        cv2.putText(
            frame,
            f"Snake dir: {direction_name}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        cv2.putText(
            frame,
            "Move index finger relative to wrist to steer",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow("Webcam - Finger Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            running = False

        # --- Update direction with some cooldown to avoid jitter ---
        now = time.time()
        if new_dir is not None and now - last_direction_change > 0.15:
            # prevent reverse direction (snake cannot go back over itself)
            if not (new_dir[0] == -direction[0] and new_dir[1] == -direction[1]):
                direction = new_dir
                last_direction_change = now

        # --- Game logic only if not over ---
        if not game_over:
            # move snake
            head_x, head_y = snake[0]
            dx, dy = direction
            new_head = ((head_x + dx) % GRID_WIDTH, (head_y + dy) % GRID_HEIGHT)

            # collision with itself
            if new_head in snake:
                game_over = True
            else:
                snake.insert(0, new_head)

                if new_head == food:
                    score += 1
                    food = random_food_position(snake)
                else:
                    snake.pop()

        # --- Draw game ---
        screen.fill(BLACK)

        # draw snake
        for (x, y) in snake:
            pygame.draw.rect(
                screen,
                GREEN,
                (x * GRID_SIZE, y * GRID_SIZE, GRID_SIZE, GRID_SIZE)
            )

        # draw food
        pygame.draw.rect(
            screen,
            RED,
            (food[0] * GRID_SIZE, food[1] * GRID_SIZE, GRID_SIZE, GRID_SIZE)
        )

        draw_text(screen, f"Score: {score}", (10, 10))

        if game_over:
            draw_text(screen, "GAME OVER - Press R to restart", (60, WINDOW_HEIGHT // 2))
            # check for R key to reset
            keys = pygame.key.get_pressed()
            if keys[pygame.K_r]:
                snake, direction, food, score = reset_game()
                game_over = False

        pygame.display.flip()
        clock.tick(10)  # game FPS

    # --- Clean up ---
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main_loop()
