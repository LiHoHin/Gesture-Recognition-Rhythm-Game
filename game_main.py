"""
Music rhythm game using webcam-based Rock/Paper/Scissors gestures to hit notes.

Usage:
    python game_rps.py [--music path/to/file.mp3]

Controls:
 - Use rock / paper / scissors hand poses in front of webcam to hit corresponding column notes.

Requirements: see `requirements.txt` in this folder.
"""
import argparse
import time
import os

import cv2
import mediapipe as mp
import pygame

from Note import Note
from game_classifier import classify

# Game settings
WINDOW_W, WINDOW_H = 1280, 720  # wider to fit split layout
CAMERA_W, CAMERA_H = 640, 480
FPS = 30

# Split layout: left half = camera, right half = gameplay
CAMERA_ZONE_W = WINDOW_W // 2
GAMEPLAY_ZONE_X = WINDOW_W // 2
GAMEPLAY_ZONE_W = WINDOW_W // 2

NOTE_SPEED = 300  # pixels per second
HIT_ZONE_Y = int(WINDOW_H * 0.8)
HIT_WINDOW = 60

COLUMNS = ['rock', 'paper', 'scissors']

def load_note_map(music_path):
        notes = []
        if not music_path:
            return notes
        base = os.path.splitext(os.path.basename(music_path))[0]
        # If music_path doesn't have a directory, assume it's in the map/ folder
        dirn = os.path.dirname(music_path) or 'map'
        map_path = os.path.join(dirn, base + '.txt')
        if not os.path.exists(map_path):
            print(f'No note map found at {map_path} — continuing without map')
            return notes
        with open(map_path, 'r', encoding='utf-8') as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                try:
                    if len(parts) < 3:
                        print(f'Invalid line {lineno} in map: "{line}"')
                        continue
                    nid = int(parts[0])
                    ts = int(parts[1])
                    mode = int(parts[2])
                    if mode == 2 and len(parts) >= 4:
                        dur = int(parts[3])
                    else:
                        dur = 0
                    notes.append({'id': nid, 'timestamp_ms': ts, 'mode': mode, 'duration_ms': dur})
                except Exception as e:
                    print(f'Error parsing line {lineno} in map: {e}')
        notes.sort(key=lambda x: x['timestamp_ms'])
        return notes

def load_note_images(image_size=(60, 60)):
    images = {}
    for kind in COLUMNS:
        img_path = f"res/{kind}.png"
        try:
            img = pygame.image.load(img_path)
            img = pygame.transform.scale(img, image_size)
            images[kind] = img
        except Exception as e:
            print(f'Warning: could not load {img_path}: {e}')
            images[kind] = None
    return images


def draw_notes(screen, notes, note_images):
    for n in notes:
        base_color = (0, 200, 0) if n.hit else (50, 50, 200) if n.kind == 'rock' else (200, 50, 50) if n.kind == 'paper' else (200, 200, 50)
        if n.mode == 2:
            length_px = NOTE_SPEED * (n.duration_ms / 1000.0)
            rect_w = 40
            rect_x = int(n.x - rect_w // 2)
            rect_y = int(n.y - length_px)
            rect = pygame.Rect(rect_x, rect_y, rect_w, length_px)
            pygame.draw.rect(screen, base_color, rect)
            pygame.draw.circle(screen, base_color, (int(n.x), rect_y), rect_w // 2)
            pygame.draw.circle(screen, base_color, (int(n.x), int(n.y)), rect_w // 2)
            pygame.draw.circle(screen, (0, 0, 0), (int(n.x), int(n.y)), 8)
            img = note_images.get(n.kind)
            if img:
                img_rect = img.get_rect(center=(int(n.x), int(n.y)))
                screen.blit(img, img_rect)
            else:
                font = pygame.font.SysFont(None, 20)
                txt = font.render(n.kind[0].upper(), True, (0, 0, 0))
                screen.blit(txt, (n.x - txt.get_width() // 2, n.y - txt.get_height() // 2))
        else:
            color = base_color
            pygame.draw.circle(screen, color, (int(n.x), int(n.y)), 30)
            img = note_images.get(n.kind)
            if img:
                img_rect = img.get_rect(center=(int(n.x), int(n.y)))
                screen.blit(img, img_rect)
            else:
                font = pygame.font.SysFont(None, 24)
                txt = font.render(n.kind[0].upper(), True, (0, 0, 0))
                screen.blit(txt, (n.x - txt.get_width() // 2, n.y - txt.get_height() // 2))


def draw_prompts(screen, countdown_started, countdown_start_time, game_started):
    if countdown_started and not game_started:
        countdown_elapsed = time.time() - countdown_start_time
        countdown_num = 3 - int(countdown_elapsed)
        if countdown_num > 0:
            prompt = str(countdown_num)
            font = pygame.font.SysFont(None, 120)
            txt = font.render(prompt, True, (0, 0, 0))
            padding = 30
            rect_w = txt.get_width() + padding * 2
            rect_h = txt.get_height() + padding * 2
            rect_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - rect_w) // 2
            rect_y = (WINDOW_H - rect_h) // 2
            prompt_rect = pygame.Rect(rect_x, rect_y, rect_w, rect_h)
            pygame.draw.rect(screen, (255, 255, 255), prompt_rect, border_radius=12)
            screen.blit(txt, (rect_x + padding, rect_y + padding))
    elif not game_started:
        prompt = "Press space bar to start"
        font = pygame.font.SysFont(None, 48)
        txt = font.render(prompt, True, (0, 0, 0))
        padding = 20
        rect_w = txt.get_width() + padding * 2
        rect_h = txt.get_height() + padding * 2
        rect_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - rect_w) // 2
        rect_y = HIT_ZONE_Y - rect_h - 40
        prompt_rect = pygame.Rect(rect_x, rect_y, rect_w, rect_h)
        pygame.draw.rect(screen, (255, 255, 255), prompt_rect, border_radius=12)
        screen.blit(txt, (rect_x + padding, rect_y + padding))


def draw_volume(screen, volume_rect, volume):
    pygame.draw.rect(screen, (80, 80, 80), volume_rect)
    fill_w = int(volume_rect.width * volume)
    if fill_w > 0:
        pygame.draw.rect(screen, (100, 200, 100), (volume_rect.x, volume_rect.y, fill_w, volume_rect.height))
    pygame.draw.rect(screen, (255, 255, 255), volume_rect, 2)
    vol_font = pygame.font.SysFont(None, 24)
    vol_txt = vol_font.render(f'Volume: {int(volume * 100)}%', True, (0, 0, 0))
    vol_bg_w = vol_txt.get_width() + 10
    vol_bg_h = vol_txt.get_height() + 6
    vol_bg_x = volume_rect.x + volume_rect.width + 5
    vol_bg_y = volume_rect.y - 4
    pygame.draw.rect(screen, (255, 255, 255), (vol_bg_x, vol_bg_y, vol_bg_w, vol_bg_h))
    screen.blit(vol_txt, (vol_bg_x + 5, vol_bg_y + 3))


def draw_scoreboard(screen, score, highest_combo, restart_btn_rect, exit_btn_rect):
    overlay = pygame.Surface((GAMEPLAY_ZONE_W, WINDOW_H), flags=pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 128))
    screen.blit(overlay, (GAMEPLAY_ZONE_X, 0))

    board_w = 400
    board_h = 300
    board_x = GAMEPLAY_ZONE_X + (GAMEPLAY_ZONE_W - board_w) // 2
    board_y = (WINDOW_H - board_h) // 2
    board_rect = pygame.Rect(board_x, board_y, board_w, board_h)
    pygame.draw.rect(screen, (255, 255, 255), board_rect, border_radius=15)

    title_font = pygame.font.SysFont(None, 56)
    title_txt = title_font.render("Game Over", True, (0, 0, 0))
    screen.blit(title_txt, (board_x + (board_w - title_txt.get_width()) // 2, board_y + 20))

    score_font = pygame.font.SysFont(None, 44)
    score_txt = score_font.render(f"Score: {score}", True, (0, 0, 0))
    screen.blit(score_txt, (board_x + (board_w - score_txt.get_width()) // 2, board_y + 90))

    combo_txt = score_font.render(f"Highest Combo: {highest_combo}", True, (0, 0, 0))
    screen.blit(combo_txt, (board_x + (board_w - combo_txt.get_width()) // 2, board_y + 150))

    pygame.draw.rect(screen, (100, 200, 100), restart_btn_rect, border_radius=8)
    pygame.draw.rect(screen, (0, 0, 0), restart_btn_rect, 2, border_radius=8)
    restart_txt = pygame.font.SysFont(None, 28).render("Restart", True, (0, 0, 0))
    screen.blit(restart_txt, (restart_btn_rect.x + (restart_btn_rect.width - restart_txt.get_width()) // 2,
                              restart_btn_rect.y + (restart_btn_rect.height - restart_txt.get_height()) // 2))

    pygame.draw.rect(screen, (200, 100, 100), exit_btn_rect, border_radius=8)
    pygame.draw.rect(screen, (0, 0, 0), exit_btn_rect, 2, border_radius=8)
    exit_txt = pygame.font.SysFont(None, 28).render("Exit", True, (0, 0, 0))
    screen.blit(exit_txt, (exit_btn_rect.x + (exit_btn_rect.width - exit_txt.get_width()) // 2,
                           exit_btn_rect.y + (exit_btn_rect.height - exit_txt.get_height()) // 2))

def game_init():
    pygame.init()
    pygame.mixer.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption('RPS Rhythm Game (press ESC to quit)')
    return screen

def run_game(music_path=None):
    screen = game_init()

    # Pre-start background music (loops until SPACE). Main track loads on start.
    bg_music_path = "res/background.mp3"
    bg_playing = False
    try:
        pygame.mixer.music.load(bg_music_path)
        pygame.mixer.music.play(-1)
        bg_playing = True
    except Exception:
        bg_playing = False

    clock = pygame.time.Clock()

    # Start camera in separate thread-safe capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    notes = []
    scheduled_notes = []
    scheduled_index = 0
    score = 0
    combo = 0
    highest_combo = 0
    current_gesture = None

    # Precompute column x positions (in gameplay zone on right side)
    col_x = [int(GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W * (0.2 + 0.3 * i)) for i in range(len(COLUMNS))]

    scheduled_notes = load_note_map(music_path)

    # Volume control (initialize here so objects exist)
    volume = 0.5
    dragging_volume = False
    volume_rect = pygame.Rect(10, WINDOW_H - 50, 220, 20)
    try:
        pygame.mixer.music.set_volume(volume)
    except Exception:
        pass

    # Load note images
    note_images = load_note_images()

    running = True
    game_started = False
    game_over = False
    countdown_started = False
    countdown_start_time = None
    start_time = None
    
    # Scoreboard buttons (created on demand)
    restart_btn_rect = pygame.Rect(GAMEPLAY_ZONE_X + 50, WINDOW_H - 100, 150, 50)
    exit_btn_rect = pygame.Rect(GAMEPLAY_ZONE_X + GAMEPLAY_ZONE_W - 200, WINDOW_H - 100, 150, 50)
    
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and game_over:
                # Check restart button
                if restart_btn_rect.collidepoint(event.pos):
                    game_started = False
                    game_over = False
                    countdown_started = False
                    notes = []
                    scheduled_index = 0
                    score = 0
                    combo = 0
                    start_time = None
                    countdown_start_time = None
                    try:
                        pygame.mixer.music.stop()
                        pygame.mixer.music.load(bg_music_path)
                        pygame.mixer.music.play(-1)
                    except Exception:
                        pass
                # Check exit button
                elif exit_btn_rect.collidepoint(event.pos):
                    running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and not game_over:
                if volume_rect.collidepoint(event.pos):
                    dragging_volume = True
                    # set immediately
                    rel_x = max(0, min(volume_rect.width, event.pos[0] - volume_rect.x))
                    volume = rel_x / volume_rect.width
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
            elif event.type == pygame.MOUSEBUTTONUP:
                dragging_volume = False
            elif event.type == pygame.MOUSEMOTION and dragging_volume:
                rel_x = max(0, min(volume_rect.width, event.pos[0] - volume_rect.x))
                volume = rel_x / volume_rect.width
                try:
                    pygame.mixer.music.set_volume(volume)
                except Exception:
                    pass
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    volume = min(1.0, volume + 0.05)
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
                elif event.key == pygame.K_DOWN:
                    volume = max(0.0, volume - 0.05)
                    try:
                        pygame.mixer.music.set_volume(volume)
                    except Exception:
                        pass
                elif event.key == pygame.K_SPACE and not game_started and not countdown_started:
                    countdown_started = True
                    countdown_start_time = time.time()
                    try:
                        if bg_playing:
                            pygame.mixer.music.stop()
                    except Exception:
                        pass

        # Camera frame
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Determine gesture
        current_gesture = None
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            gesture = classify(hand_landmarks, CAMERA_W, CAMERA_H)
            current_gesture = gesture

        # Handle countdown: after 3 seconds, start game and music
        if countdown_started and not game_started:
            countdown_elapsed = time.time() - countdown_start_time
            if countdown_elapsed >= 3.0:
                game_started = True
                start_time = time.time()
                try:
                    if music_path:
                        pygame.mixer.music.load(music_path)
                        pygame.mixer.music.set_volume(volume)
                        pygame.mixer.music.play()
                except Exception:
                    pass

        # Check if music finished (game over)
        if game_started and not game_over and music_path:
            try:
                if not pygame.mixer.music.get_busy():
                    game_over = True
            except Exception:
                pass

        # Timing: only advance when game_started
        elapsed_ms = int((time.time() - start_time) * 1000) if game_started and start_time is not None else 0

        # Spawn notes from scheduled map whose (hit) timestamp lead time has arrived
        # Use a fixed spawn lead of 10 seconds (10000 ms) so notes are prepared early for players
        spawn_top_y = -50
        spawn_lead_ms = 10000
        # If the first note begins in less than the spawn room, the condition below will be true at start
        while game_started and scheduled_index < len(scheduled_notes) and elapsed_ms >= (scheduled_notes[scheduled_index]['timestamp_ms'] - spawn_lead_ms):
            template = scheduled_notes[scheduled_index]
            nid = template['id']
            kind = 'rock' if nid == 1 else 'paper' if nid == 2 else 'scissors'
            idx = COLUMNS.index(kind)
            n = Note(kind, col_x[idx], timestamp_ms=template['timestamp_ms'], mode=template['mode'], duration_ms=template['duration_ms'], y=spawn_top_y)
            # adjust initial y so that if we're spawning late we place it correctly according to elapsed time
            # y = HIT_ZONE_Y - NOTE_SPEED * (timestamp_ms - elapsed_ms) / 1000
            try:
                dt_ms = template['timestamp_ms'] - elapsed_ms
                n.y = HIT_ZONE_Y - (NOTE_SPEED * (dt_ms / 1000.0))
            except Exception:
                n.y = spawn_top_y
            notes.append(n)
            scheduled_index += 1

        # Update notes
        if game_started:
            for n in notes:
                n.update(dt)

        # Check hits and holds
        if game_started:
            for n in notes:
                if n.hit:
                    continue
                in_hit_window = (HIT_ZONE_Y - HIT_WINDOW) <= n.y <= (HIT_ZONE_Y + HIT_WINDOW)
                if n.mode == 1:
                    # simple hit note
                    if in_hit_window and current_gesture == n.kind:
                        n.hit = True
                        score += 100 + combo * 10
                        combo += 1
                        if combo > highest_combo:
                            highest_combo = combo
                    elif n.y > WINDOW_H + 100 and not n.hit:
                        combo = 0
                else:
                    # Hold note: start when entering the hit window; continue tracking while the tail hasn't passed.
                    length_px = NOTE_SPEED * (n.duration_ms / 1000.0)
                    tail_y = n.y - length_px
                    tail_passed_hit = tail_y > (HIT_ZONE_Y + HIT_WINDOW)

                    if in_hit_window and current_gesture == n.kind and n.hold_started_at is None:
                        n.hold_started_at = elapsed_ms
                        n.hold_combo_ms = elapsed_ms

                    if n.hold_started_at is not None:
                        if current_gesture == n.kind and not tail_passed_hit:
                            held = elapsed_ms - n.hold_started_at
                            last_tick = getattr(n, 'hold_combo_ms', n.hold_started_at)
                            delta = elapsed_ms - last_tick
                            if delta >= 100:
                                increments = int(delta // 100)
                                combo += increments
                                n.hold_combo_ms = last_tick + increments * 100

                            if held >= n.duration_ms:
                                n.hit = True
                                n.hold_completed = True
                                score += 200 + combo * 20
                                if combo > highest_combo:
                                    highest_combo = combo
                        else:
                            # Gesture broken or tail passed before completion
                            if not n.hit:
                                n.hold_started_at = None
                                n.hold_combo_ms = None
                                combo = 0
                    elif tail_passed_hit and not n.hit:
                        combo = 0

        def should_remove(n):
            if n.mode == 1:
                # Hit note: remove if off-screen or hit and passed
                return n.y > WINDOW_H + 200 or (n.hit and n.y > WINDOW_H + 200)
            else:
                # Hold note: calculate tail position and only remove when tail is off-screen
                length_px = NOTE_SPEED * (n.duration_ms / 1000.0)
                tail_y = n.y - length_px
                # Remove only when the entire hold bar (including tail) has passed off-screen
                return n.y > WINDOW_H + 200 and (n.hit or tail_y > WINDOW_H + 200)

        notes = [n for n in notes if not should_remove(n)]

        screen.fill((0, 0, 0))

        cam_frame = cv2.resize(frame_rgb, (CAMERA_ZONE_W, WINDOW_H))
        cam_surface = pygame.image.frombuffer(cam_frame.tobytes(), (CAMERA_ZONE_W, WINDOW_H), 'RGB')
        screen.blit(cam_surface, (0, 0))

        gameplay_bg = pygame.Surface((GAMEPLAY_ZONE_W, WINDOW_H))
        gameplay_bg.fill((20, 20, 20))
        screen.blit(gameplay_bg, (GAMEPLAY_ZONE_X, 0))

        # Draw columns and hit zone (in gameplay zone only)
        for i, x in enumerate(col_x):
            pygame.draw.rect(screen, (50,50,50), (x-80, 0, 160, WINDOW_H), border_radius=8)
            label = COLUMNS[i]
            font = pygame.font.SysFont(None, 36)
            txt = font.render(label.upper(), True, (255,255,255))
            screen.blit(txt, (x - txt.get_width()//2, HIT_ZONE_Y + 10))

        pygame.draw.line(screen, (255,255,255), (GAMEPLAY_ZONE_X, HIT_ZONE_Y), (WINDOW_W, HIT_ZONE_Y), 3)

        draw_notes(screen, notes, note_images)

        draw_prompts(screen, countdown_started, countdown_start_time, game_started)

        hud_font = pygame.font.SysFont(None, 40)
        hud = hud_font.render(f'Score: {score}  Combo: {combo}  Gesture: {current_gesture or "-"}', True, (0,0,0))
        hud_bg_w = hud.get_width() + 20
        hud_bg_h = hud.get_height() + 10
        pygame.draw.rect(screen, (255, 255, 255), (5, 5, hud_bg_w, hud_bg_h))
        screen.blit(hud, (15, 10))

        draw_volume(screen, volume_rect, volume)

        if game_over:
            draw_scoreboard(screen, score, highest_combo, restart_btn_rect, exit_btn_rect)

        pygame.display.flip()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RPS Rhythm Game')
    parser.add_argument('--music', type=str, default=None, help='Path to music file (mp3/wav) for the game')
    args = parser.parse_args()
    run_game(args.music)