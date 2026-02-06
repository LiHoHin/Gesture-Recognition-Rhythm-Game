import subprocess
import sys
from pathlib import Path

# Simple launcher for choosing a song and starting the game

MENU = {
    "1": ("Mary had a little lamb", "map/lamb.mp3"),
    "2": ("London bridge is falling down", "map/london.mp3"),
}


def main():
    base_dir = Path(__file__).resolve().parent

    print("Choose a song to play:")
    for key, (title, _) in MENU.items():
        print(f"  {key}. {title}")
    print("  q. Quit")

    choice = input("Enter choice (1/2 or q): ").strip()
    if choice.lower() == "q":
        print("Goodbye!")
        return

    if choice not in MENU:
        print("Invalid choice. Exiting.")
        return

    title, music_rel = MENU[choice]
    music_path = base_dir / music_rel

    if not music_path.exists():
        print(f"Music file not found: {music_path}")
        return

    print(f"Starting game with '{title}'...")
    cmd = [sys.executable, "game_main.py", "--music", str(music_path)]
    subprocess.run(cmd, cwd=base_dir)


if __name__ == "__main__":
    main()
