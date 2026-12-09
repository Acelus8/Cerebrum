from pathlib import Path
import arcade


ASSETS = Path(__file__).parent / "all"


def extractor(path):
    folder = Path(ASSETS / path)

    files = list(folder.glob("*.png"))
    cfiles = []
    for o in files:
        texture = arcade.load_texture(o)
        cfiles.append(texture)
    files = cfiles
    return files


def mp3_extractor(path):
    # folder = Path(ASSETS / path)

    # files = list(folder.glob("*.mp3"))
    # cfiles = []
    # for o in files:
    #     sound = arcade.load_sound(o)
    #     cfiles.append(sound)
    # files = cfiles

    sound = arcade.load_sound(Path(ASSETS / path))

    return sound


def entity_anim_extractor(path):
    path = Path(ASSETS / path)
    animations = {}

    for angle_folder in path.iterdir():
        if not angle_folder.is_dir():
            continue

        frames = []

        for image in sorted(angle_folder.glob("*.png"), key=lambda x: int(x.stem)):
            frames.append(arcade.load_texture(image))

        animations[int(angle_folder.name)] = tuple(frames)

    return animations



