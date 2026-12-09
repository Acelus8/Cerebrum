import arcade
from game import game_prop
from game.game import Game




if __name__ == "__main__":
    game = Game(width = game_prop.SCREEN[0], height = game_prop.SCREEN[1], title = game_prop.TITLE)

    arcade.run()