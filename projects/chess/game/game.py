import arcade
# from game.GameMenu import GameMenu
from game.MainMenu import MainMenu


class Game(arcade.Window):

    def __init__(self, width, height, title):
        super().__init__(width, height, title, antialiasing=False, fullscreen=True)
        arcade.get_window().ctx.default_texture_filter = arcade.gl.NEAREST

        self.views = {
            "main": MainMenu(),
            
        }

        self.show_view(self.views["main"])

    def change(self, name):
        self.show_view(self.views[name])

        # self.main.change("game") <<< main menu
