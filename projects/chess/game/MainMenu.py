from game.BaseMenu import BaseMenu
import arcade
from game import GUI as gui
from game import game_prop
from assets.assets import extractor



class MainMenu(BaseMenu):
    def __init__(self):
        super().__init__()
        self.sprite_list = arcade.SpriteList()
        self.current_sprite_list = self.sprite_list
        
        
        
        self.elements = [
    gui.Background(
        width=1920,
        height=1080,
        texture=extractor("gui/main/Background")[0],
        sprite_list = self.sprite_list
    ),

    
    gui.Button(
        game_prop.SCREEN[0] // 2, game_prop.SCREEN[1] - 100,
        size = 8,
        texture_pack=
            extractor("gui/main/StartButton"),
            
        command = lambda window: window.change("game"),
        sprite_list = self.sprite_list
    ),

    
    gui.Button(
        game_prop.SCREEN[0] // 2, 100,
        size = 8,
        texture_pack=
            extractor("gui/main/ExitButton")
            
        ,
        command = lambda window: quit(window),
        sprite_list = self.sprite_list
    )
]

   
   
    def on_show_view (self):
        self.gui_camera = arcade.Camera2D()
    
    
    def setup(self):
        
        
        for el in self.elements:
            el.setup()

    def on_update(self, delta_time):
        for el in self.elements:
            el.update(delta_time, self.window)

    def on_draw(self):
        self.clear()
        
        with self.gui_camera.activate():
            self.current_sprite_list.draw(pixelated=True)
            

    def on_mouse_press(self, x, y, button, modifiers):
        for el in reversed(self.elements):
            el.on_mouse_press(x, y, button, modifiers, self.window)

    def on_mouse_release(self, x, y, button, modifiers):
        for el in self.elements:
            el.on_mouse_release(x, y, button, modifiers, self.window)

    def on_key_press(self, key, modifiers):
        for el in self.elements:
            el.on_key_press(key, modifiers, self.window)

    def on_key_release(self, key, modifiers):
        for el in self.elements:
            el.on_key_release(key, modifiers, self.window)



    
# ----------