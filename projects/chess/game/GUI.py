import arcade


class UIElement:
    def __init__(self, x, y, width, height, texture, sprite_list):
        self.sprite = arcade.Sprite()

        
        self.sprite.texture = texture
        self.sprite.center_x = x + width / 2
        self.sprite.center_y = y + height / 2
        self.sprite.width = width
        self.sprite.height = height
        
        
        self.visible = True
        self.enable = True

        self.sprite_list = sprite_list
        self.sprite_list.append(self.sprite)
        
    def setup(self, manager):
        pass

    def update(self, delta_time, manager):
        pass

    def on_mouse_press(self, x, y, button, modifiers, manager):
        pass

    def on_mouse_release(self, x, y, button, modifiers, manager):
        pass

    def on_key_press(self, key, modifiers, manager):
        pass

    def on_key_release(self, key, modifiers, manager):
        pass

    def is_hover(self, mouse_x, mouse_y):
        return self.sprite.collides_with_point((mouse_x, mouse_y))









#===========================================================
#BUTTON
#===========================================================
class Button(UIElement):

    def __init__(self, x, y, size, texture_pack, sprite_list, command=None):

        texture = texture_pack[0]

        width = texture.width * size
        height = texture.height * size
        self.texture_deac = texture_pack[0]
        self.texture_ac = texture_pack[1]

        super().__init__(
            x - width / 2,
            y - height / 2,
            width,
            height,
            texture,
            sprite_list)



        self.command = command
        self.activated = False

    def on_mouse_press(self, x, y, button, modifiers, manager):
        if self.sprite.collides_with_point((x, y)):
            self.activated = True
            self.sprite.texture = self.texture_ac

    def on_mouse_release(self, x, y, button, modifiers, manager):
        if self.activated:
            self.activated = False
            self.sprite.texture = self.texture_deac

            if self.command:
                self.command(manager)

#===========================================================
#BACKGROUND
#===========================================================

class Background(UIElement):
    def __init__(self, width, height, texture, sprite_list, x=0, y=0):
        super().__init__(x, y, width, height, texture, sprite_list)






#======-============================?
#COMMANDS
#======-============================?







    
def quit (manager):
    manager.close() 











#===========================================================
#ELEMENTS
#===========================================================
