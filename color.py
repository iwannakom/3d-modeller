import random 

#the minimum and maximum color indices 
MIN_COLOR = 0
MAX_COLOR = 8

#the list of colors available to the user 
#each color is a tuple of (R,G,B) values between 0.0 and 1.0

Colors = [
    (1.0, 1.0, 1.0),  # 0 white
    (1.0, 0.0, 0.0),  # 1 red
    (0.0, 1.0, 0.0),  # 2 green
    (0.0, 0.0, 1.0),  # 3 blue
    (1.0, 1.0, 0.0),  # 4 yellow
    (1.0, 0.5, 0.0),  # 5 orange
    (0.5, 0.0, 1.0),  # 6 purple
    (0.0, 1.0, 1.0),  # 7 cyan
    (1.0, 0.0, 1.0),  # 8 magenta
]