from PIL import Image,ImageDraw
import os 

#create the textures folder if it doesnt exist
os.makedirs('textures',exist_ok=True)

def make_brick_texture():
    img = Image.new('RGB',(256,256),(180,80,40)) #red-brown base 
    draw = ImageDraw.Draw(img)

    #draw brick lines 
    brick_h = 32
    brick_w = 64

    for row in range(0,256,brick_h):
        #horizontal mortar lines 
        draw.rectangle([0,row,256,row+3],fill = (200,190,170))
        for col in range(0,256,brick_w):
            #offset everyother row 
            offset = brick_w // 2 if (row//brick_h)%2 else 0
            draw.rectangle([col+offset,row,col+offset+3,row+brick_h],
                           fill = (200,190,170))
    
    img.save('textures/brick.jpg')
    print("created textures/brick.jpg")

def make_earth_texture():
    img = Image.new('RGB',(256,256),(30,100,200)) #ocean bluebase
    draw = ImageDraw.Draw(img)

    #draw some green landmasses as blobs
    landmasses = [
        (60,  60,  120, 130),   # top left continent
        (140, 50,  200, 120),   # top right continent
        (80,  150, 160, 220),   # bottom left continent
        (170, 140, 230, 200),   # bottom right continent
        (30,  100, 70,  160),   # small island
    ]
    for box in landmasses:
        draw.ellipse(box,fill = (34,139,34))

    #add some white cloud streaks 
    clouds = [
        (0,   80,  256, 90),
        (0,   170, 256, 178),
        (50,  30,  180, 38),
    ]

    for box in clouds:
        draw.ellipse(box,fill = (255,255,255))
    
    img.save('textures/earth.jpg')
    print("created textures/earth.jpg")


def make_snow_texture():
    img = Image.new('RGB',(256,256),(240,245,255)) #white blue base 
    draw = ImageDraw.Draw(img)

    #draw snowflake dots scattered around 

    import random 
    random.seed(42)
    for _ in range(200):
        x = random.randint(0,255)
        y = random.randint(0,255)
        r = random.randint(0,255)
        draw.ellipse([x-r,y-r,x+r,y+y],fill = (180,200,230))

    #add some subtle gray shading lines 
    for i in range(0,256,20):
        draw.line([0,i,256,i+10],fill=(220,230,245),width=2)

    img.save('textures/snow.jpg')
    print("created textures/snow.jpg")

make_brick_texture()
make_earth_texture()
make_snow_texture()

print("all textures generated in textures/folder")