from PIL import Image
import numpy
from OpenGL.GL import *
from OpenGL.GLU import *

# store all display list IDs in a dictionary
_lists = {
    'plane':    None,
    'sphere':   None,
    'cube':     None,
    'cylinder': None,
    'cone':     None,
}

def init_primitives():
    """Build all OpenGL display lists."""
    _lists['plane']    = _make_plane()
    _lists['sphere']   = _make_sphere()
    _lists['cube']     = _make_cube()
    _lists['cylinder'] = _make_cylinder()
    _lists['cone']     = _make_cone()

def get_plane():    return _lists['plane']
def get_sphere():   return _lists['sphere']
def get_cube():     return _lists['cube']
def get_cylinder(): return _lists['cylinder']
def get_cone():     return _lists['cone']

def load_texture(filepath):
    """Load an image file and upload it to OpenGL as a texture."""
    img      = Image.open(filepath).convert('RGB')
    img      = img.transpose(Image.FLIP_TOP_BOTTOM)
    img_data = numpy.array(img, dtype=numpy.uint8)
    tex_id   = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB,
                 img.width, img.height,
                 0, GL_RGB, GL_UNSIGNED_BYTE, img_data)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    return tex_id

def _make_plane():
    """A 20x20 grey grid on the XZ plane."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    glColor3f(0.2, 0.2, 0.2)
    glLineWidth(1.0)
    glBegin(GL_LINES)
    for i in range(-10, 11):
        glVertex3f(i,   0, -10)
        glVertex3f(i,   0,  10)
        glVertex3f(-10, 0,   i)
        glVertex3f( 10, 0,   i)
    glEnd()
    glEndList()
    return dl

def _make_sphere():
    """A smooth sphere with texture coordinates."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    quad = gluNewQuadric()
    gluQuadricNormals(quad, GLU_SMOOTH)
    gluQuadricDrawStyle(quad, GLU_FILL)
    gluQuadricTexture(quad, GL_TRUE)
    gluSphere(quad, 0.5, 20, 20)
    gluDeleteQuadric(quad)
    glEndList()
    return dl

def _make_cube():
    """A unit cube with texture coordinates on each face."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    glBegin(GL_QUADS)

    # front
    glNormal3f(0, 0, 1)
    glTexCoord2f(0, 0); glVertex3f(-0.5, -0.5,  0.5)
    glTexCoord2f(1, 0); glVertex3f( 0.5, -0.5,  0.5)
    glTexCoord2f(1, 1); glVertex3f( 0.5,  0.5,  0.5)
    glTexCoord2f(0, 1); glVertex3f(-0.5,  0.5,  0.5)

    # back
    glNormal3f(0, 0, -1)
    glTexCoord2f(0, 0); glVertex3f( 0.5, -0.5, -0.5)
    glTexCoord2f(1, 0); glVertex3f(-0.5, -0.5, -0.5)
    glTexCoord2f(1, 1); glVertex3f(-0.5,  0.5, -0.5)
    glTexCoord2f(0, 1); glVertex3f( 0.5,  0.5, -0.5)

    # left
    glNormal3f(-1, 0, 0)
    glTexCoord2f(0, 0); glVertex3f(-0.5, -0.5, -0.5)
    glTexCoord2f(1, 0); glVertex3f(-0.5, -0.5,  0.5)
    glTexCoord2f(1, 1); glVertex3f(-0.5,  0.5,  0.5)
    glTexCoord2f(0, 1); glVertex3f(-0.5,  0.5, -0.5)

    # right
    glNormal3f(1, 0, 0)
    glTexCoord2f(0, 0); glVertex3f( 0.5, -0.5,  0.5)
    glTexCoord2f(1, 0); glVertex3f( 0.5, -0.5, -0.5)
    glTexCoord2f(1, 1); glVertex3f( 0.5,  0.5, -0.5)
    glTexCoord2f(0, 1); glVertex3f( 0.5,  0.5,  0.5)

    # top
    glNormal3f(0, 1, 0)
    glTexCoord2f(0, 0); glVertex3f(-0.5,  0.5,  0.5)
    glTexCoord2f(1, 0); glVertex3f( 0.5,  0.5,  0.5)
    glTexCoord2f(1, 1); glVertex3f( 0.5,  0.5, -0.5)
    glTexCoord2f(0, 1); glVertex3f(-0.5,  0.5, -0.5)

    # bottom
    glNormal3f(0, -1, 0)
    glTexCoord2f(0, 0); glVertex3f(-0.5, -0.5, -0.5)
    glTexCoord2f(1, 0); glVertex3f( 0.5, -0.5, -0.5)
    glTexCoord2f(1, 1); glVertex3f( 0.5, -0.5,  0.5)
    glTexCoord2f(0, 1); glVertex3f(-0.5, -0.5,  0.5)

    glEnd()
    glEndList()
    return dl

def _make_cylinder():
    """A cylinder with flat top and bottom caps."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    quad = gluNewQuadric()
    gluQuadricNormals(quad, GLU_SMOOTH)
    gluQuadricDrawStyle(quad, GLU_FILL)
    gluQuadricTexture(quad, GL_TRUE)

    # main body
    gluCylinder(quad, 0.5, 0.5, 1.0, 20, 20)

    # bottom cap
    gluQuadricOrientation(quad, GLU_INSIDE)
    gluDisk(quad, 0, 0.5, 20, 1)

    # top cap
    glTranslatef(0, 0, 1.0)
    gluQuadricOrientation(quad, GLU_OUTSIDE)
    gluDisk(quad, 0, 0.5, 20, 1)
    glTranslatef(0, 0, -1.0)

    gluDeleteQuadric(quad)
    glEndList()
    return dl

def _make_cone():
    """A cone with a flat bottom cap."""
    dl = glGenLists(1)
    glNewList(dl, GL_COMPILE)
    quad = gluNewQuadric()
    gluQuadricNormals(quad, GLU_SMOOTH)
    gluQuadricDrawStyle(quad, GLU_FILL)
    gluQuadricTexture(quad, GL_TRUE)

    # cone body — radius goes from 0.5 at base to 0 at tip
    gluCylinder(quad, 0.5, 0.0, 1.0, 20, 20)

    # bottom cap
    gluQuadricOrientation(quad, GLU_INSIDE)
    gluDisk(quad, 0, 0.5, 20, 1)

    gluDeleteQuadric(quad)
    glEndList()
    return dl