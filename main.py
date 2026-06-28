import sys
import os
import json
import math
import random
import copy
import numpy
from numpy.linalg import inv, norm
from collections import defaultdict
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import trackball
import color
from aabb import AABB
from primitives import (init_primitives, get_sphere, get_cube,
                        get_plane, get_cylinder, get_cone, load_texture)


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def scaling(scale):
    """
    Build a 4x4 uniform scaling matrix.
    scale: [x, y, z] scaling factors for each axis.
    """
    s = numpy.identity(4)
    s[0, 0] = scale[0]
    s[1, 1] = scale[1]
    s[2, 2] = scale[2]
    s[3, 3] = 1
    return s


def translation(displacement):
    """
    Build a 4x4 translation matrix.
    displacement: [x, y, z] amount to move on each axis.
    """
    t = numpy.identity(4)
    t[0, 3] = displacement[0]
    t[1, 3] = displacement[1]
    t[2, 3] = displacement[2]
    return t


# ─────────────────────────────────────────────
# Viewer
# ─────────────────────────────────────────────

class Viewer(object):
    """
    The main application class.
    Manages the window, OpenGL settings, scene and interaction.
    Initialization order matters:
      1. init_interface  — open the window first
      2. init_opengl     — configure GL settings and load textures
      3. init_primitives — build display lists (must come before scene)
      4. init_scene      — create scene objects (needs display lists)
      5. init_interaction — register input callbacks
    """

    def __init__(self):
        self.init_interface()
        self.init_opengl()
        init_primitives()
        self.init_scene()
        self.init_interaction()

    def init_interface(self):
        """
        Open the GLUT window and register the render callback.
        glutDisplayFunc tells GLUT to call self.render every frame.
        """
        glutInit()
        glutInitWindowSize(640, 480)
        glutCreateWindow(b"3DModeller")
        glutInitDisplayMode(GLUT_SINGLE | GLUT_RGB)
        glutDisplayFunc(self.render)

    def init_opengl(self):
        """
        Configure all OpenGL rendering settings and load textures.
        Settings configured here:
          - Face culling:  skip drawing back faces (performance)
          - Depth testing: closer objects hide farther ones
          - Lighting:      single directional light (GL_LIGHT0)
          - Color material: glColor works under lighting
          - Textures:      load brick, earth and snow images
        """
        self.inverseModelView = numpy.identity(4)
        self.modelView        = numpy.identity(4)

        # skip drawing the hidden back side of surfaces
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)

        # only draw the closest surface at each pixel
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LESS)

        # add a white directional light shining from the front
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION,      [0, 0, 1, 0])
        glLightfv(GL_LIGHT0, GL_SPOT_DIRECTION, [0, 0, -1])

        # allow glColor3f to set object color even with lighting on
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glEnable(GL_COLOR_MATERIAL)

        # dark grey background
        glClearColor(0.4, 0.4, 0.4, 0.0)

        # enable 2D texturing and load all texture files
        # textures are stored on the viewer so nodes can use them
        glEnable(GL_TEXTURE_2D)
        self.tex_cube     = load_texture('textures/brick.jpg')
        self.tex_sphere   = load_texture('textures/earth.jpg')
        self.tex_snow     = load_texture('textures/snow.jpg')
        self.tex_cylinder = load_texture('textures/brick.jpg')
        self.tex_cone     = load_texture('textures/brick.jpg')

    def init_scene(self):
        """
        Create the Scene object and populate it with
        three starting objects: a cube, sphere and snowfigure.
        """
        self.scene = Scene()
        self.create_sample_scene()

    def create_sample_scene(self):
        """
        Add a green cube, blue sphere and white snowfigure
        to the starting scene at spread-out positions.
        """
        # green cube at (2, 0, 2)
        cube_node = Cube(tex_id=self.tex_cube)
        cube_node.translate(2, 0, 2)
        cube_node.color_index = 2
        self.scene.add_node(cube_node)

        # blue sphere at (-2, 0, -2)
        sphere_node = Sphere(tex_id=self.tex_sphere)
        sphere_node.translate(-2, 0, -2)
        sphere_node.color_index = 3
        self.scene.add_node(sphere_node)

        # white snowfigure at (-2, 0, 2)
        hierarchical_node = SnowFigure(tex_id=self.tex_snow)
        hierarchical_node.translate(-2, 0, 2)
        self.scene.add_node(hierarchical_node)

    def init_interaction(self):
        """
        Create the Interaction object and register all
        event callbacks that connect user input to scene actions.
        """
        self.interaction = Interaction()
        self.interaction.register_callback('pick',         self.pick)
        self.interaction.register_callback('move',         self.move)
        self.interaction.register_callback('place',        self.place)
        self.interaction.register_callback('rotate_color', self.rotate_color)
        self.interaction.register_callback('scale',        self.scale)
        self.interaction.register_callback('delete',       self.delete)
        self.interaction.register_callback('undo',         self.undo)
        self.interaction.register_callback('save',         self.save)
        self.interaction.register_callback('load',         self.load)

    def render(self):
        """
        Main render function — GLUT calls this every frame.
        Order of operations each frame:
          1. Set up the camera/projection (init_view)
          2. Clear the previous frame
          3. Apply camera transforms (translation + trackball rotation)
          4. Snapshot the modelview matrix for ray casting
          5. Render all scene objects
          6. Draw the floor grid
          7. Draw the HUD overlay
          8. Flush to screen
        """
        self.init_view()

        glEnable(GL_LIGHTING)
        # wipe the color and depth buffers from the last frame
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        # move camera to current pan position
        loc = self.interaction.translation
        glTranslated(loc[0], loc[1], loc[2])

        # apply trackball rotation (right-mouse drag)
        glMultMatrixf(self.interaction.trackball.matrix)

        # save modelview and its inverse for ray casting
        # modelView is used in pick(), inverseModelView in move/place()
        currentModelView      = numpy.array(glGetFloatv(GL_MODELVIEW_MATRIX))
        self.modelView        = numpy.transpose(currentModelView)
        self.inverseModelView = inv(numpy.transpose(currentModelView))

        # draw all 3D objects in the scene
        self.scene.render()

        # draw the floor grid with lighting disabled
        # so it stays flat grey regardless of light position
        glDisable(GL_LIGHTING)
        glCallList(get_plane())
        glPopMatrix()

        # draw HUD text on top of the 3D scene
        self.draw_hud()

        # push all buffered draw calls to the screen
        glFlush()

    def init_view(self):
        """
        Set up the projection matrix (how the camera sees the world).
        Called every frame because window size can change.
          - 70° field of view (wider = more fisheye, narrower = zoom)
          - Near plane 0.1, far plane 1000 (objects outside invisible)
          - Camera pulled back 15 units so scene is visible
        """
        xSize, ySize = glutGet(GLUT_WINDOW_WIDTH), glutGet(GLUT_WINDOW_HEIGHT)
        aspect_ratio = float(xSize) / float(ySize)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glViewport(0, 0, xSize, ySize)
        gluPerspective(70, aspect_ratio, 0.1, 1000.0)
        glTranslated(0, 0, -15)

    def draw_hud(self):
        """
        Draw 2D text on top of the 3D scene.
        Temporarily switches to orthographic (2D) projection,
        draws text, then restores the 3D projection.

        Shows:
          - Controls list (bottom left)
          - Selected object info (top left)
          - App title (top right)
        """
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)

        # switch to 2D orthographic projection so text sits flat on screen
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()

        xSize, ySize = glutGet(GLUT_WINDOW_WIDTH), glutGet(GLUT_WINDOW_HEIGHT)
        # map screen coords 0→width, 0→height directly to pixel positions
        glOrtho(0, xSize, 0, ySize, -1, 1)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        # ── controls list (bottom left corner) ──
        glColor3f(1.0, 1.0, 1.0)   # white text
        controls = [
            "Controls:",
            "S        - Place Sphere",
            "C        - Place Cube",
            "F        - Place Figure",
            "Y        - Place Cylinder",
            "N        - Place Cone",
            "Del/Back - Delete Selected",
            "Ctrl+Z   - Undo",
            "Ctrl+S   - Save Scene",
            "Ctrl+L   - Load Scene",
            "Arrows   - Color / Scale",
            "L-Click  - Select Object",
            "L-Drag   - Move Object",
            "R-Drag   - Rotate Scene",
            "M-Drag   - Pan Camera",
            "Scroll   - Zoom In/Out",
        ]
        # draw each line 18 pixels above the last, starting from y=10
        for i, line in enumerate(controls):
            glRasterPos2f(10, 10 + i * 18)
            for ch in line:
                glutBitmapCharacter(GLUT_BITMAP_9_BY_15, ord(ch))

        # ── selected object info (top left corner) ──
        if self.scene.selected_node is not None:
            node      = self.scene.selected_node
            node_type = node.__class__.__name__
            color_names = [
                'White', 'Red', 'Green', 'Blue',
                'Yellow', 'Orange', 'Purple', 'Cyan', 'Magenta'
            ]
            color_name = color_names[node.color_index]

            glColor3f(1.0, 1.0, 0.0)   # yellow for selected info
            info_lines = [
                "Selected Object:",
                f"  Type:  {node_type}",
                f"  Color: {color_name}",
            ]
            # draw from bottom to top so lines stack upward from the top edge
            for i, line in enumerate(reversed(info_lines)):
                glRasterPos2f(10, ySize - 20 - i * 18)
                for ch in line:
                    glutBitmapCharacter(GLUT_BITMAP_9_BY_15, ord(ch))
        else:
            # nothing selected — grey hint text
            glColor3f(0.7, 0.7, 0.7)
            glRasterPos2f(10, ySize - 20)
            for ch in "No object selected":
                glutBitmapCharacter(GLUT_BITMAP_9_BY_15, ord(ch))

        # ── app title (top right corner) ──
        glColor3f(0.5, 0.8, 1.0)   # light blue
        title = "3D Modeller"
        # position so the text ends 10px from the right edge
        glRasterPos2f(xSize - len(title) * 9 - 10, ySize - 20)
        for ch in title:
            glutBitmapCharacter(GLUT_BITMAP_9_BY_15, ord(ch))

        # restore 3D projection and modelview matrices
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()

        # re-enable texture so 3D objects render correctly next frame
        glEnable(GL_TEXTURE_2D)

    def get_ray(self, x, y):
        """
        Fire a ray from the camera through screen pixel (x, y).
        Uses gluUnProject to convert 2D screen coords into 3D world coords.
        Returns (start, direction) as numpy arrays.
        Used by pick() and place() to find where the mouse points in 3D.
        """
        self.init_view()
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # unproject two points at different depths to define the ray
        start     = numpy.array(gluUnProject(x, y, 0.001))  # near plane
        end       = numpy.array(gluUnProject(x, y, 0.999))  # far plane
        direction = end - start
        direction = direction / norm(direction)               # normalize

        return (start, direction)

    def pick(self, x, y):
        """Select the object the mouse is clicking on."""
        start, direction = self.get_ray(x, y)
        self.scene.pick(start, direction, self.modelView)

    def move(self, x, y):
        """Move the selected object to where the mouse is pointing."""
        self.scene.snapshot()
        start, direction = self.get_ray(x, y)
        self.scene.move_selected(start, direction, self.inverseModelView)

    def rotate_color(self, forward):
        """Cycle the selected object's color forward or backward."""
        self.scene.snapshot()
        self.scene.rotate_selected_color(forward)

    def scale(self, up):
        """Scale the selected object up or down by 10%."""
        self.scene.snapshot()
        self.scene.scale_selected(up)

    def place(self, shape, x, y):
        """
        Place a new object into the scene at the mouse position.
        Passes texture IDs so the new object gets the right texture.
        """
        try:
            self.scene.snapshot()
            start, direction = self.get_ray(x, y)
            textures = {
                'cube':     self.tex_cube,
                'sphere':   self.tex_sphere,
                'snow':     self.tex_snow,
                'cylinder': self.tex_cylinder,
                'cone':     self.tex_cone,
            }
            self.scene.place(shape, start, direction,
                             self.inverseModelView, textures)
        except Exception as e:
            print(f"place error: {e}")

    def delete(self):
        """Delete the currently selected object."""
        self.scene.snapshot()
        self.scene.delete_selected()

    def undo(self):
        """Undo the last action by restoring the previous scene state."""
        self.scene.undo()

    def save(self):
        """Save the current scene to scene.json."""
        self.scene.save('scene.json')

    def load(self):
        """Load a previously saved scene from scene.json."""
        textures = {
            'cube':     self.tex_cube,
            'sphere':   self.tex_sphere,
            'snow':     self.tex_snow,
            'cylinder': self.tex_cylinder,
            'cone':     self.tex_cone,
        }
        self.scene.load('scene.json', textures)

    def main_loop(self):
        """
        Hand control to GLUT's event loop.
        From here GLUT calls render(), handle_mouse_button() etc.
        as needed until the window is closed.
        """
        glutMainLoop()


# ─────────────────────────────────────────────
# Scene
# ─────────────────────────────────────────────

class Scene(object):
    """
    Manages all 3D objects in the scene.
    Responsibilities:
      - Keeping the list of nodes
      - Selecting objects via ray casting
      - Moving, scaling, coloring and deleting objects
      - Placing new objects
      - Saving and loading to JSON
      - Undo history
    """

    # how far from the camera to place new objects (in world units)
    PLACE_DEPTH = 15.0

    def __init__(self):
        self.node_list     = list()   # all objects in the scene
        self.selected_node = None     # the currently selected object
        self.history       = []       # stack of past scene states for undo

    def snapshot(self):
        """
        Save a deep copy of the current node list to the undo history.
        Called before every action that modifies the scene.
        """
        self.history.append(copy.deepcopy(self.node_list))

    def undo(self):
        """
        Pop the most recent snapshot from history and restore it.
        Clears the selection since the restored state may differ.
        """
        if not self.history:
            print("Nothing to undo")
            return
        self.node_list     = self.history.pop()
        self.selected_node = None

    def add_node(self, node):
        """Add a node to the end of the scene's node list."""
        self.node_list.append(node)

    def render(self):
        """Call render() on every node in the scene."""
        for node in self.node_list:
            node.render()

    def pick(self, start, direction, mat):
        """
        Find and select the closest object hit by the ray.
        Deselects any previously selected object first.
        Uses each node's AABB bounding box for intersection testing.
        """
        # clear current selection
        if self.selected_node is not None:
            self.selected_node.select(False)
            self.selected_node = None

        mindist      = sys.maxsize
        closest_node = None

        # test the ray against every node's bounding box
        for node in self.node_list:
            hit, distance = node.pick(start, direction, mat)
            if hit and distance < mindist:
                mindist      = distance
                closest_node = node

        # select the closest hit and record its depth and 3D position
        if closest_node is not None:
            closest_node.select()
            closest_node.depth        = mindist
            closest_node.selected_loc = start + direction * mindist
            self.selected_node        = closest_node

    def rotate_selected_color(self, forwards):
        """Step the selected node's color forward or backward in the palette."""
        if self.selected_node is None:
            return
        self.selected_node.rotate_color(forwards)

    def scale_selected(self, up):
        """Scale the selected node up (110%) or down (90%)."""
        if self.selected_node is None:
            return
        self.selected_node.scale(up)

    def delete_selected(self):
        """Remove the selected node from the scene entirely."""
        if self.selected_node is None:
            return
        self.node_list.remove(self.selected_node)
        self.selected_node = None

    def move_selected(self, start, direction, inv_modelview):
        """
        Move the selected node so it follows the mouse ray.
        Keeps the object at the same depth it was when first selected,
        then converts the world-space movement to object space using
        the inverse modelview matrix.
        """
        if self.selected_node is None:
            return

        node   = self.selected_node
        depth  = node.depth
        oldloc = node.selected_loc

        # new position is the same depth along the new ray
        newloc = start + direction * depth

        # convert the translation to world space
        trans    = newloc - oldloc
        pre_tran = numpy.array([trans[0], trans[1], trans[2], 0])
        trans    = inv_modelview.dot(pre_tran)

        node.translate(trans[0], trans[1], trans[2])
        node.selected_loc = newloc

    def place(self, shape, start, direction, inv_modelview, textures=None):
        """
        Create a new node of the given shape and place it in the scene
        at PLACE_DEPTH units along the camera ray, converted to world space.
        """
        textures = textures or {}
        new_node = None

        if shape == 'sphere':
            new_node = Sphere(tex_id=textures.get('sphere'))
        elif shape == 'cube':
            new_node = Cube(tex_id=textures.get('cube'))
        elif shape == 'figure':
            new_node = SnowFigure(tex_id=textures.get('snow'))
        elif shape == 'cylinder':
            new_node = Cylinder(tex_id=textures.get('cylinder'))
        elif shape == 'cone':
            new_node = Cone(tex_id=textures.get('cone'))

        if new_node is None:
            return

        self.add_node(new_node)

        # place at PLACE_DEPTH along ray then convert to world space
        trans    = start + direction * self.PLACE_DEPTH
        pre_tran = numpy.array([trans[0], trans[1], trans[2], 1])
        trans    = inv_modelview.dot(pre_tran)

        new_node.translate(trans[0], trans[1], trans[2])

    def save(self, filename):
        """
        Serialize the scene to a JSON file.
        Saves each node's type, color, position and scale matrix.
        """
        data = []
        for node in self.node_list:
            data.append({
                'type':        node.__class__.__name__,
                'color_index': node.color_index,
                'translation': node.translation_matrix.tolist(),
                'scaling':     node.scaling_matrix.tolist(),
            })
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Scene saved to {filename}")

    def load(self, filename, textures=None):
        """
        Deserialize a scene from a JSON file.
        Recreates each node with the correct type, texture,
        color, position and scale.
        """
        if not os.path.exists(filename):
            print(f"No save file found at {filename}")
            return

        textures = textures or {}

        with open(filename, 'r') as f:
            data = json.load(f)

        self.node_list     = []
        self.selected_node = None

        for item in data:
            node = None
            if item['type'] == 'Sphere':
                node = Sphere(tex_id=textures.get('sphere'))
            elif item['type'] == 'Cube':
                node = Cube(tex_id=textures.get('cube'))
            elif item['type'] == 'SnowFigure':
                node = SnowFigure(tex_id=textures.get('snow'))
            elif item['type'] == 'Cylinder':
                node = Cylinder(tex_id=textures.get('cylinder'))
            elif item['type'] == 'Cone':
                node = Cone(tex_id=textures.get('cone'))

            if node is None:
                continue

            # restore saved state
            node.color_index        = item['color_index']
            node.translation_matrix = numpy.array(item['translation'])
            node.scaling_matrix     = numpy.array(item['scaling'])
            self.node_list.append(node)

        print(f"Scene loaded from {filename}")


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────

class Node(object):
    """
    Base class for every object in the scene.
    Stores transform matrices, color, selection state
    and bounding box. Subclasses implement render_self().
    """

    def __init__(self):
        # random starting color from the palette
        self.color_index        = random.randint(color.MIN_COLOR, color.MAX_COLOR)
        # axis-aligned bounding box for click/ray detection
        self.aabb               = AABB([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])
        # 4x4 matrices track position and size independently
        self.translation_matrix = numpy.identity(4)
        self.scaling_matrix     = numpy.identity(4)
        # selection state — selected objects glow
        self.selected           = False
        # depth and location recorded when object is selected
        # used by move() to keep the object at the same depth
        self.depth              = 0
        self.selected_loc       = None
        # texture ID assigned at creation time
        self.tex_id             = None

    def render(self):
        """
        Apply position and scale transforms, set color,
        make selected objects glow, then call render_self().
        Uses glPushMatrix/glPopMatrix to avoid affecting other nodes.
        """
        glPushMatrix()

        # apply position and size
        glMultMatrixf(numpy.transpose(self.translation_matrix))
        glMultMatrixf(self.scaling_matrix)

        # set the object's color from the palette
        cur_color = color.Colors[self.color_index]
        glColor3f(cur_color[0], cur_color[1], cur_color[2])

        # selected objects emit a subtle glow
        if self.selected:
            glMaterialfv(GL_FRONT, GL_EMISSION, [0.3, 0.3, 0.3])

        # draw the actual shape (implemented by subclasses)
        self.render_self()

        # always turn off emission after drawing
        if self.selected:
            glMaterialfv(GL_FRONT, GL_EMISSION, [0.0, 0.0, 0.0])

        glPopMatrix()

    def render_self(self):
        """Subclasses must implement this to draw their specific shape."""
        raise NotImplementedError(
            "The abstract node class doesn't define 'render_self'"
        )

    def pick(self, start, direction, mat):
        """
        Test whether a ray hits this node's bounding box.
        Transforms the ray into local object space using the
        combined modelview and transform matrices.
        Returns (hit, distance) from the AABB test.
        """
        newmat = numpy.dot(
            numpy.dot(mat, self.translation_matrix),
            numpy.linalg.inv(self.scaling_matrix)
        )
        return self.aabb.ray_hit(start, direction, newmat)

    def select(self, select=None):
        """
        Toggle selected state if no argument given.
        Pass select=True or select=False to set explicitly.
        """
        if select is not None:
            self.selected = select
        else:
            self.selected = not self.selected

    def rotate_color(self, forwards):
        """
        Step through the color palette.
        Wraps around at both ends so it cycles continuously.
        """
        self.color_index += 1 if forwards else -1
        if self.color_index > color.MAX_COLOR:
            self.color_index = color.MIN_COLOR
        if self.color_index < color.MIN_COLOR:
            self.color_index = color.MAX_COLOR

    def scale(self, up):
        """
        Scale the object up by 10% or down by 10%.
        Updates both the scaling matrix and the bounding box.
        """
        s = 1.1 if up else 0.9
        self.scaling_matrix = numpy.dot(self.scaling_matrix, scaling([s, s, s]))
        self.aabb.scale(s)

    def translate(self, x, y, z):
        """
        Move the node by (x, y, z) in world space.
        Accumulates into the translation matrix so moves stack correctly.
        """
        self.translation_matrix = numpy.dot(
            self.translation_matrix,
            translation([x, y, z])
        )


class Primitive(Node):
    """
    A node that renders via an OpenGL display list.
    Subclasses just need to bind their texture and call the right list.
    """

    def __init__(self):
        super(Primitive, self).__init__()

    def render_self(self):
        raise NotImplementedError(
            "Primitive subclass must define render_self"
        )


class Sphere(Primitive):
    """Sphere rendered with the earth texture."""

    def __init__(self, tex_id=None):
        super(Sphere, self).__init__()
        self.tex_id = tex_id

    def render_self(self):
        if self.tex_id is not None:
            glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glCallList(get_sphere())


class Cube(Primitive):
    """Cube rendered with the brick texture."""

    def __init__(self, tex_id=None):
        super(Cube, self).__init__()
        self.tex_id = tex_id

    def render_self(self):
        if self.tex_id is not None:
            glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glCallList(get_cube())


class Cylinder(Primitive):
    """Cylinder rendered with the brick texture."""

    def __init__(self, tex_id=None):
        super(Cylinder, self).__init__()
        self.tex_id = tex_id

    def render_self(self):
        if self.tex_id is not None:
            glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glCallList(get_cylinder())


class Cone(Primitive):
    """Cone rendered with the brick texture."""

    def __init__(self, tex_id=None):
        super(Cone, self).__init__()
        self.tex_id = tex_id

    def render_self(self):
        if self.tex_id is not None:
            glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glCallList(get_cone())


class HierarchicalNode(Node):
    """
    A node that contains child nodes.
    Renders by calling render() on each child.
    Used for composite objects like SnowFigure.
    """

    def __init__(self):
        super(HierarchicalNode, self).__init__()
        self.child_nodes = []

    def render_self(self):
        for child in self.child_nodes:
            child.render()


class SnowFigure(HierarchicalNode):
    """
    A snowman built from 3 spheres stacked vertically.
      - Bottom sphere: largest, no scaling
      - Middle sphere: 80% size
      - Top sphere:    70% size (the head)
    All spheres start white and share the snow texture.
    The bounding box covers the full snowman height.
    """

    def __init__(self, tex_id=None):
        super(SnowFigure, self).__init__()

        # create 3 spheres all sharing the same snow texture
        self.child_nodes = [
            Sphere(tex_id=tex_id),
            Sphere(tex_id=tex_id),
            Sphere(tex_id=tex_id)
        ]

        # bottom — largest, positioned below center
        self.child_nodes[0].translate(0, -0.6, 0)

        # middle — 80% size, positioned at center
        self.child_nodes[1].translate(0, 0.1, 0)
        self.child_nodes[1].scaling_matrix = numpy.dot(
            self.scaling_matrix, scaling([0.8, 0.8, 0.8]))

        # head — 70% size, positioned above center
        self.child_nodes[2].translate(0, 0.75, 0)
        self.child_nodes[2].scaling_matrix = numpy.dot(
            self.scaling_matrix, scaling([0.7, 0.7, 0.7]))

        # all white
        for child_node in self.child_nodes:
            child_node.color_index = color.MIN_COLOR

        # bounding box tall enough to cover the full snowman
        self.aabb = AABB([0.0, 0.0, 0.0], [0.5, 1.1, 0.5])


# ─────────────────────────────────────────────
# Interaction
# ─────────────────────────────────────────────

class Interaction(object):
    """
    Handles all mouse and keyboard input.
    Uses a callback system — Viewer registers functions
    under names like 'pick', 'move', 'place' etc.
    When the user does something, trigger() fires all
    callbacks registered under that name.
    """

    def __init__(self):
        self.pressed     = None              # currently held mouse button
        self.translation = [0, 0, 0, 0]     # camera pan offset [x, y, z, w]
        self.trackball   = trackball.Trackball(theta=-25, distance=15)
        self.mouse_loc   = None              # last known mouse position (x, y)
        self.callbacks   = defaultdict(list) # name → list of functions
        self.register()

    def translate(self, x, y, z):
        """Pan the camera by adding (x, y, z) to the translation offset."""
        self.translation[0] += x
        self.translation[1] += y
        self.translation[2] += z

    def handle_mouse_button(self, button, mode, x, y):
        """
        Called by GLUT when a mouse button is pressed or released.
        Flips y because OpenGL origin is bottom-left, screen is top-left.
        Left click → pick
        Scroll up/down → zoom in/out
        """
        xSize, ySize   = glutGet(GLUT_WINDOW_WIDTH), glutGet(GLUT_WINDOW_HEIGHT)
        y              = ySize - y           # flip y coordinate
        self.mouse_loc = (x, y)

        if mode == GLUT_DOWN:
            self.pressed = button
            if button == GLUT_RIGHT_BUTTON:
                pass   # right button handled in mouse move (rotation)
            elif button == GLUT_LEFT_BUTTON:
                self.trigger('pick', x, y)
            elif button == 3:   # scroll wheel up → zoom in
                self.translate(0, 0, 1.0)
            elif button == 4:   # scroll wheel down → zoom out
                self.translate(0, 0, -1.0)
        else:
            self.pressed = None

        glutPostRedisplay()

    def handle_mouse_move(self, x, screen_y):
        """
        Called by GLUT when the mouse moves while a button is held.
        Right drag  → rotate scene via trackball
        Middle drag → pan camera
        Left drag   → move selected object
        """
        xSize, ySize = glutGet(GLUT_WINDOW_WIDTH), glutGet(GLUT_WINDOW_HEIGHT)
        y            = ySize - screen_y      # flip y coordinate

        if self.pressed is not None:
            dx = x - self.mouse_loc[0]
            dy = y - self.mouse_loc[1]

            if self.pressed == GLUT_RIGHT_BUTTON and self.trackball is not None:
                # right drag → rotate scene
                self.trackball.drag_to(self.mouse_loc[0], self.mouse_loc[1], dx, dy)
            elif self.pressed == GLUT_MIDDLE_BUTTON:
                # middle drag → pan camera
                self.translate(dx / 60.0, dy / 60.0, 0)
            elif self.pressed == GLUT_LEFT_BUTTON:
                # left drag → move selected object
                self.trigger('move', x, y)

            glutPostRedisplay()

        self.mouse_loc = (x, y)

    def handle_keystroke(self, key, x, screen_y):
        """
        Called by GLUT on keyboard input.
        Regular keys (glutKeyboardFunc):  b's', b'c', b'f' etc.
        Special keys (glutSpecialFunc):   GLUT_KEY_UP etc.
        Both are routed through this same function.
        """
        xSize, ySize = glutGet(GLUT_WINDOW_WIDTH), glutGet(GLUT_WINDOW_HEIGHT)
        y            = ySize - screen_y

        if key == b's':
            self.trigger('place', 'sphere', x, y)
        elif key == b'c':
            self.trigger('place', 'cube', x, y)
        elif key == b'f':
            self.trigger('place', 'figure', x, y)
        elif key == b'y':
            self.trigger('place', 'cylinder', x, y)
        elif key == b'n':
            self.trigger('place', 'cone', x, y)
        elif key == b'\x7f':    # Delete key
            self.trigger('delete')
        elif key == b'\x08':    # Backspace key
            self.trigger('delete')
        elif key == b'\x1a':    # Ctrl+Z — undo
            self.trigger('undo')
        elif key == b'\x13':    # Ctrl+S — save
            self.trigger('save')
        elif key == b'\x0c':    # Ctrl+L — load
            self.trigger('load')
            glutPostRedisplay()
        elif key == GLUT_KEY_UP:
            self.trigger('scale', up=True)
        elif key == GLUT_KEY_DOWN:
            self.trigger('scale', up=False)
        elif key == GLUT_KEY_LEFT:
            self.trigger('rotate_color', forward=True)
        elif key == GLUT_KEY_RIGHT:
            self.trigger('rotate_color', forward=False)

        glutPostRedisplay()

    def register_callback(self, name, func):
        """Register func to be called when event name is triggered."""
        self.callbacks[name].append(func)

    def trigger(self, name, *args, **kwargs):
        """Fire all functions registered under event name."""
        for func in self.callbacks[name]:
            func(*args, **kwargs)

    def register(self):
        """
        Tell GLUT which functions to call for each input event.
        glutKeyboardFunc  → regular keys (letters, Ctrl combos)
        glutSpecialFunc   → special keys (arrows, F-keys)
        glutMouseFunc     → button press and release
        glutMotionFunc    → mouse movement while button held
        """
        glutMouseFunc(self.handle_mouse_button)
        glutMotionFunc(self.handle_mouse_move)
        glutKeyboardFunc(self.handle_keystroke)
        glutSpecialFunc(self.handle_keystroke)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    viewer = Viewer()
    viewer.main_loop()