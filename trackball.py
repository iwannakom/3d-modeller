import numpy 
import math 

class Trackball(object):
    """A virtual trackball for rotating the 3D scene with the mouse.
    Imagine a sphere sitting in the middle of the screen-
    dragging the mouse rotates that sphere which rotates the scene"""
    def __init__(self,theta = 0.0,distance = 10.0):
        """theta:initial vertical angle in degrees
            distance:distance of camera from origin (not used in matrix but uiseful to store for reference)"""
        
        self.theta = theta #vertical rotation angle (degraes)
        self.phi = 0.0 #horizontalrotation angle(degrees)
        self.distance = distance
        #the rotation matrix starts as identity (no rotation)
        self.matrix = numpy.identity(4,dtype = numpy.float32)
        #appply the initial theta angle 
        self.update_matrix()

    def drag_to(self,x,y,dx,dy):
        """called when the mouse is dragged.
            x,y:current mouse position (unused but kept for api compatibility
            dx,dy:how far the mouse moves since last frame
            updates the rotation matrix based on mouse movement)"""
        #convert pixel movement to degrees
        #divide by a sensitivity factory to make rotation feel natural 
        #divide by a sensitivity to make rotation feed natural 
        self.phi +=dx*0.3
        self.theta +=dy*0.3

        #clamp theta so you cant flip the scene upside down 
        self.theta = max(-85.0,min(85.0,self.theta))

        self._update_matrix()

    def update_matrix(self):
        """Rebuild the 4x4 rotation matrix from the current theta and phi angles.
        Combines a rotation around the Y axis (phi) and X axis (theta)"""

        #convert degrees to radians fro math functions 

        t = math.radians(self.theta)
        p = math.radians(self.phi)

        #rotation around X axis (up/down tilt)
        rx = numpy.array([
            [1,           0,            0, 0],
            [0,  math.cos(t), -math.sin(t), 0],
            [0,  math.sin(t),  math.cos(t), 0],
            [0,           0,            0, 1]
        ], dtype=numpy.float32)

        # rotation around Y axis (left/right spin)
        ry = numpy.array([
            [ math.cos(p), 0, math.sin(p), 0],
            [           0, 1,           0, 0],
            [-math.sin(p), 0, math.cos(p), 0],
            [           0, 0,           0, 1]
        ], dtype=numpy.float32)

        # combine: first rotate around Y, then around X
        self.matrix = numpy.dot(rx, ry).astype(numpy.float32)