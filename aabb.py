import numpy
from numpy.linalg import inv

class AABB(object):
    def __init__(self, center, size):
        self.center = numpy.array(center)
        self.size   = numpy.array(size)

    def scale(self, s):
        self.size = self.size * s

    def ray_hit(self, origin, direction, modelview):
        inv_modelview = inv(modelview)

        ray_origin_local = inv_modelview.dot(
            numpy.array([origin[0], origin[1], origin[2], 1.0])
        )
        ray_dir_local = inv_modelview.dot(
            numpy.array([direction[0], direction[1], direction[2], 0.0])
        )

        ray_origin_local = ray_origin_local[:3]
        ray_dir_local    = ray_dir_local[:3]

        box_min = self.center - self.size
        box_max = self.center + self.size

        tmin = -numpy.inf
        tmax =  numpy.inf

        for i in range(3):
            if abs(ray_dir_local[i]) < 1e-8:
                if ray_origin_local[i] < box_min[i] or ray_origin_local[i] > box_max[i]:
                    return (False, None)
            else:
                t1 = (box_min[i] - ray_origin_local[i]) / ray_dir_local[i]
                t2 = (box_max[i] - ray_origin_local[i]) / ray_dir_local[i]

                if t1 > t2:
                    t1, t2 = t2, t1

                tmin = max(tmin, t1)
                tmax = min(tmax, t2)

                if tmin > tmax:
                    return (False, None)

        if tmax < 0:
            return (False, None)

        distance = tmin if tmin >= 0 else tmax
        return (True, distance)