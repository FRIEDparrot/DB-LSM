import numpy as np

class Region:
    """
    A class to represent and manage 2D or 3D spatial domains.
    
    Define a Cube-shaped / Rectangle-shaped region at the space
    """
    def __init__(self, *args, dim=3):
        """Region constructor
        Create a 2D/3D Region from various input formats
        
        - Region() -> default (0, 0, 0, 1, 1, 1) 
        - Region(xmin, ymin, zmin, xmax, ymax, zmax) -> tuple of 6 values
        - Region((xmin, ymin, zmin, xmax, ymax, zmax)) -> single tuple
        - Region([xmin, ymin, zmin], [xmax, ymax, zmax]) -> diagonal corner points
        - Region([xmin, xmax], [ymin, ymax], [zmin, zmax]) -> three lists/tuples
        """
        self.dim = dim
        if dim not in (2, 3):
            raise ValueError(f"Invalid dimension: {dim}, only 2 or 3 are supported")

        if dim == 2:
            if len(args) == 0:
                self.bounds = (0., 0., 1., 1.)
            elif len(args) == 1:
                bounds = args[0]
                if len(bounds) != 4:
                    raise ValueError(f"2D domain bounds must have 4 values, got {len(bounds)}")
                self.bounds = tuple(bounds)
            elif len(args) == 2:
                min_corner, max_corner = args
                if len(min_corner) != 2 or len(max_corner) != 2:
                    raise ValueError(f"Diagonal points for 2D domain must have 2 values each, got {len(min_corner)} and {len(max_corner)}")
                self.bounds = (min_corner[0], min_corner[1], max_corner[0], max_corner[1])
            elif len(args) == 4:
                self.bounds = tuple(args)
            else:
                raise ValueError(f"Invalid number of arguments for 2D domain: {len(args)}")
        else:  # dim == 3
            if len(args) == 0:
                self.bounds = (0., 0., 0., 1., 1., 1.)
            elif len(args) == 1:
                bounds = args[0]
                if len(bounds) != 6:
                    raise ValueError(f"3D domain bounds must have 6 values, got {len(bounds)}")
                self.bounds = tuple(bounds)
            elif len(args) == 2:
                min_corner, max_corner = args
                if len(min_corner) != 3 or len(max_corner) != 3:
                    raise ValueError(f"Diagonal points for 3D domain must have 3 values each, got {len(min_corner)} and {len(max_corner)}")
                self.bounds = (min_corner[0], min_corner[1], min_corner[2],
                               max_corner[0], max_corner[1], max_corner[2])
            elif len(args) == 3:
                x_bounds, y_bounds, z_bounds = args
                self.bounds = (x_bounds[0], y_bounds[0], z_bounds[0],
                               x_bounds[1], y_bounds[1], z_bounds[1])
            elif len(args) == 6:
                self.bounds = tuple(args)
            else:
                raise ValueError(f"Invalid number of arguments for 3D domain: {len(args)}")

    @property
    def xmin(self):
        return self.bounds[0]

    @property
    def ymin(self):
        return self.bounds[1]

    @property
    def zmin(self):
        if self.dim == 2:
            return 0.0
        return self.bounds[2]

    @property
    def xmax(self):
        return self.bounds[2] if self.dim == 2 else self.bounds[3]

    @property
    def ymax(self):
        return self.bounds[3] if self.dim == 2 else self.bounds[4]

    @property
    def zmax(self):
        if self.dim == 2:
            return 0.0
        return self.bounds[5]

    @property
    def dx(self):
        """Width in x direction"""
        return self.xmax - self.xmin

    @property
    def dy(self):
        """Width in y direction"""
        return self.ymax - self.ymin

    @property
    def dz(self):
        if self.dim == 2:
            return 0.0
        return self.zmax - self.zmin
    
    @property
    def deltas(self):
        if self.dim == 2:
            return np.array([self.dx, self.dy])
        return np.array([self.dx, self.dy, self.dz])
    
    @property
    def cornors(self):
        if self.dim == 2:
            return np.array([self.xmin, self.ymin]), np.array([self.xmax, self.ymax])
        return np.array([self.xmin, self.ymin, self.zmin]), np.array([self.xmax, self.ymax, self.zmax])

    @property
    def corners(self):
        """Alias for cornors (spelling correction)."""
        return self.cornors

    @property
    def center(self):
        if self.dim == 2:
            return ((self.xmin + self.xmax) / 2,
                    (self.ymin + self.ymax) / 2)
        return ((self.xmin + self.xmax) / 2,
                (self.ymin + self.ymax) / 2,
                (self.zmin + self.zmax) / 2)
    
    def scale_by(self, scale: float):
        """Scale the region by a factor around its center
        
        Args:
            scale (float): scaling factor
        """
        self.bounds = tuple([b * scale for b in self.bounds])
    
    def to_tuple(self) -> tuple:
        if self.dim == 2:
            return (self.xmin, self.ymin, self.xmax, self.ymax)
        return (self.xmin, self.ymin, self.zmin, self.xmax, self.ymax, self.zmax) 
    
    def to_array(self):
        return np.array(self.to_tuple())
    
    def __eq__(self, value):
        return np.all(self.to_array() == value.to_array())
    
    def linspace(self, resolution):
        """
        Generate linearly spaced arrays for x, y, z coordinates.

        :param resolution: Number of points in each dimension
        :return: (x, y, z) numpy arrays
        """
        x = np.linspace(self.xmin, self.xmax, resolution)
        y = np.linspace(self.ymin, self.ymax, resolution)
        if self.dim == 2:
            return x, y
        z = np.linspace(self.zmin, self.zmax, resolution)
        return x, y, z

    def meshgrid(self, resolution):
        """
        Generate meshgrid for the domain.

        :param resolution: Number of points in each dimension
        :return: (X, Y, Z) meshgrid arrays
        """
        if self.dim == 2:
            x, y = self.linspace(resolution)
            return np.meshgrid(x, y, indexing="ij")
        x, y, z = self.linspace(resolution)
        return np.meshgrid(x, y, z, indexing="ij")

    def __repr__(self):
        if self.dim == 2:
            return f"Domain(x=[{self.xmin}, {self.xmax}], y=[{self.ymin}, {self.ymax}])"
        return f"Domain(x=[{self.xmin}, {self.xmax}], y=[{self.ymin}, {self.ymax}], z=[{self.zmin}, {self.zmax}])"

def transform_region_points(
    points: np.array,
    region1: Region,
    region2: Region
) -> np.array:
    """Convert point coordinates from one domain to another
    This will keep the relative position of the points in the two domains the same.
            
    Args:
        points (np.array): _description_
        domain1 (Domain): _description_
        domain2 (Domain): _description_
    """
    assert(region1.dim == region2.dim), f"dimension of two domains don't match, got {region1.dim} and {region2.dim}"
    if len(points.shape) == 1:
        points = points[None]
    assert len(points.shape) == 2 and points.shape[1] == region1.dim, \
        f"point dimension should be (n, {region1.dim}), but got {points.shape}"
    if region1 == region2:
        return points 
    else:
        scale_factors = region2.deltas / region1.deltas
        new_points = region2.cornors[0] + (points - region1.cornors[0]) * scale_factors
        return new_points
