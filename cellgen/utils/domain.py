import numpy as np

class Domain:
    """
    A class to represent and manage 2D or 3D spatial domains.
    
    Define a Cube-shaped domain at the 3D space
    
    Create a Domain from various input formats:
        - Domain() -> default (-1, -1, -1, 1, 1, 1)
        - Domain(xmin, ymin, zmin, xmax, ymax, zmax) -> tuple of 6 values
        - Domain((xmin, ymin, zmin, xmax, ymax, zmax)) -> single tuple
        - Domain([xmin, xmax], [ymin, ymax], [zmin, zmax]) -> three lists/tuples
    """
    def __init__(self, *args, dim=3):
        """Domain
        Domain(xmin, ymin, zmin, xmax, ymax, zmax) -> tuple of 6 values
        Domain((xmin, ymin, zmin, xmax, ymax, zmax)) -> single tuple
        Domain([xmin, xmax], [ymin, ymax], [zmin, zmax]) -> three lists/tuples
        """
        self.dim = dim
        if len(args) == 0:
            # Default domain
            self.bounds = (-1., -1., -1., 1., 1., 1.)
        elif len(args) == 1:
            # Single tuple/list of 6 values
            bounds = args[0]
            if len(bounds) != 6:
                raise ValueError(f"Domain bounds must have 6 values, got {len(bounds)}")
            self.bounds = tuple(bounds)
        elif len(args) == 3:
            # Three [min, max] pairs
            x_bounds, y_bounds, z_bounds = args
            self.bounds = (x_bounds[0], y_bounds[0], z_bounds[0],
                          x_bounds[1], y_bounds[1], z_bounds[1])
        elif len(args) == 6:
            # Six individual values
            self.bounds = tuple(args)
        else:
            raise ValueError(f"Invalid number of arguments: {len(args)}")

    @property
    def xmin(self):
        return self.bounds[0]

    @property
    def ymin(self):
        return self.bounds[1]

    @property
    def zmin(self):
        return self.bounds[2]

    @property
    def xmax(self):
        return self.bounds[3]

    @property
    def ymax(self):
        return self.bounds[4]

    @property
    def zmax(self):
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
        """Width in z direction"""
        return self.zmax - self.zmin
    
    @property
    def deltas(self):
        """Return (dx, dy, dz) as a numpy array"""
        return np.array([self.dx, self.dy, self.dz])
    
    @property
    def cornors(self):
        """Return the cornor point as 2 tuples"""
        return np.array([self.xmin, self.ymin, self.zmin]), np.array([self.xmax, self.ymax, self.zmax])
    
    @property
    def center(self):
        """Return center point (x, y, z)"""
        return ((self.xmin + self.xmax) / 2,
                (self.ymin + self.ymax) / 2,
                (self.zmin + self.zmax) / 2)
    
    def to_tuple(self) -> tuple:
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
        z = np.linspace(self.zmin, self.zmax, resolution)
        return x, y, z

    def meshgrid(self, resolution):
        """
        Generate meshgrid for the domain.

        :param resolution: Number of points in each dimension
        :return: (X, Y, Z) meshgrid arrays
        """
        x, y, z = self.linspace(resolution)
        return np.meshgrid(x, y, z, indexing="ij")

    def __repr__(self):
        return f"Domain(x=[{self.xmin}, {self.xmax}], y=[{self.ymin}, {self.ymax}], z=[{self.zmin}, {self.zmax}])"

    def __iter__(self):
        """Allow unpacking: xmin, ymin, zmin, xmax, ymax, zmax = domain"""
        return iter(self.bounds)


def transform_domain_points(
    points: np.array,
    domain1: Domain,
    domain2: Domain) -> np.array:
    """Convert point coordinates from one domain to another
    
    Args:
        points (np.array): _description_
        domain1 (Domain): _description_
        domain2 (Domain): _description_
    """
    assert(domain1.dim == domain2.dim), f"dimension of two domains don't match, got {domain1.dim} and {domain2.dim}"
    if len(points.shape) == 1:
        points = points[None]
    assert len(points.shape) == 2 and points.shape[1] == domain1.dim, \
        f"point dimension should be (n, {domain1.dim}), but got {points.shape}"
    if domain1 == domain2:
        return points 
    else:
        scale_factors = domain2.deltas / domain1.deltas
        new_points = domain2.cornors[0] + (points - domain1.cornors[0]) * scale_factors
        return new_points
    