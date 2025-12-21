import numpy as np
from cellgen.plot.plotter import ImplicitPlotter
from ..utils.domain import Domain
from .data.strut_cell_data import (
    get_tesseract_data,
    get_cube_data,
    get_octahedron_data,
    get_octet_truss_data,
    get_cross_lattice_data,
    get_star_cube_data,
    get_enhanced_voxel_data,
    get_vintiles_data,
    get_face_centered_cubic_data,
    get_volume_center_data,
)

class LatticeGenerator:
    """
    A class to generate cells by expression
    """
    def __init__(self, domain=None, resolution=100):
        """
        Initialize the lattice generator.

        :param domain: Domain object or tuple defining spatial bounds
        :param resolution: Number of grid points in each dimension
        """
        if domain is None:
            self.domain = Domain()
        elif isinstance(domain, Domain):
            self.domain = domain
        else:
            self.domain = Domain(domain)
        self.resolution = resolution

    def generateTPMS(self, alpha: tuple=(1.0, 0.0, 0.0), t:tuple=(0., 0., 0.)):
        """
        Triply Periodic Minimal Surfaces (TPMS)
        :param alpha: weights for each TPMS type
        :param t: thresholds for each TPMS type
        :return:
        """
        # Create grid in the specified domain
        x, y, z = self.domain.linspace(self.resolution)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        # Calculate scale factors to map domain to [-pi, pi] for periodic functions
        # This ensures one complete period across the domain
        deltas = self.domain.deltas
        scale_x = 2 * np.pi / deltas[0]
        scale_y = 2 * np.pi / deltas[1]
        scale_z = 2 * np.pi / deltas[2]

        # Map coordinates to periodic space
        X_periodic = scale_x * (X - self.domain.xmin) - np.pi
        Y_periodic = scale_y * (Y - self.domain.ymin) - np.pi
        Z_periodic = scale_z * (Z - self.domain.zmin) - np.pi

        # Schwarz P
        F1 = np.cos(X_periodic) + np.cos(Y_periodic) + np.cos(Z_periodic) + t[0]
        # Schwarz D
        F2 = np.cos(X_periodic) * np.cos(Y_periodic) * np.cos(Z_periodic) - np.sin(X_periodic) * np.sin(Y_periodic) * np.sin(Z_periodic) + t[1]
        # Schoen F-RD
        F3 = 8 * np.cos(X_periodic) * np.cos(Y_periodic) * np.cos(Z_periodic) - (
                np.cos(2 * X_periodic) * np.cos(2 * Y_periodic) + np.cos(2 * X_periodic) * np.cos(2 * Z_periodic) + np.cos(2 * Y_periodic) * np.cos(2 * Z_periodic)
             ) + t[2]
        F_stack = np.stack([F1, F2, F3], axis=0)
        F = np.tensordot(np.array(alpha), F_stack, axes=([0], [0]))

        # # Trigonometric surface
        # F4 = (np.sin(X) * np.sin(Y) * np.sin(Z) +
        #       np.sin(X) * np.cos(Y) * np.cos(Z) +
        #       np.cos(X) * np.sin(Y) * np.cos(Z) +
        #       np.cos(X) * np.cos(Y) * np.sin(Z)) + t[3]
        #
        # # Gyroid
        # 
        return F, (x, y, z)

    def generateTRUSS(self, num_types=None, diameters=None, seed=None):
        """
        Generate mixed truss lattice structures by randomly combining symmetric lattice types.

        :param num_types: Number of lattice types to combine (default: random 1-4)
        :param diameters: Dictionary mapping lattice names to diameters, or None for defaults
        :param seed: Random seed for reproducibility
        :return: Implicit field F and coordinates (x, y, z)
        """
        if seed is not None:
            np.random.seed(seed)

        # Define symmetric lattice types (exclude tetrahedron - not symmetric)
        available_lattices = {
            'cube': get_cube_data,
            'octahedron': get_octahedron_data,
            'octet_truss': get_octet_truss_data,
            'cross_lattice': get_cross_lattice_data,
            'star_cube': get_star_cube_data,
            'enhanced_voxel': get_enhanced_voxel_data,
            'tesseract': get_tesseract_data,
            'vintiles': get_vintiles_data,
            'fcc': get_face_centered_cubic_data,
            'volume_center': get_volume_center_data,
        }

        # Randomly select how many lattice types to combine
        if num_types is None:
            # Select between 1 and 4 types (inclusive)
            num_types = np.random.randint(1, 4)

        # Ensure at least 1 type is selected
        num_types = max(1, min(num_types, len(available_lattices)))

        # Randomly select which lattice types to use
        selected_names = np.random.choice(
            list(available_lattices.keys()),
            size=num_types,
            replace=False
        )
        # Create meshgrid once
        x, y, z = self.domain.linspace(self.resolution)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        # Initialize accumulator
        accumulator = None

        # Generate each selected lattice type
        for name in selected_names:
            points, grid, default_diameter = available_lattices[name]()

            # Use custom diameter if provided, otherwise use default
            if diameters is not None and name in diameters:
                diameter = diameters[name]
            else:
                diameter = default_diameter

            print(f"  Adding {name} with diameter {diameter:.3f}")

            # Scale points to fit domain
            points_scaled = self._scale_points_to_domain(points)

            # Generate struts for this lattice
            for edge in grid:
                p1_idx, p2_idx = edge
                p1 = points_scaled[p1_idx]
                p2 = points_scaled[p2_idx]
                endpoints = np.concatenate([p1, p2])

                # Calculate strut field
                phi_strut = self._calculate_strut_field(endpoints, diameter)

                # Union with accumulator (SDF union: minimum - most negative wins)
                if accumulator is None:
                    accumulator = phi_strut
                else:
                    accumulator = np.minimum(accumulator, phi_strut)

        return accumulator, (x, y, z)

    def _scale_points_to_domain(self, points):
        """
        Scale points from unit cube [0,1]^3 to the domain.

        :param points: nx3 array of points in unit cube
        :return: nx3 array of scaled points
        """
        # Original points are in [0, 1]^3
        # Scale to domain
        min_coords = np.array([self.domain.xmin, self.domain.ymin, self.domain.zmin])
        deltas = self.domain.deltas

        return points * deltas + min_coords


    def _calculate_strut_field(self, endpoints, diameter):
        """
        Build the implicit field for a single strut and union it into an accumulator.

        Parameters
        - endpoints: array-like of length 6 [x1, y1, z1, x2, y2, z2]
        - diameter: float, strut diameter
        - accumulator: None or np.ndarray (nx, ny, nz), existing combined field

        Returns
        - combined: np.ndarray (nx, ny, nz), union of accumulator and current strut field
        """
        # Create meshgrid using Domain
        x, y, z = self.domain.linspace(self.resolution)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        # Extract endpoints
        p1 = np.array(endpoints[:3])
        p2 = np.array(endpoints[3:])
        midpoint = (p1 + p2) / 2.0
        axis = (p2 - p1) / 2.0
        L = np.linalg.norm(axis)

        # Grid points relative to midpoint
        rel = np.stack((X - midpoint[0], Y - midpoint[1], Z - midpoint[2]), axis=-1)
        rel_flat = rel.reshape(-1, 3)
        axis_safe = axis if L > 1e-8 else np.array([1.0, 0.0, 0.0])
        axis_len_safe = max(L, 1e-8)

        # Dot product and distances
        dist = np.linalg.norm(rel_flat, axis=1)
        dist_safe = np.maximum(dist, 1e-8)
        cos_theta = np.abs(np.dot(rel_flat, axis_safe)) / (dist_safe * axis_len_safe)
        cos_theta = np.clip(cos_theta, 0.0, 1.0)
        sin_theta = np.sqrt(1.0 - cos_theta**2)

        # Implicit field components for capped cylinder
        R = diameter / 2.0
        # Distance from axis and from end caps
        dist_from_axis = dist * sin_theta
        dist_along_axis = dist * cos_theta

        # SDF: negative inside, positive outside
        # For a capped cylinder, we take max of radial and axial distances
        sdf_radial = dist_from_axis - R  # negative inside radius
        sdf_axial = dist_along_axis - L   # negative inside length

        # Union of constraints: inside if BOTH radial AND axial are satisfied
        phi_strut = np.maximum(sdf_radial, sdf_axial)
        phi_strut = phi_strut.reshape(X.shape)
        return phi_strut

def main():
    alpha = np.random.rand(3)
    t = np.random.uniform(-0.5, 0.5, size=3)

    # Create instance of LatticeGenerator with default domain
    generator = LatticeGenerator(resolution=30)
    F1, (x, y, z) = generator.generateTPMS(
        alpha=tuple(alpha),
        t=tuple(t),
    )

    # Use Implicit plotter with default domain
    plotter = ImplicitPlotter(resolution=30)
    plotter.plot(F1, name='TPMS', smooth_iter=10)

if __name__ == "__main__":
    main()