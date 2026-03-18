# generateTRUSS Function Documentation

## Overview

The `generateTRUSS` function has been successfully implemented in `cell_generation.py`. It generates mixed truss lattice structures by randomly combining symmetric lattice types with configurable diameters.

## Features

### 1. **Random Lattice Selection**
- Randomly selects a subset of available symmetric lattice types
- Number of types can be specified or chosen randomly (1-4 types by default)
- Ensures variety without always combining all lattices

### 2. **Symmetric Lattices Only**
The function includes only symmetric lattice structures:
- ✅ **cube** - Basic cubic structure
- ✅ **octahedron** - Octahedral structure
- ✅ **octet_truss** - Octet truss (very strong)
- ✅ **cross_lattice** - Cross diagonal pattern
- ✅ **star_cube** - Star-shaped cube
- ✅ **enhanced_voxel** - Enhanced voxel structure
- ✅ **tesseract** - Tesseract (4D cube projection)
- ✅ **vintiles** - Vintiles structure
- ✅ **fcc** - Face-Centered Cubic
- ✅ **volume_center** - Volume-centered star

**Excluded:** tetrahedron (not symmetric)

### 3. **Configurable Diameters**
- Each lattice type has a default diameter
- Custom diameters can be specified per lattice type
- Allows fine control over the resulting structure

## Function Signature

```python
def generateTRUSS(self, num_types=None, diameters=None, seed=None):
    """
    Generate mixed truss lattice structures by randomly combining symmetric lattice types.
    
    Parameters:
    -----------
    num_types : int, optional
        Number of lattice types to combine. 
        If None, randomly selects 1-4 types.
        
    diameters : dict, optional
        Dictionary mapping lattice names to diameters.
        Example: {'cube': 0.15, 'octahedron': 0.25}
        If None or a lattice is not in dict, uses default diameter.
        
    seed : int, optional
        Random seed for reproducibility.
        
    Returns:
    --------
    F : ndarray
        Implicit field representing the truss structure
    (x, y, z) : tuple of ndarrays
        Coordinate arrays
    """
```

## Usage Examples

### Example 1: Random TRUSS (Default Settings)

```python
from cellgen.cell_generation import LatticeGenerator

gen = LatticeGenerator(resolution=50)
F, (x, y, z) = gen.generateTRUSS()
# Randomly selects 1-4 lattice types with default diameters
```

### Example 2: Specific Number of Types
```python
gen = LatticeGenerator(resolution=50)
F, coords = gen.generateTRUSS(num_types=2, seed=42)
# Combines exactly 2 randomly selected lattice types
```

### Example 3: Custom Diameters
```python
custom_diameters = {
    'cube': 0.15,
    'octahedron': 0.25,
    'octet_truss': 0.1,
}
gen = LatticeGenerator(resolution=50)
F, coords = gen.generateTRUSS(num_types=3, diameters=custom_diameters, seed=123)
# Uses custom diameters for specified lattices
```

### Example 4: Single Lattice Type
```python
gen = LatticeGenerator(resolution=50)
F, coords = gen.generateTRUSS(num_types=1, seed=789)
# Generates a single randomly selected lattice type
```

### Example 5: Custom Domain

```python
from cellgen.domain import Domain

custom_domain = Domain((0, 0, 0, 2, 2, 2))
gen = LatticeGenerator(domain=custom_domain, resolution=50)
F, coords = gen.generateTRUSS(num_types=3)
# Generates TRUSS in custom domain [0,2]³
```

## Visualization

```python
from cellgen.plot.implicit_plotter import ImplicitPlotter

# Generate TRUSS
gen = LatticeGenerator(resolution=50)
F, coords = gen.generateTRUSS(num_types=2, seed=42)

# Visualize
plotter = ImplicitPlotter(resolution=50)
plotter.plot(F, name='Mixed_TRUSS', smooth_iter=15)
```

## Implementation Details

### Key Methods

1. **`generateTRUSS`** - Main function to generate mixed truss structures
2. **`_scale_points_to_domain`** - Scales lattice points from unit cube to domain
3. **`_calculate_strut_field`** - Calculates implicit field for individual struts

### Algorithm

1. **Select lattice types**: Randomly choose `num_types` from available symmetric lattices
2. **For each lattice type**:
   - Load points and connectivity grid
   - Apply custom or default diameter
   - Scale points to fit domain
   - Generate implicit field for each strut (edge)
   - Union with accumulator using `np.minimum` (for SDF union)
3. **Return combined field** and coordinates

### Strut Field Calculation

Each strut is modeled as a capped cylinder using signed distance fields:
- **Axial constraint**: Limits length along the strut axis
- **Radial constraint**: Limits radius perpendicular to axis
- **Intersection**: Both constraints must be satisfied

The implementation uses:
- **Dot product** for efficient angle calculations
- **Vectorized operations** for performance
- **Safe division** to handle edge cases

## Default Diameters

Each lattice type has a carefully chosen default diameter:

| Lattice Type | Default Diameter | Notes |
|--------------|------------------|-------|
| cube | 0.3 | Basic structure |
| octahedron | 0.3 | Medium density |
| octet_truss | 0.2 | Complex, thinner struts |
| cross_lattice | 0.15 | Diagonal, thinner |
| star_cube | 0.2 | Star pattern |
| enhanced_voxel | 0.15 | Dense, thinner |
| tesseract | 0.1 | Very complex |
| vintiles | 0.2 | Medium density |
| fcc | 0.15 | Dense packing |
| volume_center | 0.2 | Radial structure |

## Benefits

1. ✅ **Variety**: Random selection ensures diverse structures
2. ✅ **Symmetric**: Only symmetric lattices for better mechanical properties
3. ✅ **Customizable**: Control over number of types and diameters
4. ✅ **Reproducible**: Seed parameter for consistent results
5. ✅ **Efficient**: Optimized dot product calculations
6. ✅ **Flexible**: Works with any domain size

## Notes

- The function automatically scales lattice structures to fit the specified domain
- Struts are combined using implicit union (minimum SDF)
- For visualization, increase `smooth_iter` parameter for smoother surfaces
- Higher resolution produces better quality but slower computation

