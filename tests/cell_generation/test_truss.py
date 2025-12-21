import os
print(os.getcwd())

from cellgen.cells.cell_generation import LatticeGenerator
from cellgen.plot.plotter import ImplicitPlotter
from cellgen.utils.domain import Domain

"""
Demo: generateTRUSS - Random Mixed Truss Lattice Generation
Shows how to generate and visualize mixed truss structures
"""

def demo_basic():
    """Basic TRUSS generation with default settings"""
    print("=" * 60)
    print("DEMO 1: Basic TRUSS Generation (Random)")
    print("=" * 60)

    gen = LatticeGenerator(resolution=50)
    F, (x, y, z) = gen.generateTRUSS()   # not use seed here 

    # Visualize using ImplicitPlotter
    plotter = ImplicitPlotter(resolution=50)
    plotter.plot(F, name='Random_TRUSS', smooth_iter=15)


def demo_specific_types():
    """Generate TRUSS with specific number of types"""
    print("\n" + "=" * 60)
    print("DEMO 2: TRUSS with Exactly 2 Lattice Types")
    print("=" * 60)

    gen = LatticeGenerator(resolution=50)
    F, _ = gen.generateTRUSS(num_types=2, seed=123)

    plotter = ImplicitPlotter(resolution=50)
    plotter.plot(F, name='Two_Type_TRUSS', smooth_iter=15)


def demo_custom_diameters():
    """Generate TRUSS with custom diameters"""
    print("\n" + "=" * 60)
    print("DEMO 3: TRUSS with Custom Diameters")
    print("=" * 60)

    # Define custom diameters for specific lattices
    custom_diameters = {
        'cube': 0.20,          # Thicker cube edges
        'octahedron': 0.15,    # Thinner octahedron
        'octet_truss': 0.12,   # Very thin octet truss
    }

    gen = LatticeGenerator(resolution=50)
    F, _ = gen.generateTRUSS(num_types=3, diameters=custom_diameters, seed=456)

    plotter = ImplicitPlotter(resolution=50)
    plotter.plot(F, name='Custom_Diameter_TRUSS', smooth_iter=15)


def demo_single_lattice():
    """Generate single lattice type"""
    print("\n" + "=" * 60)
    print("DEMO 4: Single Lattice Type (Random Selection)")
    print("=" * 60)

    gen = LatticeGenerator(resolution=50)
    F, _ = gen.generateTRUSS(num_types=1, seed=789)

    plotter = ImplicitPlotter(resolution=50)
    plotter.plot(F, name='Single_TRUSS', smooth_iter=15)


def demo_custom_domain():
    """Generate TRUSS in custom domain"""
    print("\n" + "=" * 60)
    print("DEMO 5: TRUSS in Custom Domain [0,2]³")
    print("=" * 60)

    custom_domain = Domain((0, 0, 0, 2, 2, 2))
    gen = LatticeGenerator(domain=custom_domain, resolution=50)
    print(f"Domain: {gen.domain}")
    F, _ = gen.generateTRUSS(num_types=3, seed=321)

    plotter = ImplicitPlotter(domain=custom_domain, resolution=50)
    plotter.plot(F, name='Custom_Domain_TRUSS', smooth_iter=15)


def demo_comparison():
    """Compare different random seeds"""
    print("\n" + "=" * 60)
    print("DEMO 6: Multiple Random TRUSS Structures")
    print("=" * 60)

    seeds = [42, 123, 456]
    gen = LatticeGenerator(resolution=50)

    for i, seed in enumerate(seeds, 1):
        print(f"\n--- Structure {i} (seed={seed}) ---")
        F, _ = gen.generateTRUSS(num_types=2, seed=seed)

        plotter = ImplicitPlotter(resolution=50)
        plotter.plot(F, name=f'TRUSS_Seed_{seed}', smooth_iter=15)


def demo_high_resolution():
    """Generate high-resolution TRUSS"""
    print("\n" + "=" * 60)
    print("DEMO 7: High Resolution TRUSS")
    print("=" * 60)

    gen = LatticeGenerator(resolution=80)
    F, _ = gen.generateTRUSS(num_types=2, seed=999)

    plotter = ImplicitPlotter(resolution=80)
    plotter.plot(F, name='High_Res_TRUSS', smooth_iter=20)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TRUSS GENERATION DEMONSTRATION")
    print("=" * 60)
    print("\nThis demo shows various ways to use plotTRUSS().")
    print("Each demo will open a visualization window.")
    print("Close the window to proceed to the next demo.\n")

    # Run demos
    # Uncomment the demos you want to run

    demo_basic()              # Random mixed TRUSS
    # demo_specific_types()   # Exactly 2 types
    # demo_custom_diameters() # Custom diameters
    # demo_single_lattice()   # Single lattice
    # demo_custom_domain()    # Custom domain
    # demo_comparison()       # Multiple random structures
    # demo_high_resolution()  # High resolution

    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE!")
    print("=" * 60)

