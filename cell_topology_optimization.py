from cellgen import Domain
from cellgen.generator.cell_generation import LatticeGenerator
from contextlib import ContextDecorator

"""
Topology Optimization based on level set method in the connection of the cell
"""

class test_decorator(ContextDecorator):
    def __init__(self):
        pass

    def __enter__(self):
        print("Starting topology optimization test...")

    def __exit__(self, *args):
        print("Topology optimization test completed.")


@test_decorator()
def generate_boundary_cells(resolution=64):
    generator = LatticeGenerator(domain=Domain((0, 0, 0, 1, 1, 1)), resolution=resolution)
    # generate the truss cells for left and right boundaries
    cell_left = generator.generateTRUSS()
    cell_right = generator.generateTRUSS()


generate_boundary_cells()

