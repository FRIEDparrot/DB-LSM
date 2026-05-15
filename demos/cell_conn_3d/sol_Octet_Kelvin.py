from cellgen.cells import StrutCell, CellSectionType
from cellgen.cells.data import get_octet_truss_data, get_kelvin_data
from cellgen.benchmarks import initialize_cell_conn_3d
from cellgen.utils import Region
import os
os.chdir(os.path.dirname(__file__))

def build_cells():
    nodes_octet, grids_octet = get_octet_truss_data()
    unit_region = Region([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], dim=3)
    Octet_Cell = StrutCell(points=nodes_octet, grid=grids_octet, region=unit_region)
    nodes_kelvin, grids_kelvin = get_kelvin_data()
    Kelvin_Cell = StrutCell(points=nodes_kelvin, grid=grids_kelvin, region=unit_region)
    return Octet_Cell, Kelvin_Cell

def main():
    Octet_Cell, Kelvin_Cell = build_cells()
    mat,msh,V0,V1,V2,phi0,rho0,bcs,ds_load,design_mask,mpc,v = initialize_cell_conn_3d(
        cell1=Kelvin_Cell,
        cell2=Octet_Cell,
        nx=120,
        ny=32,
        nz=32,
        diameter=0.1,
    )
