from microgen.shape import (
    AbstractLattice,
    BodyCenteredCubic,
    Cubic,
    Cuboctahedron,
    CustomLattice,
    Diamond,
    FaceCenteredCubic,
    Octahedron,
    OctetTruss,
    RhombicCuboctahedron,
    RhombicDodecahedron,
    TruncatedCube,
    TruncatedCuboctahedron,
    TruncatedOctahedron,
)
from microgen import Tpms
import cadquery as cq
from enum import Enum  
from typing import Callable
import os 


os.chdir(os.path.dirname(__file__))

class ConnFeature(Enum):
    """
    Using these type of connection can determine which cell can be connected to 
    """
    Cornor = 0
    
    # these types can be used for create half connection cells
    EdgeCenter = 1
    FaceCenter = 2
    VolumeCenter = 3   # have vortex at center of cell, 
    
    # other types 
    HeteroType = 100 # heterogenous without any of above connection features
    
    # tpms connection types 
    TpmsSurface = 200


class ConnectionStruct():
    def __init__(self,
                 lattice: Callable, 
                 features: list[ConnFeature], 
                 half_cell: bool = False,
                 **kwargs):
        self.lattice = lattice
        self.features = features 
        self.half_cell = half_cell
        
    def generate(self, *args, **kwargs)-> cq.Shape:
        cell = self.lattice(*args, **kwargs)
        return cell.generate()

# generate cell for each functions 
strut_functions = [
    Cubic,
    BodyCenteredCubic,
    FaceCenteredCubic,
    Diamond,
    OctetTruss,
    TruncatedOctahedron,
    TruncatedCube,
    TruncatedCuboctahedron,
    RhombicCuboctahedron,
    RhombicDodecahedron,
    Octahedron,
    Cuboctahedron
]

# ================== Basic Cells ===================  
CubicConn = ConnectionStruct(
    lattice=Cubic,
    features=[ConnFeature.Cornor, ConnFeature.EdgeCenter],
    half_cell=False,
)
BCCConn = ConnectionStruct(
    lattice=BodyCenteredCubic,
    features=[ConnFeature.Cornor, ConnFeature.VolumeCenter],
    half_cell=False,
)

FCCConn = ConnectionStruct(
    lattice=FaceCenteredCubic,
    features=[ConnFeature.Cornor, ConnFeature.FaceCenter],
    half_cell=False,
)

DiamondConn = ConnectionStruct(
    lattice=Diamond,
    features=[ConnFeature.Cornor, ConnFeature.EdgeCenter, ConnFeature.FaceCenter],
    half_cell=False,
)

OctetTrussConn = ConnectionStruct(
    lattice=OctetTruss,
    features=[ConnFeature.Cornor, ConnFeature.FaceCenter],
    half_cell=False,
)

TruncatedOctahedronConn = ConnectionStruct(
    lattice=TruncatedOctahedron,
    features=[ConnFeature.HeteroType],
    half_cell=False,
)

TruncatedCubeConn = ConnectionStruct(
    lattice=TruncatedCube,
    features=[ConnFeature.EdgeCenter],
    half_cell=False,
)

TruncatedCuboctahedronConn = ConnectionStruct(
    lattice=TruncatedCuboctahedron,
    features=[ConnFeature.HeteroType],
    half_cell=False,
)

RhombicCuboctahedronConn = ConnectionStruct(
    lattice=RhombicCuboctahedron,
    features=[ConnFeature.HeteroType],
    half_cell=False,
)

RhombicDodecahedronConn = ConnectionStruct(
    lattice=RhombicDodecahedron,
    features=[ConnFeature.Cornor, ConnFeature.FaceCenter],
    half_cell=False,
)

OctahedronConn = ConnectionStruct(
    lattice=Octahedron,
    features=[ ConnFeature.FaceCenter],
    half_cell=False,
)

CuboctahedronConn = ConnectionStruct(
    lattice=Cuboctahedron,
    features=[ConnFeature.FaceCenter],
    half_cell=False,
)
