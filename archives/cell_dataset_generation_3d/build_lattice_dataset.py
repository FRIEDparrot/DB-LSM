import os 
os.chdir(os.path.dirname(__file__)) 
from cellgen.cells.database import StrutLatticeDatabase, STRUT_SPECS_3D 

db = StrutLatticeDatabase.build(STRUT_SPECS_3D)
db.save("./database/strut_lattice_database_3d.pkl")