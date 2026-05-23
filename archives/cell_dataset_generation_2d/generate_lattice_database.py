import os
os.chdir(os.path.dirname(os.path.realpath(__file__)))

from cellgen.cells.database import StrutLatticeDatabase

db = StrutLatticeDatabase.build(verbose=True)
db.summary()
db.save("./database/lattice_db_2d.pkl")
