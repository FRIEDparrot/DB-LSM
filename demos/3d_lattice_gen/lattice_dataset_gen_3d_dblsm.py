import os 
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from cellgen.cells import StrutLatticeDatabase
from cellgen.benchmarks import initialize_cell_conn_3d

def main():
    # Create a lattice database
    lattice_db = StrutLatticeDatabase.load(
        "strut_lattice_database_3d.pkl",
    )
    lattice_db.summary()

    # # Generate a dataset of 3D lattices
    # lattice_db.generate_dataset(num_samples=100, output_dir="lattice_dataset_3d")

    # print("Dataset generation complete. Lattices saved in 'lattice_dataset_3d' directory.")


if __name__ == "__main__": 
    main()