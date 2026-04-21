import os
from demos.mbb_beam.mbb_beam_DBSLM import MBBDensityLSMProblem
from cellgen.problems import DensityLevelSetOptimProblemConfig
from cellgen.drivers import DensityLSMDriverConfig

os.chdir(os.path.dirname(__file__))

"""
Compare the solution of an MBB beam with and without nucleation
"""

def main():
    