from .init_holes import initialize_holes
from .ALCOA_aircraft_bracket_3d import initialize_alcoa_bracket_3d
from .cantilever_beam_mid import initialize_cantilever_example_mid
from .cantilever_beam_btm import initialize_cantilever_example_bottom
try:
    from .cell_conn_2d import initialize_cell_conn_2d
    from .cell_conn_3d import initialize_cell_conn_3d
except ImportError:
    print("dolfinx_mpc is unavailable, cell connection benchmark would be unaccessable")
from .mbb_beam import initialize_mbb_beam_example
from .L_bracket import initialize_L_bracket
from .cantilever_3d import initialize_cantilever_3d
from .plate_support_3d import initialize_plate_support_3d
from .square_problem_2d import initialize_square_problem_2d
from .gripper_2d import initialize_gripper_2d