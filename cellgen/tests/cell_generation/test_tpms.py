from cellgen.cells.data import schwarz_p 
from cellgen.cells import TPMSCell
from cellgen.plot import ImplicitPlotter, plotter

F = schwarz_p

cell = TPMSCell(F)
cell.create()

# plotter = ImplicitPlotter(cell)
# plotter.plot()