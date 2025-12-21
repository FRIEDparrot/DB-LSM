import numpy as np

x = np.arange(0, 20, 1)
xp = np.roll(x, -1)
xm = np.roll(x, 1)

print(xp, xm)