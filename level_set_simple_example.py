import matplotlib.pyplot as plt
import numpy as np
import math

# Initialize simulation parameters
Data = {
    "nx": 20,
    "ny": 20,
    "h": 2.0 / 20,  # Grid spacing: domain size / number of points
    "dt": 0.001,     # Time step
    "nt": 100,       # Number of time steps
    "t": np.linspace(0, 0.1, 100)  # Time array
}

# Setup spatial grid
x = np.linspace(-1, 1, Data["nx"])
y = np.linspace(-1, 1, Data["ny"])
X, Y = np.meshgrid(x, y)

# Initialize quatrefoil level set
ll = -0.6  # use the first value from init_quatrefoil function
U0 = np.zeros((Data["nx"], Data["ny"]))
for i in range(0, Data["nx"]):
    for j in range(0, Data["ny"]):
        if x[i] != 0:  # Avoid division by zero
            rr = 0.6 + 0.4 * np.sin(4.0 * math.atan(y[j] / x[i]))
        else:
            rr = 0.6
        U0[i][j] = ll + np.sqrt(x[i] ** 2 + y[j] ** 2) / rr

# Plot initial condition
fig, ax = plt.subplots()
cs = ax.contour(x, y, U0.T)
ax.set_title("Quatrefoil Initial Contour Plot")
plt.show()

# Prepare index arrays for periodic boundary conditions
ip = np.zeros(Data["nx"], dtype=int)
im = np.zeros(Data["nx"], dtype=int)
for i in range(0, Data["nx"]):
    ip[i] = (i + 1) % Data["nx"]
    im[i] = (i - 1) % Data["nx"]

# Initialize temporary array
Utemp = np.zeros((Data["nx"], Data["ny"]))

# Main loop over time
for n in range(0, Data["nt"]):

    # Spatial loop for updating the mesh
    for i in range(0, Data["nx"]):
        for j in range(0, Data["ny"]):
            # First-order derivatives
            px = (U0[ip[i]][j] - U0[im[i]][j]) / (2 * Data["h"])
            py = (U0[i][ip[j]] - U0[i][im[j]]) / (2 * Data["h"])

            # Second-order derivatives
            pxx = (U0[ip[i]][j] - 2 * U0[i][j] + U0[im[i]][j]) / (Data["h"] ** 2)
            pyy = (U0[i][ip[j]] - 2 * U0[i][j] + U0[i][im[j]]) / (Data["h"] ** 2)
            pxy = (U0[ip[i]][ip[j]] + U0[im[i]][im[j]] - U0[im[i]][ip[j]] - U0[ip[i]][im[j]]) / (4 * Data["h"] ** 2)

            # Curvature gradient
            agrad2 = px ** 2 + py ** 2 + 0.001
            curvegrad = (pxx * py ** 2 - 2.0 * px * py * pxy + pyy * px ** 2) / agrad2

            # New mesh
            Utemp[i][j] = U0[i][j] + curvegrad * Data["dt"]

    # Update U0 for next iteration
    U0 = Utemp.copy()

    # Plot every 10 steps to visualize evolution
    if n % 10 == 0 or n == Data["nt"] - 1:
        fig, ax = plt.subplots()
        cs = ax.contour(x, y, U0.T)
        ax.set_title("Motion under the curvature (t={:.5f}/{:.5f})".format(Data["t"][n], Data["t"][-1]))
        plt.pause(0.1)
        plt.show()
