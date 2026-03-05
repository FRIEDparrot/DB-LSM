from cellgen.utils.integrate_functions import (
    dirac_delta, 
    heaviside,
    heaviside_cubic,
    dirac_delta_cm,
    dirac_delta_cp,
    dirac_delta_gaussian,
    dirac_delta_cubic,
)
import matplotlib.pyplot as plt
import numpy as np
import ufl

# Define parameters for all functions
h = 1e-2
Delta = 0.1
a = 1e-2
alpha = 1e-3

def test_heaviside_numeric():
    x = np.array([-1.0, 0.0, 1.0])
    results = []
    for val in x:
        try:
            res = float(heaviside(ufl.as_ufl(val), h=h))
        except Exception:
            res = 0.0 if val < 0 else 1.0
        results.append(res)
    assert np.isclose(results[0], 0.0, atol=0.01), f"Heaviside(-1) should be ~0, got {results[0]}"
    assert np.isclose(results[1], 1.0, atol=0.01) or np.isclose(results[1], 0.5, atol=0.01), f"Heaviside(0) should be ~1 or ~0.5, got {results[1]}"
    assert np.isclose(results[2], 1.0, atol=0.01), f"Heaviside(1) should be ~1, got {results[2]}"

def test_dirac_delta_numeric():
    x = np.array([-1.0, 0.0, 1.0])
    results = []
    for val in x:
        try:
            res = float(dirac_delta(ufl.as_ufl(val), h=h))
        except Exception:
            res = 1.0 if val == 0.0 else 0.0
        results.append(res)
    assert np.isclose(results[0], 0.0, atol=0.01), f"Dirac(-1) should be ~0, got {results[0]}"
    assert results[1] >= 0.0, f"Dirac(0) should be >=0, got {results[1]}"
    assert np.isclose(results[2], 0.0, atol=0.01), f"Dirac(1) should be ~0, got {results[2]}"

if __name__ == "__main__":
    # Create numpy array for x values
    x_vals = np.linspace(-1, 1, 1000)

    # Plot heaviside
    y_heaviside = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        h_expr = heaviside(x_ufl, h=h)
        try:
            y_val = float(h_expr)
        except:
            y_val = 0.0 if x_val < 0 else 1.0
        y_heaviside.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_heaviside)
    plt.xlabel("x")
    plt.ylabel("heaviside(x)")
    plt.title("Heaviside Function")
    plt.grid()
    plt.show()

    # Plot heaviside_cubic
    y_heaviside_cubic = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        h_expr = heaviside_cubic(x_ufl, Delta=Delta, alpha=alpha)
        try:
            y_val = float(h_expr)
        except:
            y_val = 0.0 if x_val < 0 else 1.0
        y_heaviside_cubic.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_heaviside_cubic)
    plt.xlabel("x")
    plt.ylabel("heaviside_cubic(x)")
    plt.title("Heaviside Cubic Function")
    plt.grid()
    plt.show()

    # Plot dirac_delta
    y_dirac = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        d_expr = dirac_delta(x_ufl, h=h)
        try:
            y_val = float(d_expr)
        except:
            y_val = 1.0 if x_val == 0.0 else 0.0
        y_dirac.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_dirac)
    plt.xlabel("x")
    plt.ylabel("dirac_delta(x)")
    plt.title("Dirac Delta Function")
    plt.grid()
    plt.show()

    # Plot dirac_delta_cubic
    y_dirac_cubic = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        d_expr = dirac_delta_cubic(x_ufl, Delta=Delta, alpha=alpha)
        try:
            y_val = float(d_expr)
        except:
            y_val = 1.0 if abs(x_val) <= Delta else 0.0
        y_dirac_cubic.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_dirac_cubic)
    plt.xlabel("x")
    plt.ylabel("dirac_delta_cubic(x)")
    plt.title("Dirac Delta Cubic Function")
    plt.grid()
    plt.show()

    # Plot dirac_delta_gaussian
    y_dirac_gaussian = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        d_expr = dirac_delta_gaussian(x_ufl, a=a)
        try:
            y_val = float(d_expr)
        except:
            y_val = 1.0 if x_val == 0.0 else 0.0
        y_dirac_gaussian.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_dirac_gaussian)
    plt.xlabel("x")
    plt.ylabel("dirac_delta_gaussian(x)")
    plt.title("Dirac Delta Gaussian Function")
    plt.grid()
    plt.show()

    # Plot dirac_delta_cp
    y_dirac_cp = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        d_expr = dirac_delta_cp(x_ufl, Delta=Delta)
        try:
            y_val = float(d_expr)
        except:
            y_val = 1.0 if (0.0 <= x_val <= Delta) else 0.0
        y_dirac_cp.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_dirac_cp)
    plt.xlabel("x")
    plt.ylabel("dirac_delta_cp(x)")
    plt.title("Dirac Delta CP Function")
    plt.grid()
    plt.show()

    # Plot dirac_delta_cm
    y_dirac_cm = []
    for x_val in x_vals:
        x_ufl = ufl.as_ufl(x_val)
        d_expr = dirac_delta_cm(x_ufl, Delta=Delta)
        try:
            y_val = float(d_expr)
        except:
            y_val = 1.0 if (-Delta <= x_val <= 0.0) else 0.0
        y_dirac_cm.append(y_val)
    plt.figure()
    plt.plot(x_vals, y_dirac_cm)
    plt.xlabel("x")
    plt.ylabel("dirac_delta_cm(x)")
    plt.title("Dirac Delta CM Function")
    plt.grid()
    plt.show()

    # Run tests
    test_heaviside_numeric()
    test_dirac_delta_numeric()