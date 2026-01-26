from re import X
import numpy as np 
import matplotlib.pyplot as plt
import pathlib
import sys
from cellgen.top.ground_structure import create_ground_structure
from scipy.optimize import linprog
import os  

os.chdir(pathlib.Path(__file__).parent)

"""
Solve a cantilever beam problem with ground structure using CellGen. 
"""
# Material properties
E = 210e9  # Young's modulus (Pa)
nu = 0.3   # Poisson's ratio
sigma_t = 250e6  # Tensile strength (Pa) - typical for steel
sigma_c = 250e6  # Compressive strength (Pa) 

# Geometry and mesh 
elx, ely = 20, 10
w = 0.5 
h = 0.3 
x_coords = np.linspace(0, w, elx+1)
y_coords = np.linspace(0, h, ely+1)
X, Y = np.meshgrid(x_coords, y_coords, indexing='xy')
nodes = np.vstack([X.ravel(), Y.ravel()]).T


points_tag = np.arange((elx+1)*(ely+1)).reshape((elx+1, ely+1))  # y, x  
tag_mapping = np.arange(0, (elx+1)*(ely+1)).reshape((ely+1, elx+1)).T  # x, y
conn = create_ground_structure((elx+1, ely+1), dim=2, level=20, tag_mapping=tag_mapping)

# number of nodes, elements, dofs
num_nodes = nodes.shape[0]
num_elems = conn.shape[0]
ndofs = (elx + 1) *(ely + 1) * 2    # 2 dofs per node 

# create equilibrium matrix 
B = np.zeros((ndofs, conn.shape[0])) 
lengths = np.zeros(num_elems)
for e in range(len(conn)): 
    n1, n2 = conn[e, :]
    x1, y1 = nodes[n1, :]
    x2, y2 = nodes[n2, :]
    vec = np.array([x2 - x1, y2 - y1])
    L = np.linalg.norm(vec)
    lengths[e] = L
    c = vec[0] / L
    s = vec[1] / L
    B[n1*2, e] = -c
    B[n1*2+1, e] = -s
    B[n2*2, e] = c
    B[n2*2+1, e] = s

# get the mid point at the free end (right edge, mid height)
mid_point_tag = tag_mapping[-1, (ely + 1)//2]
fs = np.zeros(ndofs)
fs[mid_point_tag*2+1] = -1000.0  # downward force

# define fixed and free dofs
fixed_state = np.zeros(ndofs, dtype=bool)
# fix left edge
for j in [0, ely] : # range(ely+1):
    ntag = tag_mapping[0, j]
    fixed_state[ntag*2] = True
    fixed_state[ntag*2+1] = True

free_state = ~fixed_state

B_reduced = B[free_state, :]
fs_reduced = fs[free_state]

print(f"Number of nodes: {num_nodes}")
print(f"Number of elements: {num_elems}")
print(f"Number of free DOFs: {np.sum(free_state)}")

# ========== Setup Linear Programming Problem ==========
# Decision variables: x = [s+, s-] where s+ and s- are tension and compression stresses
# Objective: min (s+/sigma_t + s-/sigma_c)^T * l
# Constraint: B^T (s+ - s-) = f
# Bounds: s+, s- >= 0

# Objective function coefficients
# C = [l/sigma_t, l/sigma_c]
C = np.concatenate([
    lengths / sigma_t,  # coefficients for s+
    lengths / sigma_c   # coefficients for s-
])

# Equality constraints: B (s+ - s-) = f
# A_eq * x = b_eq where x = [s+, s-]
A_eq = np.hstack([B_reduced, -B_reduced])
b_eq = fs_reduced

# Bounds: all variables >= 0
bounds = [(0, None) for _ in range(2 * num_elems)]

print("\n========== Solving LP Problem ==========")
print(f"Objective vector size: {C.shape}")
print(f"Equality constraints: {A_eq.shape}")
print(f"Number of variables: {2 * num_elems}")

# Solve using scipy.optimize.linprog
result = linprog(C, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs', options={'disp': True})

if result.success:
    print("\n========== Optimization Successful ==========")
    
    # Extract solutions
    s_plus = result.x[0:num_elems]           # tension stresses
    s_minus = result.x[num_elems:2*num_elems]  # compression stresses
    
    # Calculate forces: n = s (since s = n when we normalize)
    n_plus = s_plus
    n_minus = s_minus
    n_total = n_plus - n_minus
    
    # Calculate areas: a = s/sigma or a = n/sigma
    a_plus = s_plus / sigma_t
    a_minus = s_minus / sigma_c
    a_total = a_plus + a_minus
    
    # Calculate total volume
    volume = np.dot(a_total, lengths)
    
    print(f"Optimal volume: {volume:.6e} m^3")
    print(f"Objective function value: {result.fun:.6e}")
    
    # Filter out members with negligible area
    area_threshold = 1e-10
    active_members = a_total > area_threshold
    num_active = np.sum(active_members)
    
    print(f"\nNumber of active members: {num_active} / {num_elems}")
    print(f"Maximum area: {np.max(a_total):.6e} m^2")
    print(f"Maximum force (tension): {np.max(n_plus):.2f} N")
    print(f"Maximum force (compression): {np.max(n_minus):.2f} N")
    
    # Check actual stresses for active members
    actual_stress_tension = np.zeros(num_elems)
    actual_stress_compression = np.zeros(num_elems)
    
    for i in range(num_elems):
        if a_plus[i] > area_threshold:
            actual_stress_tension[i] = n_plus[i] / a_plus[i]
        if a_minus[i] > area_threshold:
            actual_stress_compression[i] = n_minus[i] / a_minus[i]
    
    print(f"\nMaximum tensile stress: {np.max(actual_stress_tension)/1e6:.2f} MPa (limit: {sigma_t/1e6:.2f} MPa)")
    print(f"Maximum compressive stress: {np.max(actual_stress_compression)/1e6:.2f} MPa (limit: {sigma_c/1e6:.2f} MPa)")
    
    # Verify equilibrium
    residual = B_reduced @ n_total - fs_reduced
    print(f"\nEquilibrium residual (max): {np.max(np.abs(residual)):.6e}")
    
    # Save results for visualization
    np.savez('ground_structure_result.npz',
             nodes=nodes,
             conn=conn,
             areas=a_total,
             forces=n_total,
             active_members=active_members,
             volume=volume,
             s_plus=s_plus,
             s_minus=s_minus)
    
    print("\nResults saved to 'ground_structure_result.npz'")
    
    # Print statistics about member types
    tension_only = (a_plus > area_threshold) & (a_minus <= area_threshold)
    compression_only = (a_minus > area_threshold) & (a_plus <= area_threshold)
    both = (a_plus > area_threshold) & (a_minus > area_threshold)
    
    print(f"\nMember statistics:")
    print(f"  Tension-only members: {np.sum(tension_only)}")
    print(f"  Compression-only members: {np.sum(compression_only)}")
    print(f"  Both tension and compression: {np.sum(both)}")
    
    # Simple visualization of active members
    plt.figure(figsize=(8, 3))
    max_area = np.max(a_total) if np.max(a_total) > 0 else 1.0
    for i, (n1, n2) in enumerate(conn):
        if not active_members[i]:
            continue
        x_vals = nodes[[n1, n2], 0]
        y_vals = nodes[[n1, n2], 1]
        color = 'r' if n_total[i] < 0 else 'b'
        width = 0.5 + 4.5 * (a_total[i] / max_area)
        plt.plot(x_vals, y_vals, color=color, linewidth=width, alpha=0.8)
        
    plt.scatter(nodes[:, 0], nodes[:, 1], s=5, c='k', alpha=0.3)
    plt.gca().set_aspect('equal')
    plt.title('Ground Structure Result (blue tension, red compression)')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.tight_layout()
    plt.savefig('ground_structure_result.png', dpi=300)
    print("\nVisualization saved to 'ground_structure_result_top_btm.png'")
    
else:
    print("\n========== Optimization Failed ==========")
    print(f"Status: {result.message}")
