
import numpy as np

# -----------------------------
# Smoothstep (degree 3)
# -----------------------------
def smoothstep1(t):
    t = np.clip(t, 0.0, 1.0)
    return t

def smoothstep3(t):
    t = np.clip(t, 0.0, 1.0)
    return 3*t**2 - 2*t**3


def blend_sdf(sdf1, sdf2, t, order=3):
    """Blend two signed distance functions (SDFs) using a smooth minimum.
    
    both satisfy for the 
    
    Args:
        sdf1: A callable representing the first SDF.
        sdf2: A callable representing the second SDF.
        t : transition  proportion between the two SDFs.
        order: The order of the smooth minimum. Higher values yield sharper transitions.
            1: linear connection 
            3: tangent connection
        
    Returns:
        A callable representing the blended SDF.
    """
    if order == 1:
        s = smoothstep1(t)
    elif order == 3:
       s = smoothstep3(t)
    else:
        raise ValueError("Unsupported order for smoothstep, use 1 or 3.")
    return (1.0 - s) * sdf1 + s * sdf2 
    
def min_blend_diameter(sdf1, sdf2):
    """
    Compute the minimum diameter while blending the two SDFs.
    """
    return np.min(np.maximum(sdf1, sdf2))


def level_set_evolution_blend(sdf, target_sdf, t):
    """
    Evolve the level set of sdf towards target_sdf using blending.
    """
    
    return sdf 



    
