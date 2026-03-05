import numpy as np 
import matplotlib
matplotlib.use("TkAgg")  # ensure the window appears 

from cellgen.top.ground_structure import create_connection_level, create_ground_structure
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def test_2d():
    level = 3
    colors = ['b', 'g', 'r']

    arr = create_connection_level(level, delta_theta=2, dim=2)

    fig, ax = plt.subplots(figsize=(10, 6))
    for conn in arr:
        x, y = conn
        lvl = max(abs(x), abs(y))
        ax.plot([0, x], [0, y], color=colors[lvl-1], linewidth=3)
        
    ax.set_aspect('equal', 'box')
    ax.grid(True)
    ax.axis('equal')
    plt.tight_layout()
    plt.show() 

def test_3d():    
    level = 4
    colors = ['b', 'g', 'r', 'c']

    arr = create_connection_level(level, delta_theta=10, dim=3)
    
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    for conn in arr:
        x, y, z = conn
        lvl = max(abs(x), abs(y), abs(z))
        ax.plot([0, x], [0, y], [0, z], color=colors[lvl-1], linewidth=2)
        
    ax.set_box_aspect([1,1,1])  # Equal aspect ratio
    plt.tight_layout()
    plt.show()
    
    
def test_2d_ground_structure(level = 2):
    """Test 2D ground structure generation with visualization."""
    elem = (5, 4)  # 5x4 grid
    
    # Create ground structure
    connections = create_ground_structure(elem, dim=2, level=level)
    
    print(f"2D Ground Structure:")
    print(f"Grid size: {elem}")
    print(f"Connection level: {level}")
    print(f"Number of connections: {connections.shape[0]}")
    
    # Check for duplicates
    unique_connections = np.unique(np.sort(connections, axis=1), axis=0)
    print(f"Unique connections: {unique_connections.shape[0]}")
    print(f"Duplicates found: {connections.shape[0] - unique_connections.shape[0]}")
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create node positions
    tag_mapping = np.arange(np.prod(elem)).reshape(elem)
    positions = {}
    for idx in np.ndindex(elem):
        tag = tag_mapping[idx]
        positions[tag] = np.array(idx)
    
    # Plot connections
    for i, j in connections:
        pos_i = positions[i]
        pos_j = positions[j]
        ax.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], 
                'b-', alpha=0.3, linewidth=1)
    
    # Plot nodes
    for tag, pos in positions.items():
        ax.plot(pos[0], pos[1], 'ro', markersize=10)
        ax.text(pos[0], pos[1], str(tag), ha='center', va='center', 
                fontsize=8, color='white', weight='bold')
    
    ax.set_aspect('equal', 'box')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f'2D Ground Structure (Level {level})')
    plt.tight_layout()
    plt.show()


def test_3d_ground_structure():
    """Test 3D ground structure generation with visualization."""
    elem = (3, 3, 3)  # 3x3x3 grid
    level = 2
    
    # Create ground structure
    connections = create_ground_structure(elem, dim=3, level=level)
    
    print(f"\n3D Ground Structure:")
    print(f"Grid size: {elem}")
    print(f"Connection level: {level}")
    print(f"Number of connections: {connections.shape[0]}")
    
    # Check for duplicates
    unique_connections = np.unique(np.sort(connections, axis=1), axis=0)
    print(f"Unique connections: {unique_connections.shape[0]}")
    print(f"Duplicates found: {connections.shape[0] - unique_connections.shape[0]}")
    
    # Visualize
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create node positions
    tag_mapping = np.arange(np.prod(elem)).reshape(elem)
    positions = {}
    for idx in np.ndindex(elem):
        tag = tag_mapping[idx]
        positions[tag] = np.array(idx)
    
    # Plot connections
    for i, j in connections:
        pos_i = positions[i]
        pos_j = positions[j]
        ax.plot([pos_i[0], pos_j[0]], 
                [pos_i[1], pos_j[1]], 
                [pos_i[2], pos_j[2]], 
                'b-', alpha=0.2, linewidth=1)
    
    # Plot nodes
    node_positions = np.array([positions[tag] for tag in sorted(positions.keys())])
    ax.scatter(node_positions[:, 0], 
               node_positions[:, 1], 
               node_positions[:, 2], 
               c='r', s=100, alpha=0.8)
    
    # Add labels
    for tag, pos in positions.items():
        ax.text(pos[0], pos[1], pos[2], str(tag), 
                fontsize=8, color='black', weight='bold')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'3D Ground Structure (Level {level})')
    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.show()


def test_custom_tag_mapping_2d():
    """Test 2D ground structure with custom tag mapping."""
    elem = (4, 4)
    level = 2
    
    # Create custom tag mapping (e.g., column-major order instead of row-major)
    custom_tags = np.arange(np.prod(elem)).reshape(elem[::-1]).T
    
    connections = create_ground_structure(elem, dim=2, level=level, 
                                         tag_mapping=custom_tags)
    
    print(f"\n2D Ground Structure with Custom Tag Mapping:")
    print(f"Custom tag mapping:\n{custom_tags}")
    print(f"Number of connections: {connections.shape[0]}")
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Create positions for both mappings
    default_tags = np.arange(np.prod(elem)).reshape(elem)
    
    for ax, tags, title in [(ax1, default_tags, 'Default Tag Mapping'),
                             (ax2, custom_tags, 'Custom Tag Mapping')]:
        positions = {}
        for idx in np.ndindex(elem):
            tag = tags[idx]
            positions[tag] = np.array(idx)
        
        # Plot connections (only for custom on right plot)
        if ax == ax2:
            for i, j in connections:
                pos_i = positions[i]
                pos_j = positions[j]
                ax.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], 
                       'b-', alpha=0.3, linewidth=1)
        
        # Plot nodes with labels
        for idx in np.ndindex(elem):
            tag = tags[idx]
            ax.plot(idx[0], idx[1], 'ro', markersize=15)
            ax.text(idx[0], idx[1], str(tag), ha='center', va='center',
                   fontsize=10, color='white', weight='bold')
        
        ax.set_aspect('equal', 'box')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title)
    
    plt.tight_layout()
    plt.show()


def test_duplication_check():
    """Comprehensive duplication check for various configurations."""
    print("\n" + "="*50)
    print("DUPLICATION CHECK")
    print("="*50)
    
    test_configs = [
        ((5, 5), 2, 2),      # 2D, level 2
        ((4, 4), 2, 3),      # 2D, level 3
        ((3, 3, 3), 3, 2),   # 3D, level 2
        ((4, 4, 4), 3, 1),   # 3D, level 1
    ]
    
    for elem, dim, level in test_configs:
        connections = create_ground_structure(elem, dim=dim, level=level)
        
        # Check for exact duplicates
        unique_exact = len(np.unique(connections, axis=0))
        
        # Check for bidirectional duplicates (i,j) and (j,i)
        sorted_connections = np.sort(connections, axis=1)
        unique_bidirectional = len(np.unique(sorted_connections, axis=0))
        
        duplicates_exact = connections.shape[0] - unique_exact
        duplicates_bidirectional = connections.shape[0] - unique_bidirectional
        
        print(f"\nConfig: elem={elem}, dim={dim}, level={level}")
        print(f"  Total connections: {connections.shape[0]}")
        print(f"  Exact duplicates: {duplicates_exact}")
        print(f"  Bidirectional duplicates: {duplicates_bidirectional}")
        
        if duplicates_exact > 0 or duplicates_bidirectional > 0:
            print(f"  ⚠️  WARNING: Duplicates detected!")
            # Show some examples
            if duplicates_bidirectional > 0:
                dup_mask = np.zeros(len(sorted_connections), dtype=bool)
                _, indices = np.unique(sorted_connections, axis=0, return_index=True)
                dup_mask[indices] = True
                dup_indices = np.where(~dup_mask)[0][:5]  # Show first 5
                print(f"  Example duplicates:")
                for idx in dup_indices:
                    print(f"    {connections[idx]}")
        else:
            print(f"  ✓ No duplicates found!")


def test_connection_symmetry():
    """Test if connections are symmetric (if (i,j) exists, does (j,i) exist?)."""
    print("\n" + "="*50)
    print("CONNECTION SYMMETRY CHECK")
    print("="*50)
    
    elem = (4, 4)
    level = 2
    
    connections = create_ground_structure(elem, dim=2, level=level)
    
    # Create set of connections
    conn_set = set(map(tuple, connections))
    
    symmetric_count = 0
    asymmetric_count = 0
    
    for i, j in connections:
        if (j, i) in conn_set:
            symmetric_count += 1
        else:
            asymmetric_count += 1
    
    print(f"Total connections: {len(connections)}")
    print(f"Symmetric pairs (both directions exist): {symmetric_count}")
    print(f"Asymmetric (only one direction): {asymmetric_count}")
    
    if asymmetric_count > 0:
        print("\nNote: Asymmetric connections suggest directional structure")
    else:
        print("\nNote: All connections have reverse pairs (may indicate duplication)")

if __name__ == "__main__":
    test_2d()
    test_3d()
    test_2d_ground_structure(level=3)
    test_3d_ground_structure()
    test_custom_tag_mapping_2d()
    test_duplication_check()
    test_connection_symmetry()
    