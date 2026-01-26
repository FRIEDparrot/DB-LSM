import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.patches as patches
from typing import Optional, Union, Tuple
from tqdm import tqdm
import seaborn as sns

# Set publication-quality defaults
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

class HomogenizationVisualizer:
    """
    Unified visualization toolkit for 2D and 3D homogenized elasticity tensors.
    
    Supports both planar (3×3 Voigt) and spatial (6×6 Voigt) elasticity tensors
    with dimension-aware plotting methods.
    """
    
    def __init__(self,
                 CH_voigt: Optional[np.ndarray] = None,
                 CH_tensor: Optional[np.ndarray] = None,
                 dim: int = 3,
                 cell_name: str = "cell"):
        """
        Initialize visualizer with homogenized elasticity tensor.

        Args:
            CH_voigt: Elasticity tensor in Voigt notation (3×3 for 2D, 6×6 for 3D)
            CH_tensor: Elasticity tensor in full notation (2×2×2×2 for 2D, 3×3×3×3 for 3D)
            dim: Problem dimension (2 or 3)
            cell_name: Name of the unit cell for plot titles
        """
        if dim not in [2, 3]:
            raise ValueError(f"Dimension must be 2 or 3, got {dim}")
        
        self.dim = dim
        self.cell_name = cell_name
        self.CH_voigt = CH_voigt
        self.CH_tensor = CH_tensor
        
        # Validate and convert tensors
        if CH_voigt is not None:
            expected_shape = (3, 3) if dim == 2 else (6, 6)
            if CH_voigt.shape != expected_shape:
                raise ValueError(f"Expected {expected_shape} Voigt matrix for {dim}D, got {CH_voigt.shape}")
            self._convert_voigt_to_tensor()
        elif CH_tensor is not None:
            expected_shape = (2, 2, 2, 2) if dim == 2 else (3, 3, 3, 3)
            if CH_tensor.shape != expected_shape:
                raise ValueError(f"Expected {expected_shape} tensor for {dim}D, got {CH_tensor.shape}")
            self._convert_tensor_to_voigt()
    
    def load_from_files(self, voigt_file: str = None, tensor_file: str = None):
        """Load elasticity tensor from saved files."""
        if voigt_file:
            self.CH_voigt = np.loadtxt(voigt_file)
            self._convert_voigt_to_tensor()
        elif tensor_file:
            self.CH_tensor = np.load(tensor_file)
            self._convert_tensor_to_voigt()
    
    def _convert_voigt_to_tensor(self):
        """Convert Voigt notation to full tensor notation (dimension-aware)."""
        if self.CH_voigt is None:
            return
        
        if self.dim == 2:
            # 2D: 3×3 Voigt → 2×2×2×2 tensor
            # Voigt order: [11, 22, 12] (plane stress/strain)
            self.CH_tensor = np.zeros((2, 2, 2, 2))
            
            # C1111
            self.CH_tensor[0, 0, 0, 0] = self.CH_voigt[0, 0]
            # C2222
            self.CH_tensor[1, 1, 1, 1] = self.CH_voigt[1, 1]
            # C1122 = C2211
            self.CH_tensor[0, 0, 1, 1] = self.CH_voigt[0, 1]
            self.CH_tensor[1, 1, 0, 0] = self.CH_voigt[1, 0]
            # C1212 (shear components)
            self.CH_tensor[0, 1, 0, 1] = self.CH_voigt[2, 2]
            self.CH_tensor[1, 0, 1, 0] = self.CH_voigt[2, 2]
            self.CH_tensor[0, 1, 1, 0] = self.CH_voigt[2, 2]
            self.CH_tensor[1, 0, 0, 1] = self.CH_voigt[2, 2]
            
        else:
            # 3D: 6×6 Voigt → 3×3×3×3 tensor
            self.CH_tensor = np.zeros((3, 3, 3, 3))
            voigt_map = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
            
            for i in range(6):
                for j in range(6):
                    a, b = voigt_map[i]
                    c, d = voigt_map[j]
                    
                    self.CH_tensor[a, b, c, d] = self.CH_voigt[i, j]
                    if a != b:
                        self.CH_tensor[b, a, c, d] = self.CH_voigt[i, j]
                    if c != d:
                        self.CH_tensor[a, b, d, c] = self.CH_voigt[i, j]
                    if a != b and c != d:
                        self.CH_tensor[b, a, d, c] = self.CH_voigt[i, j]
    
    def _convert_tensor_to_voigt(self):
        """Convert tensor notation to Voigt notation (dimension-aware)."""
        if self.CH_tensor is None:
            return
        
        if self.dim == 2:
            self.CH_voigt = np.zeros((3, 3))
            self.CH_voigt[0, 0] = self.CH_tensor[0, 0, 0, 0]  # C1111
            self.CH_voigt[1, 1] = self.CH_tensor[1, 1, 1, 1]  # C2222
            self.CH_voigt[0, 1] = self.CH_tensor[0, 0, 1, 1]  # C1122
            self.CH_voigt[1, 0] = self.CH_tensor[1, 1, 0, 0]  # C2211
            self.CH_voigt[2, 2] = self.CH_tensor[0, 1, 0, 1]  # C1212
            # Cross terms (usually zero for standard formulations)
            self.CH_voigt[0, 2] = self.CH_tensor[0, 0, 0, 1]
            self.CH_voigt[2, 0] = self.CH_tensor[0, 1, 0, 0]
            self.CH_voigt[1, 2] = self.CH_tensor[1, 1, 0, 1]
            self.CH_voigt[2, 1] = self.CH_tensor[0, 1, 1, 1]
        else:
            self.CH_voigt = np.zeros((6, 6))
            voigt_map = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
            
            for i in range(6):
                for j in range(6):
                    a, b = voigt_map[i]
                    c, d = voigt_map[j]
                    self.CH_voigt[i, j] = self.CH_tensor[a, b, c, d]

    @staticmethod
    def _transform_tensor_3d(tensor: np.ndarray, rotation_matrix: np.ndarray) -> np.ndarray:
        """Transform 4th-order 3D tensor using rotation matrix."""
        R = rotation_matrix
        transformed = np.zeros((3, 3, 3, 3))
        
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        for p in range(3):
                            for q in range(3):
                                for r in range(3):
                                    for s in range(3):
                                        transformed[i, j, k, l] += (R[i, p] * R[j, q] * 
                                                                   R[k, r] * R[l, s] * 
                                                                   tensor[p, q, r, s])
        return transformed
    
    @staticmethod
    def _transform_tensor_2d(tensor: np.ndarray, angle: float) -> np.ndarray:
        """Transform 4th-order 2D tensor by rotation angle (in radians)."""
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        
        transformed = np.zeros((2, 2, 2, 2))
        
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        for p in range(2):
                            for q in range(2):
                                for r in range(2):
                                    for s_idx in range(2):
                                        transformed[i, j, k, l] += (R[i, p] * R[j, q] * 
                                                                   R[k, r] * R[l, s_idx] * 
                                                                   tensor[p, q, r, s_idx])
        return transformed
    
    def _get_young_modulus_direction_2d(self, angle: float) -> float:
        """
        Calculate Young's modulus in a 2D direction.
        
        Args:
            angle: Direction angle in radians (0 = x-axis)
            
        Returns:
            Young's modulus in that direction
        """
        # Rotate tensor
        C_rot = self._transform_tensor_2d(self.CH_tensor, angle)
        
        # Convert to Voigt
        C_voigt_rot = np.zeros((3, 3))
        C_voigt_rot[0, 0] = C_rot[0, 0, 0, 0]
        C_voigt_rot[1, 1] = C_rot[1, 1, 1, 1]
        C_voigt_rot[0, 1] = C_rot[0, 0, 1, 1]
        C_voigt_rot[1, 0] = C_rot[1, 1, 0, 0]
        C_voigt_rot[2, 2] = C_rot[0, 1, 0, 1]
        
        # Calculate Young's modulus E in the rotated system
        try:
            S_rot = np.linalg.inv(C_voigt_rot)
            E = 1 / S_rot[0, 0]
            return E
        except np.linalg.LinAlgError:
            return 0.0
    
    def _get_young_modulus_direction_3d(self, direction: np.ndarray) -> float:
        """Calculate Young's modulus in a 3D direction (unit vector)."""
        n = direction / np.linalg.norm(direction)
        
        # Create rotation matrix to align x-axis with direction
        if np.allclose(n, [1, 0, 0]):
            R = np.eye(3)
        elif np.allclose(n, [-1, 0, 0]):
            R = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        else:
            v = np.cross([1, 0, 0], n)
            s = np.linalg.norm(v)
            c = np.dot([1, 0, 0], n)
            
            if s != 0:
                vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
            else:
                R = np.eye(3)
        
        # Transform tensor
        C_rot = self._transform_tensor_3d(self.CH_tensor, R)
        
        # Convert to Voigt
        C_voigt_rot = np.zeros((6, 6))
        voigt_map = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
        
        for i in range(6):
            for j in range(6):
                a, b = voigt_map[i]
                c, d = voigt_map[j]
                C_voigt_rot[i, j] = C_rot[a, b, c, d]
        
        try:
            S_rot = np.linalg.inv(C_voigt_rot)
            E = 1 / S_rot[0, 0]
            return E
        except np.linalg.LinAlgError:
            return 0.0
    
    def plot_voigt_matrix(self, title: str = None, 
                         figsize: Tuple[float, float] = None, 
                         save_path: str = None,
                         cmap: str = 'RdYlBu_r'):
        """
        Plot the Voigt elasticity matrix as a publication-quality heatmap.
        
        Args:
            title: Custom plot title
            figsize: Figure size (auto-sized if None)
            save_path: Path to save figure
            cmap: Colormap name
        """
        if self.CH_voigt is None:
            raise ValueError("No Voigt tensor available for plotting")
        
        # Auto-size figure
        if figsize is None:
            figsize = (8, 6) if self.dim == 2 else (10, 8)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create heatmap with seaborn for better aesthetics
        mask = np.abs(self.CH_voigt) < 1e-10  # Mask near-zero values
        
        sns.heatmap(self.CH_voigt, 
                   annot=True, 
                   fmt='.2e', 
                   cmap=cmap,
                   cbar_kws={'label': 'Stiffness Coefficient (Pa)'},
                   linewidths=0.5,
                   linecolor='gray',
                   square=True,
                   ax=ax,
                   mask=None,
                   vmin=None,
                   vmax=None)
        
        # Set labels
        if self.dim == 2:
            labels = ['11', '22', '12']
            default_title = '2D Homogenized Stiffness Matrix'
        else:
            labels = ['11', '22', '33', '12', '23', '13']
            default_title = '3D Homogenized Stiffness Matrix'
        
        ax.set_xticklabels(labels, rotation=0)
        ax.set_yticklabels(labels, rotation=0)
        ax.set_xlabel('Column Index (Voigt Notation)', fontweight='bold')
        ax.set_ylabel('Row Index (Voigt Notation)', fontweight='bold')
        
        plot_title = title if title else default_title
        ax.set_title(f'{plot_title}\n[{self.cell_name}]', fontweight='bold', pad=15)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_engineering_constants_comparison(self, 
                                            reference_E: float = None, 
                                            reference_nu: float = None,
                                            reference_G: float = None,
                                            figsize: Tuple[float, float] = None, 
                                            save_path: str = None):
        """
        Plot engineering constants comparison (dimension-aware).
        
        Args:
            reference_E: Reference Young's modulus for comparison
            reference_nu: Reference Poisson's ratio for comparison
            reference_G: Reference shear modulus for comparison
            figsize: Figure size
            save_path: Path to save figure
        """
        if self.CH_voigt is None:
            raise ValueError("No tensor available for analysis")
        
        # Calculate compliance matrix
        S = np.linalg.inv(self.CH_voigt)
        
        if self.dim == 2:
            self._plot_engineering_constants_2d(S, reference_E, reference_nu, reference_G, figsize, save_path)
        else:
            self._plot_engineering_constants_3d(S, reference_E, reference_nu, reference_G, figsize, save_path)
    
    def _plot_engineering_constants_2d(self, S, reference_E, reference_nu, reference_G, figsize, save_path):
        """Plot 2D engineering constants."""
        # Extract constants
        E1 = 1 / S[0, 0]
        E2 = 1 / S[1, 1]
        G12 = 1 / S[2, 2]
        nu12 = -S[0, 1] * E1
        nu21 = -S[1, 0] * E2
        
        if figsize is None:
            figsize = (14, 5)
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 1. Young's moduli
        E_values = [E1, E2]
        E_labels = ['E₁', 'E₂']
        colors_E = ['#e74c3c', '#3498db']
        
        bars1 = axes[0].bar(E_labels, E_values, color=colors_E, alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_E:
            axes[0].axhline(y=reference_E, color='black', linestyle='--', linewidth=2,
                           label=f'Reference: {reference_E:.2e} Pa')
            axes[0].legend()
        
        axes[0].set_ylabel('Young\'s Modulus (Pa)', fontweight='bold')
        axes[0].set_title('Young\'s Moduli', fontweight='bold')
        axes[0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        axes[0].grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars1, E_values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, height * 1.02, 
                        f'{value:.2e}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Shear modulus
        bars2 = axes[1].bar(['G₁₂'], [G12], color='#9b59b6', alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_G:
            axes[1].axhline(y=reference_G, color='black', linestyle='--', linewidth=2,
                           label=f'Reference: {reference_G:.2e} Pa')
            axes[1].legend()
        
        axes[1].set_ylabel('Shear Modulus (Pa)', fontweight='bold')
        axes[1].set_title('Shear Modulus', fontweight='bold')
        axes[1].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        axes[1].grid(axis='y', alpha=0.3, linestyle='--')
        
        axes[1].text(0, G12 * 1.02, f'{G12:.2e}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Poisson's ratios
        nu_values = [nu12, nu21]
        nu_labels = ['ν₁₂', 'ν₂₁']
        colors_nu = ['#f39c12', '#1abc9c']
        
        bars3 = axes[2].bar(nu_labels, nu_values, color=colors_nu, alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_nu:
            axes[2].axhline(y=reference_nu, color='black', linestyle='--', linewidth=2,
                           label=f'Reference: {reference_nu:.3f}')
            axes[2].legend()
        
        axes[2].set_ylabel('Poisson\'s Ratio', fontweight='bold')
        axes[2].set_title('Poisson\'s Ratios', fontweight='bold')
        axes[2].grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars3, nu_values):
            height = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width()/2, height + 0.01 if height > 0 else height - 0.03,
                        f'{value:.4f}',
                        ha='center', va='bottom' if height > 0 else 'top', 
                        fontsize=9, fontweight='bold')
        
        fig.suptitle(f'2D Engineering Constants [{self.cell_name}]', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _plot_engineering_constants_3d(self, S, reference_E, reference_nu, reference_G, figsize, save_path):
        """Plot 3D engineering constants (original implementation)."""
        E1, E2, E3 = 1/S[0,0], 1/S[1,1], 1/S[2,2]
        G12, G23, G13 = 1/S[3,3], 1/S[4,4], 1/S[5,5]
        nu12, nu23, nu13 = -S[0,1]*E1, -S[1,2]*E2, -S[0,2]*E1
        
        if figsize is None:
            figsize = (15, 10)
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0])
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Young's moduli
        E_values = [E1, E2, E3]
        E_labels = ['E₁', 'E₂', 'E₃']
        colors_E = ['#e74c3c', '#2ecc71', '#3498db']
        
        bars1 = ax1.bar(E_labels, E_values, color=colors_E, alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_E:
            ax1.axhline(y=reference_E, color='black', linestyle='--', linewidth=2,
                       label=f'Reference: {reference_E:.2e} Pa')
            ax1.legend()
        ax1.set_ylabel('Young\'s Modulus (Pa)', fontweight='bold')
        ax1.set_title('Young\'s Moduli', fontweight='bold')
        ax1.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars1, E_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, height * 1.02,
                    f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Shear moduli
        G_values = [G12, G23, G13]
        G_labels = ['G₁₂', 'G₂₃', 'G₁₃']
        colors_G = ['#f39c12', '#9b59b6', '#e67e22']
        
        bars2 = ax2.bar(G_labels, G_values, color=colors_G, alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_G:
            ax2.axhline(y=reference_G, color='black', linestyle='--', linewidth=2,
                       label=f'Reference: {reference_G:.2e} Pa')
            ax2.legend()
        ax2.set_ylabel('Shear Modulus (Pa)', fontweight='bold')
        ax2.set_title('Shear Moduli', fontweight='bold')
        ax2.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars2, G_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, height * 1.02,
                    f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Poisson's ratios
        nu_values = [nu12, nu23, nu13]
        nu_labels = ['ν₁₂', 'ν₂₃', 'ν₁₃']
        colors_nu = ['#1abc9c', '#34495e', '#16a085']
        
        bars3 = ax3.bar(nu_labels, nu_values, color=colors_nu, alpha=0.8, edgecolor='black', linewidth=1.2)
        if reference_nu:
            ax3.axhline(y=reference_nu, color='black', linestyle='--', linewidth=2,
                       label=f'Reference: {reference_nu:.3f}')
            ax3.legend()
        ax3.set_ylabel('Poisson\'s Ratio', fontweight='bold')
        ax3.set_title('Poisson\'s Ratios', fontweight='bold')
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars3, nu_values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2, height + 0.01 if height > 0 else height - 0.03,
                    f'{value:.4f}', ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=9, fontweight='bold')
        
        # Summary table
        ax4.axis('off')
        table_data = [
            ['Property', 'Value', 'Unit'],
            ['E₁', f'{E1:.3e}', 'Pa'],
            ['E₂', f'{E2:.3e}', 'Pa'],
            ['E₃', f'{E3:.3e}', 'Pa'],
            ['G₁₂', f'{G12:.3e}', 'Pa'],
            ['G₂₃', f'{G23:.3e}', 'Pa'],
            ['G₁₃', f'{G13:.3e}', 'Pa'],
            ['ν₁₂', f'{nu12:.4f}', '-'],
            ['ν₂₃', f'{nu23:.4f}', '-'],
            ['ν₁₃', f'{nu13:.4f}', '-']
        ]
        
        table = ax4.table(cellText=table_data, cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.8)
        
        for i in range(3):
            table[(0, i)].set_facecolor('#34495e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(table_data)):
            for j in range(3):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#ecf0f1')
        
        fig.suptitle(f'3D Engineering Constants [{self.cell_name}]',
                    fontsize=16, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_directional_young_modulus(self, 
                                      plane: str = '3d',
                                      resolution: int = 100,
                                      figsize: Tuple[float, float] = None,
                                      save_path: str = None,
                                      style: str = 'polar'):
        """
        Plot directional Young's modulus (dimension-aware).
        
        Args:
            plane: For 3D: 'xy', 'xz', 'yz', or '3d' for full 3D plot
            resolution: Angular/spatial resolution
            figsize: Figure size
            save_path: Path to save figure
            style: For 2D: 'polar' or 'cartesian'
        """
        if self.dim == 2:
            # For 2D materials, there's only one plane
            self._plot_directional_young_modulus_2d(resolution, figsize, save_path, style)
        else:
            if plane == '3d':
                self.plot_directional_young_modulus_3d(resolution, figsize, save_path)
            else:
                self.plot_directional_young_modulus_2d(
                    plane=plane, 
                    resolution=resolution, 
                    figsize=figsize, 
                    save_path=save_path
                )
    
    def plot_directional_young_modulus_2d(self, 
                                     plane: str = 'xy',
                                     resolution: int = 100,
                                     figsize: Tuple[float, float] = None,
                                     save_path: str = None):
        """
        Create 2D polar plot of directional Young's modulus in a specific plane.
        FOR 3D MATERIALS ONLY (dim=3) - shows a 2D slice.
        
        Args:
            plane: Plane to plot ('xy', 'xz', or 'yz')
            resolution: Angular resolution for the plot
            figsize: Figure size
            save_path: Path to save figure
        """
        if self.dim != 3:
            raise ValueError("This method is for 3D materials only. Use plot_directional_young_modulus() for 2D.")
        
        if self.CH_tensor is None:
            raise ValueError("No tensor available for directional analysis")
        
        angles = np.linspace(0, 2*np.pi, resolution)
        E_values = np.zeros(resolution)
        
        print(f"Computing directional Young's modulus in {plane.upper()} plane...")
        
        for i, angle in enumerate(tqdm(angles, desc=f"E(θ) in {plane}", ncols=80, colour='green')):
            if plane.lower() == 'xy':
                direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            elif plane.lower() == 'xz':
                direction = np.array([np.cos(angle), 0.0, np.sin(angle)])
            elif plane.lower() == 'yz':
                direction = np.array([0.0, np.cos(angle), np.sin(angle)])
            else:
                raise ValueError("Plane must be 'xy', 'xz', or 'yz'")
            
            E_values[i] = self._get_young_modulus_direction_3d(direction)
        
        # Create polar plot
        if figsize is None:
            figsize = (10, 8)
            
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))
        
        norm = Normalize(vmin=E_values.min(), vmax=E_values.max())
        colors = plt.cm.viridis(norm(E_values))
        
        # Gradient line
        for i in range(len(angles)-1):
            ax.plot(angles[i:i+2], E_values[i:i+2],
                color=colors[i], linewidth=2.5, alpha=0.9)
        
        ax.fill(angles, E_values, alpha=0.25, color='lightgreen')
        
        # Reference circle
        E_mean = E_values.mean()
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax.plot(theta_circle, np.full_like(theta_circle, E_mean),
            'k--', linewidth=1.5, alpha=0.6, label=f'Mean: {E_mean:.2e} Pa')
        
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.set_title(f'Directional Young\'s Modulus in {plane.upper()} Plane\n[{self.cell_name}]',
                    fontsize=14, fontweight='bold', pad=20)
        
        sm = ScalarMappable(norm=norm, cmap='viridis')
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Young\'s Modulus (Pa)', rotation=270, labelpad=20, fontweight='bold')
        
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        
        # Statistics
        stats_text = (f'Max: {E_values.max():.2e} Pa\n'
                    f'Min: {E_values.min():.2e} Pa\n'
                    f'Ratio: {E_values.max()/E_values.min():.2f}')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'),
                verticalalignment='top', fontsize=9, family='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Print statistics
        print(f"\n{'='*60}")
        print(f"Directional Young's Modulus in {plane.upper()} Plane [{self.cell_name}]")
        print(f"{'='*60}")
        print(f"  Maximum:          {E_values.max():.4e} Pa")
        print(f"  Minimum:          {E_values.min():.4e} Pa")
        print(f"  Average:          {E_values.mean():.4e} Pa")
        print(f"  Anisotropy Ratio: {E_values.max()/E_values.min():.3f}")
        print(f"{'='*60}\n")
        
        return angles, E_values
    def _plot_directional_young_modulus_2d(self, resolution: int, figsize, save_path, style='polar'):
        """
        Create publication-quality 2D plot of directional Young's modulus.
        
        Supports both polar and Cartesian representations.
        """
        if self.CH_tensor is None:
            raise ValueError("No tensor available for directional analysis")
        
        print("Computing 2D directional Young's modulus...")
        
        # Compute directional Young's modulus
        angles = np.linspace(0, 2*np.pi, resolution )
        E_values = np.zeros(resolution)
        
        for i, angle in enumerate(tqdm(angles, desc="Computing E(θ)", ncols=80, colour='cyan')):
            E_values[i] = self._get_young_modulus_direction_2d(angle)
        
        if style == 'polar':
            self._plot_2d_polar(angles, E_values, figsize, save_path)
        else:
            self._plot_2d_cartesian(angles, E_values, figsize, save_path)
        
        # Print statistics
        print(f"\n{'='*60}")
        print(f"2D Directional Young's Modulus Statistics [{self.cell_name}]")
        print(f"{'='*60}")
        print(f"  Maximum:         {E_values.max():.4e} Pa")
        print(f"  Minimum:         {E_values.min():.4e} Pa")
        print(f"  Average:         {E_values.mean():.4e} Pa")
        print(f"  Anisotropy Ratio: {E_values.max()/E_values.min():.3f}")
        print(f"{'='*60}\n")
    
    def _plot_2d_polar(self, angles, E_values, figsize, save_path):
        """Create polar plot of 2D directional Young's modulus."""
        if figsize is None:
            figsize = (10, 10)
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='polar')
        
        # Normalize for color mapping
        norm = Normalize(vmin=E_values.min(), vmax=E_values.max())
        colors = plt.cm.plasma(norm(E_values))
        
        # Plot filled area with gradient
        ax.fill(angles, E_values, alpha=0.3, color='lightblue', label='E(θ) envelope')
        
        # Plot line with color gradient
        for i in range(len(angles)-1):
            ax.plot(angles[i:i+2], E_values[i:i+2], 
                   color=colors[i], linewidth=2.5, alpha=0.8)
        
        # Add reference circle (isotropic case - mean value)
        E_mean = E_values.mean()
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax.plot(theta_circle, np.full_like(theta_circle, E_mean), 
               'k--', linewidth=1.5, alpha=0.5, label=f'Isotropic (mean): {E_mean:.2e} Pa')
        
        # Styling
        ax.set_theta_zero_location('E')  # 0° at East (x-axis)
        ax.set_theta_direction(1)  # Counter-clockwise
        ax.set_title(f'Directional Young\'s Modulus (2D)\n[{self.cell_name}]',
                    fontsize=14, fontweight='bold', pad=20)
        
        # Add colorbar
        sm = ScalarMappable(norm=norm, cmap='plasma')
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Young\'s Modulus (Pa)', rotation=270, labelpad=20, fontweight='bold')
        
        # Add grid
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # Add cardinal directions
        ax.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
        ax.set_xticklabels(['0°\n(x-axis)', '45°', '90°\n(y-axis)', '135°', 
                           '180°', '225°', '270°', '315°'], fontsize=9)
        
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _plot_2d_cartesian(self, angles, E_values, figsize, save_path):
        """Create Cartesian plot showing directional dependency."""
        if figsize is None:
            figsize = (12, 5)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Left: Angular plot
        angles_deg = np.degrees(angles)
        ax1.plot(angles_deg, E_values, linewidth=2.5, color='#3498db', label='E(θ)')
        ax1.fill_between(angles_deg, E_values, alpha=0.3, color='lightblue')
        ax1.axhline(E_values.mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f'Mean: {E_values.mean():.2e} Pa')
        ax1.axhline(E_values.max(), color='green', linestyle=':', linewidth=1,
                   label=f'Max: {E_values.max():.2e} Pa')
        ax1.axhline(E_values.min(), color='orange', linestyle=':', linewidth=1,
                   label=f'Min: {E_values.min():.2e} Pa')
        
        ax1.set_xlabel('Angle θ (degrees)', fontweight='bold')
        ax1.set_ylabel('Young\'s Modulus (Pa)', fontweight='bold')
        ax1.set_title('Directional Young\'s Modulus', fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=9)
        ax1.set_xlim(0, 360)
        
        # Right: Spatial representation
        X = E_values * np.cos(angles)
        Y = E_values * np.sin(angles)
        
        # Create filled contour
        ax2.plot(X, Y, linewidth=2.5, color='#e74c3c')
        ax2.fill(X, Y, alpha=0.3, color='lightcoral')
        
        # Add coordinate axes
        ax2.axhline(0, color='black', linewidth=0.8, alpha=0.3)
        ax2.axvline(0, color='black', linewidth=0.8, alpha=0.3)
        
        # Add reference circle
        theta_circle = np.linspace(0, 2*np.pi, 100)
        E_mean = E_values.mean()
        ax2.plot(E_mean * np.cos(theta_circle), E_mean * np.sin(theta_circle),
                'k--', linewidth=1.5, alpha=0.5, label='Isotropic (mean)')
        
        ax2.set_xlabel('E·cos(θ)', fontweight='bold')
        ax2.set_ylabel('E·sin(θ)', fontweight='bold')
        ax2.set_title('Spatial Representation', fontweight='bold')
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=9)
        
        fig.suptitle(f'2D Young\'s Modulus Directional Analysis [{self.cell_name}]',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
    
    def plot_directional_young_modulus_3d(self, resolution: int = 100,
                                         figsize: Tuple[float, float] = (14, 11),
                                         save_path: str = None,
                                         show_axes: bool = True,
                                         elevation_view: int = 20,
                                         azimuth_view: int = 45):
        """
        Create publication-quality 3D surface plot of directional Young's modulus.
        
        Args:
            resolution: Angular resolution (higher = smoother but slower)
            figsize: Figure size
            save_path: Path to save figure
            show_axes: Whether to show coordinate axes
            elevation_view: Initial elevation angle for 3D view
            azimuth_view: Initial azimuth angle for 3D view
        """
        if self.dim != 3:
            raise ValueError("3D plotting requires 3D material tensor")
        
        if self.CH_tensor is None:
            raise ValueError("No tensor available for directional analysis")

        print("Computing 3D directional Young's modulus (this may take a moment)...")

        # Create angular grid
        azimuth = np.linspace(0, 2*np.pi, resolution)
        elevation = np.linspace(-np.pi/2, np.pi/2, resolution//2)
        AZ, EL = np.meshgrid(azimuth, elevation)

        E_values = np.zeros_like(AZ)

        total_points = AZ.size
        with tqdm(total=total_points, desc="Computing E(θ,φ)",
                  unit="pts", ncols=80, colour='magenta') as pbar:
            for i in range(AZ.shape[0]):
                for j in range(AZ.shape[1]):
                    x = np.cos(EL[i, j]) * np.cos(AZ[i, j])
                    y = np.cos(EL[i, j]) * np.sin(AZ[i, j])
                    z = np.sin(EL[i, j])
                    direction = np.array([x, y, z])
                    E_values[i, j] = self._get_young_modulus_direction_3d(direction)
                    pbar.update(1)

        # Convert to Cartesian for plotting
        X = E_values * np.cos(EL) * np.cos(AZ)
        Y = E_values * np.cos(EL) * np.sin(AZ)
        Z = E_values * np.sin(EL)

        # Create figure
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        # Normalize colors
        norm = Normalize(vmin=E_values.min(), vmax=E_values.max())
        colors = plt.cm.plasma(norm(E_values))

        # Plot surface
        surf = ax.plot_surface(X, Y, Z,
                              facecolors=colors,
                              rstride=1, cstride=1,
                              linewidth=0,
                              antialiased=True,
                              shade=True,
                              alpha=0.9)

        # Colorbar
        m = ScalarMappable(cmap='plasma', norm=norm)
        m.set_array(E_values)
        cbar = plt.colorbar(m, ax=ax, shrink=0.6, aspect=15, pad=0.08)
        cbar.set_label('Young\'s Modulus (Pa)', rotation=270, labelpad=25, fontweight='bold', fontsize=12)
        cbar.ax.tick_params(labelsize=10)

        # Labels
        ax.set_xlabel('X Direction', fontweight='bold', labelpad=10)
        ax.set_ylabel('Y Direction', fontweight='bold', labelpad=10)
        ax.set_zlabel('Z Direction', fontweight='bold', labelpad=10)
        
        ax.set_title(f'Directional Young\'s Modulus (3D)\n[{self.cell_name}]\n' +
                    f'Surface radius ∝ E',
                    fontsize=14, fontweight='bold', pad=25)

        # Equal aspect ratio
        max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
        mid_x = (X.max()+X.min()) * 0.5
        mid_y = (Y.max()+Y.min()) * 0.5
        mid_z = (Z.max()+Z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        # Set view angle
        ax.view_init(elev=elevation_view, azim=azimuth_view)

        # Grid
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add coordinate axes if requested
        if show_axes:
            axis_length = max_range * 0.8
            ax.quiver(0, 0, 0, axis_length, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=2, alpha=0.6)
            ax.quiver(0, 0, 0, 0, axis_length, 0, color='green', arrow_length_ratio=0.1, linewidth=2, alpha=0.6)
            ax.quiver(0, 0, 0, 0, 0, axis_length, color='blue', arrow_length_ratio=0.1, linewidth=2, alpha=0.6)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

        # Statistics
        print(f"\n{'='*60}")
        print(f"3D Directional Young's Modulus Statistics [{self.cell_name}]")
        print(f"{'='*60}")
        print(f"  Maximum:          {E_values.max():.4e} Pa")
        print(f"  Minimum:          {E_values.min():.4e} Pa")
        print(f"  Average:          {E_values.mean():.4e} Pa")
        print(f"  Anisotropy Ratio: {E_values.max()/E_values.min():.3f}")
        print(f"{'='*60}\n")
        
    def plot_anisotropy_analysis(self, figsize: Tuple[float, float] = None, 
                                save_path: str = None):
        """
        Create comprehensive anisotropy analysis (dimension-aware).
        """
        if self.CH_voigt is None:
            raise ValueError("No tensor available for analysis")
        
        if self.dim == 2:
            self._plot_anisotropy_2d(figsize, save_path)
        else:
            self._plot_anisotropy_3d(figsize, save_path)
    
    def _plot_anisotropy_2d(self, figsize, save_path):
        """2D anisotropy analysis."""
        if figsize is None:
            figsize = (14, 5)
        
        S = np.linalg.inv(self.CH_voigt)
        E1, E2 = 1/S[0,0], 1/S[1,1]
        G12 = 1/S[2,2]
        nu12, nu21 = -S[0,1]*E1, -S[1,0]*E2
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 1. Young's modulus comparison
        directions = ['E₁', 'E₂']
        E_values = [E1, E2]
        colors = ['#e74c3c', '#3498db']
        
        bars = axes[0].bar(directions, E_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[0].set_ylabel('Young\'s Modulus (Pa)', fontweight='bold')
        axes[0].set_title('Principal Young\'s Moduli', fontweight='bold')
        axes[0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        axes[0].grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars, E_values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, height * 1.02,
                        f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Anisotropy ratio
        ratio = E1/E2 if E2 > 0 else 0
        bars2 = axes[1].bar(['E₁/E₂'], [ratio], color='#9b59b6', alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[1].axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7,
                       label='Isotropic (ratio = 1)')
        axes[1].set_ylabel('Anisotropy Ratio', fontweight='bold')
        axes[1].set_title('Young\'s Modulus Anisotropy', fontweight='bold')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3, linestyle='--')
        
        axes[1].text(0, ratio * 1.05, f'{ratio:.3f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # 3. Material properties summary
        axes[2].axis('off')
        
        # Check symmetry
        is_isotropic = abs(E1 - E2) < 0.01 * E1
        is_orthotropic = abs(self.CH_voigt[0, 2]) < 1e-6 * self.CH_voigt[0, 0]
        
        symmetry_status = []
        if is_isotropic:
            symmetry_status.append("✓ Isotropic")
        else:
            symmetry_status.append("✗ Isotropic")
        
        if is_orthotropic:
            symmetry_status.append("✓ Orthotropic")
        else:
            symmetry_status.append("✗ Orthotropic")
        
        summary_text = (
            f"Material Symmetry Analysis\n"
            f"{'='*35}\n\n"
            f"{symmetry_status[0]}\n"
            f"{symmetry_status[1]}\n\n"
            f"Anisotropy Metrics:\n"
            f"{'-'*35}\n"
            f"  E₁/E₂ ratio:     {ratio:.3f}\n"
            f"  ν₁₂:            {nu12:.4f}\n"
            f"  ν₂₁:            {nu21:.4f}\n"
            f"  Reciprocity:    {abs(nu12/E1 - nu21/E2):.2e}\n"
            f"                  (should be ≈ 0)\n"
        )
        
        axes[2].text(0.1, 0.95, summary_text, transform=axes[2].transAxes,
                    fontsize=11, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.9, 
                             edgecolor='#34495e', linewidth=2))
        
        fig.suptitle(f'2D Anisotropy Analysis [{self.cell_name}]',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _plot_anisotropy_3d(self, figsize, save_path):
        """3D anisotropy analysis (original implementation enhanced)."""
        if figsize is None:
            figsize = (16, 6)
        
        S = np.linalg.inv(self.CH_voigt)
        E1, E2, E3 = 1/S[0,0], 1/S[1,1], 1/S[2,2]
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 1. Young's modulus comparison
        directions = ['E₁', 'E₂', 'E₃']
        E_values = [E1, E2, E3]
        colors = ['#e74c3c', '#2ecc71', '#3498db']
        
        bars = axes[0].bar(directions, E_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[0].set_ylabel('Young\'s Modulus (Pa)', fontweight='bold')
        axes[0].set_title('Principal Young\'s Moduli', fontweight='bold')
        axes[0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        axes[0].grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars, E_values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, height * 1.02,
                        f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Anisotropy ratios
        ratios = [
            E1/E2 if E2 > 0 else 0,
            E2/E3 if E3 > 0 else 0,
            E1/E3 if E3 > 0 else 0
        ]
        ratio_labels = ['E₁/E₂', 'E₂/E₃', 'E₁/E₃']
        colors_ratio = ['#f39c12', '#9b59b6', '#e67e22']
        
        bars2 = axes[1].bar(ratio_labels, ratios, color=colors_ratio, alpha=0.8, 
                        edgecolor='black', linewidth=1.5)
        axes[1].axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7,
                    label='Isotropic (ratio = 1)')
        axes[1].set_ylabel('Anisotropy Ratio', fontweight='bold')
        axes[1].set_title('Young\'s Modulus Anisotropy Ratios', fontweight='bold')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar, value in zip(bars2, ratios):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2, height + 0.05,
                        f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Material symmetry analysis
        symmetries = self._analyze_material_symmetry()
        
        axes[2].axis('off')
        symmetry_text = "Material Symmetry Analysis\n" + "="*35 + "\n\n"
        for key, value in symmetries.items():
            status = "✓" if value else "✗"
            symmetry_text += f"{status} {key}\n"
        
        symmetry_text += f"\nAnisotropy Metrics:\n" + "-"*35 + "\n"
        symmetry_text += f"Max/Min E ratio:  {max(E_values)/min(E_values):.3f}\n"
        symmetry_text += f"E₁/E₂ ratio:      {ratios[0]:.3f}\n"
        symmetry_text += f"E₂/E₃ ratio:      {ratios[1]:.3f}\n"
        symmetry_text += f"E₁/E₃ ratio:      {ratios[2]:.3f}\n"
        
        axes[2].text(0.1, 0.95, symmetry_text, transform=axes[2].transAxes,
                    fontsize=11, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.9,
                            edgecolor='#34495e', linewidth=2))
        
        fig.suptitle(f'3D Anisotropy Analysis [{self.cell_name}]',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _analyze_material_symmetry(self, tolerance: float = 1e-6) -> dict:
        """
        Analyze material symmetry based on elasticity tensor.
        
        Args:
            tolerance: Numerical tolerance for symmetry detection
            
        Returns:
            Dictionary with symmetry analysis results
        """
        C = self.CH_voigt
        
        symmetries = {}
        
        if self.dim == 2:
            # 2D symmetry analysis
            # Isotropic: E1 = E2, specific relationship between C and G
            E1_E2_equal = abs(C[0,0] - C[1,1]) < tolerance * C[0,0]
            
            # For isotropic: G = E / (2(1+nu))
            # or in stiffness: C44 = (C11 - C12) / 2
            expected_shear = (C[0,0] - C[0,1]) / 2.0
            shear_correct = abs(C[2,2] - expected_shear) < tolerance * C[0,0]
            
            symmetries['Isotropic'] = E1_E2_equal and shear_correct
            
            # Orthotropic: no coupling between normal and shear
            orthotropic = (abs(C[0,2]) < tolerance * C[0,0] and
                          abs(C[1,2]) < tolerance * C[0,0])
            
            symmetries['Orthotropic'] = orthotropic and not symmetries['Isotropic']
            symmetries['Anisotropic'] = not (symmetries['Isotropic'] or symmetries['Orthotropic'])
        
        else:
            # 3D symmetry analysis (original implementation)
            # Isotropic: C11 = C22 = C33, C12 = C13 = C23, C44 = C55 = C66
            isotropic = (abs(C[0,0] - C[1,1]) < tolerance * C[0,0] and 
                        abs(C[1,1] - C[2,2]) < tolerance * C[0,0] and
                        abs(C[0,1] - C[0,2]) < tolerance * abs(C[0,1]) and
                        abs(C[0,1] - C[1,2]) < tolerance * abs(C[0,1]) and
                        abs(C[3,3] - C[4,4]) < tolerance * C[3,3] and
                        abs(C[4,4] - C[5,5]) < tolerance * C[3,3])
            
            # Transverse isotropy (one axis of symmetry)
            transverse_iso = (abs(C[0,0] - C[1,1]) < tolerance * C[0,0] and
                             abs(C[0,2] - C[1,2]) < tolerance * abs(C[0,2]) and
                             abs(C[3,3] - C[4,4]) < tolerance * C[3,3])
            
            # Orthotropic: 9 independent constants, no shear coupling
            orthotropic = (abs(C[0,3]) < tolerance * C[0,0] and
                          abs(C[0,4]) < tolerance * C[0,0] and
                          abs(C[0,5]) < tolerance * C[0,0] and
                          abs(C[1,3]) < tolerance * C[0,0] and
                          abs(C[1,4]) < tolerance * C[0,0] and
                          abs(C[1,5]) < tolerance * C[0,0] and
                          abs(C[2,3]) < tolerance * C[0,0] and
                          abs(C[2,4]) < tolerance * C[0,0] and
                          abs(C[2,5]) < tolerance * C[0,0])
            
            symmetries['Isotropic'] = isotropic
            symmetries['Transverse Isotropic'] = transverse_iso and not isotropic
            symmetries['Orthotropic'] = orthotropic and not transverse_iso
            symmetries['Anisotropic'] = not (isotropic or transverse_iso or orthotropic)
        
        return symmetries
    
    def plot_poisson_ratio_directional_2d(self, 
                                         resolution: int = 100,
                                         figsize: Tuple[float, float] = (12, 5),
                                         save_path: str = None):
        """
        Plot directional Poisson's ratio for 2D materials.
        
        Shows how Poisson's ratio varies with loading direction.
        """
        if self.dim != 2:
            raise ValueError("This method is for 2D materials only")
        
        if self.CH_tensor is None:
            raise ValueError("No tensor available")
        
        print("Computing directional Poisson's ratio...")
        
        angles = np.linspace(0, 2*np.pi, resolution)
        nu_values = np.zeros(resolution)
        
        for i, angle in enumerate(tqdm(angles, desc="Computing ν(θ)", ncols=80, colour='yellow')):
            # Rotate tensor
            C_rot = self._transform_tensor_2d(self.CH_tensor, angle)
            
            # Convert to Voigt
            C_voigt_rot = np.zeros((3, 3))
            C_voigt_rot[0, 0] = C_rot[0, 0, 0, 0]
            C_voigt_rot[1, 1] = C_rot[1, 1, 1, 1]
            C_voigt_rot[0, 1] = C_rot[0, 0, 1, 1]
            C_voigt_rot[1, 0] = C_rot[1, 1, 0, 0]
            C_voigt_rot[2, 2] = C_rot[0, 1, 0, 1]
            
            # Calculate Poisson's ratio
            try:
                S_rot = np.linalg.inv(C_voigt_rot)
                E1 = 1 / S_rot[0, 0]
                nu_values[i] = -S_rot[0, 1] * E1
            except np.linalg.LinAlgError:
                nu_values[i] = 0.0
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Polar plot
        ax1 = plt.subplot(121, projection='polar')
        
        norm = Normalize(vmin=nu_values.min(), vmax=nu_values.max())
        colors = plt.cm.coolwarm(norm(nu_values))
        
        for i in range(len(angles)-1):
            ax1.plot(angles[i:i+2], nu_values[i:i+2],
                    color=colors[i], linewidth=2.5, alpha=0.8)
        
        ax1.fill(angles, nu_values, alpha=0.25, color='lightblue')
        
        # Mean reference
        nu_mean = nu_values.mean()
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax1.plot(theta_circle, np.full_like(theta_circle, nu_mean),
                'k--', linewidth=1.5, alpha=0.6, label=f'Mean: {nu_mean:.3f}')
        
        ax1.set_theta_zero_location('E')
        ax1.set_theta_direction(1)
        ax1.set_title(f'Directional Poisson\'s Ratio\n[{self.cell_name}]',
                     fontsize=12, fontweight='bold', pad=20)
        ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax1.grid(True, linestyle='--', alpha=0.5)
        
        # Cartesian plot
        angles_deg = np.degrees(angles)
        ax2.plot(angles_deg, nu_values, linewidth=2.5, color='#e74c3c')
        ax2.fill_between(angles_deg, nu_values, alpha=0.3, color='lightcoral')
        ax2.axhline(nu_mean, color='black', linestyle='--', linewidth=1.5,
                   label=f'Mean: {nu_mean:.3f}')
        ax2.axhline(nu_values.max(), color='green', linestyle=':', linewidth=1,
                   label=f'Max: {nu_values.max():.3f}')
        ax2.axhline(nu_values.min(), color='blue', linestyle=':', linewidth=1,
                   label=f'Min: {nu_values.min():.3f}')
        
        ax2.set_xlabel('Angle θ (degrees)', fontweight='bold')
        ax2.set_ylabel('Poisson\'s Ratio ν', fontweight='bold')
        ax2.set_title('Angular Dependence', fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=9)
        ax2.set_xlim(0, 360)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Statistics
        print(f"\nPoisson's Ratio Statistics:")
        print(f"  Maximum: {nu_values.max():.4f}")
        print(f"  Minimum: {nu_values.min():.4f}")
        print(f"  Average: {nu_values.mean():.4f}")
        print(f"  Range:   {nu_values.max() - nu_values.min():.4f}\n")
    
    def plot_shear_modulus_directional_2d(self,
                                         resolution: int = 100,
                                         figsize: Tuple[float, float] = (12, 5),
                                         save_path: str = None):
        """
        Plot directional shear modulus for 2D materials.
        """
        if self.dim != 2:
            raise ValueError("This method is for 2D materials only")
        
        if self.CH_tensor is None:
            raise ValueError("No tensor available")
        
        print("Computing directional shear modulus...")
        
        angles = np.linspace(0, 2*np.pi, resolution)
        G_values = np.zeros(resolution)
        
        for i, angle in enumerate(tqdm(angles, desc="Computing G(θ)", ncols=80, colour='blue')):
            # Rotate tensor
            C_rot = self._transform_tensor_2d(self.CH_tensor, angle)
            
            # Convert to Voigt
            C_voigt_rot = np.zeros((3, 3))
            C_voigt_rot[0, 0] = C_rot[0, 0, 0, 0]
            C_voigt_rot[1, 1] = C_rot[1, 1, 1, 1]
            C_voigt_rot[0, 1] = C_rot[0, 0, 1, 1]
            C_voigt_rot[1, 0] = C_rot[1, 1, 0, 0]
            C_voigt_rot[2, 2] = C_rot[0, 1, 0, 1]
            
            # Shear modulus
            try:
                S_rot = np.linalg.inv(C_voigt_rot)
                G_values[i] = 1 / S_rot[2, 2]
            except np.linalg.LinAlgError:
                G_values[i] = 0.0
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Polar plot
        ax1 = plt.subplot(121, projection='polar')
        
        norm = Normalize(vmin=G_values.min(), vmax=G_values.max())
        colors = plt.cm.viridis(norm(G_values))
        
        for i in range(len(angles)-1):
            ax1.plot(angles[i:i+2], G_values[i:i+2],
                    color=colors[i], linewidth=2.5, alpha=0.8)
        
        ax1.fill(angles, G_values, alpha=0.25, color='lightgreen')
        
        G_mean = G_values.mean()
        theta_circle = np.linspace(0, 2*np.pi, 100)
        ax1.plot(theta_circle, np.full_like(theta_circle, G_mean),
                'k--', linewidth=1.5, alpha=0.6, label=f'Mean: {G_mean:.2e} Pa')
        
        ax1.set_theta_zero_location('E')
        ax1.set_theta_direction(1)
        ax1.set_title(f'Directional Shear Modulus\n[{self.cell_name}]',
                     fontsize=12, fontweight='bold', pad=20)
        ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax1.grid(True, linestyle='--', alpha=0.5)
        
        # Cartesian plot
        angles_deg = np.degrees(angles)
        ax2.plot(angles_deg, G_values, linewidth=2.5, color='#2ecc71')
        ax2.fill_between(angles_deg, G_values, alpha=0.3, color='lightgreen')
        ax2.axhline(G_mean, color='black', linestyle='--', linewidth=1.5,
                   label=f'Mean: {G_mean:.2e} Pa')
        ax2.axhline(G_values.max(), color='red', linestyle=':', linewidth=1,
                   label=f'Max: {G_values.max():.2e} Pa')
        ax2.axhline(G_values.min(), color='blue', linestyle=':', linewidth=1,
                   label=f'Min: {G_values.min():.2e} Pa')
        
        ax2.set_xlabel('Angle θ (degrees)', fontweight='bold')
        ax2.set_ylabel('Shear Modulus G (Pa)', fontweight='bold')
        ax2.set_title('Angular Dependence', fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=9)
        ax2.set_xlim(0, 360)
        ax2.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Statistics
        print(f"\nShear Modulus Statistics:")
        print(f"  Maximum: {G_values.max():.4e} Pa")
        print(f"  Minimum: {G_values.min():.4e} Pa")
        print(f"  Average: {G_values.mean():.4e} Pa")
        print(f"  Anisotropy: {G_values.max()/G_values.min():.3f}\n")
    
    def create_full_report(self, 
                          reference_E: float = None,
                          reference_nu: float = None,
                          reference_G: float = None,
                          resolution: int = 100,
                          save_dir: str = None):
        """
        Generate a complete visualization report with all plots.
        
        Args:
            reference_E: Reference Young's modulus
            reference_nu: Reference Poisson's ratio
            reference_G: Reference shear modulus
            resolution: Resolution for directional plots
            save_dir: Directory to save all figures (creates if doesn't exist)
        """
        import os
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"Generating Full Visualization Report for '{self.cell_name}'")
        print(f"Dimension: {self.dim}D")
        print(f"{'='*70}\n")
        
        # 1. Voigt matrix
        print("[1/5] Plotting Voigt stiffness matrix...")
        save_path = os.path.join(save_dir, f'{self.cell_name}_voigt_matrix.png') if save_dir else None
        self.plot_voigt_matrix(save_path=save_path)
        
        # 2. Engineering constants
        print("[2/5] Plotting engineering constants...")
        save_path = os.path.join(save_dir, f'{self.cell_name}_engineering_constants.png') if save_dir else None
        self.plot_engineering_constants_comparison(reference_E, reference_nu, reference_G, save_path=save_path)
        
        # 3. Directional Young's modulus
        print("[3/5] Plotting directional Young's modulus...")
        save_path = os.path.join(save_dir, f'{self.cell_name}_directional_youngs.png') if save_dir else None
        
        if self.dim == 2:
            self.plot_directional_young_modulus(resolution=resolution, save_path=save_path, style='polar')
        else:
            self.plot_directional_young_modulus_3d(resolution=resolution, save_path=save_path)
        
        # 4. Anisotropy analysis
        print("[4/5] Plotting anisotropy analysis...")
        save_path = os.path.join(save_dir, f'{self.cell_name}_anisotropy.png') if save_dir else None
        self.plot_anisotropy_analysis(save_path=save_path)
        
        # 5. Additional 2D-specific plots
        if self.dim == 2:
            print("[5/5] Plotting 2D-specific directional properties...")
            
            save_path = os.path.join(save_dir, f'{self.cell_name}_directional_poisson.png') if save_dir else None
            self.plot_poisson_ratio_directional_2d(resolution=resolution, save_path=save_path)
            
            save_path = os.path.join(save_dir, f'{self.cell_name}_directional_shear.png') if save_dir else None
            self.plot_shear_modulus_directional_2d(resolution=resolution, save_path=save_path)
        else:
            print("[5/5] Skipping 2D-specific plots (3D material)...")
        
        print(f"\n{'='*70}")
        print("Report generation complete!")
        if save_dir:
            print(f"All figures saved to: {save_dir}")
        print(f"{'='*70}\n")


