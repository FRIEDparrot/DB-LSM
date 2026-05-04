import numpy as np
import matplotlib.pyplot as plt
from cellgen.cells.data.strut_data_2d import get_cell_strut_data_2d

def plot_cell_strut(t=0.2):
    """
    绘制单胞结构的函数
    """
    pts, conns = get_cell_strut_data_2d(t)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 绘制连接线
    for conn in conns:
        start_point = pts[conn[0]]
        end_point = pts[conn[1]]
        ax.plot([start_point[0], end_point[0]], 
                [start_point[1], end_point[1]], 
                'b-', linewidth=2)
    
    # 绘制节点
    ax.scatter(pts[:, 0], pts[:, 1], c='red', s=100, zorder=5)
    
    # 添加节点编号
    for i, (x, y) in enumerate(pts):
        ax.text(x, y, f' {i}', fontsize=12, fontweight='bold', 
                color='darkgreen', verticalalignment='center')
    
    # 设置坐标轴
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect('equal', 'box')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_title(f'单胞结构 (t={t})', fontsize=14, fontweight='bold')
    
    # 添加边界框
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, 
                               edgecolor='gray', linestyle='--', linewidth=1))
    
    # 添加连接信息表格
    table_data = []
    for i, conn in enumerate(conns):
        table_data.append([f"{i}", f"{conn[0]}→{conn[1]}"])
    
    plt.tight_layout()
    plt.show()
    
    # 打印详细信息
    print(f"单胞参数 t = {t}")
    print(f"总节点数: {len(pts)}")
    print(f"总连接数: {len(conns)}")
    print("\n节点坐标:")
    for i, pt in enumerate(pts):
        print(f"  节点{i}: ({pt[0]:.3f}, {pt[1]:.3f})")
    
    print("\n连接关系:")
    for i, conn in enumerate(conns):
        print(f"  连接{i}: {conn[0]} → {conn[1]}")

def main():
    """
    主函数：绘制不同t值的单胞结构
    """
    # 可以尝试不同的t值
    t_values = [0.2, 0.25, 1/3, 0.4]
    
    for t in t_values:
        plot_cell_strut(t)
        
        # 如果需要保存图片
        # plt.savefig(f'cell_strut_t_{t:.2f}.png', dpi=300, bbox_inches='tight')
        # plt.close()

if __name__ == "__main__":
    main()