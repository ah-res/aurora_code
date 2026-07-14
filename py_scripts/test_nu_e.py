import numpy as np
from scipy.linalg import block_diag, eigvalsh

# ============================================================
# 分子电子-核耦合（无纯声子项）
# H = Σ ε_i |i⟩⟨i| + Σ g_i |i⟩⟨i| (a† + a)
# ============================================================

def build_hamiltonian_no_phonon(electron_energies, g_list, n_phonon):
    """
    构建无纯声子项的哈密顿量：
    H = Σ ε_i |i⟩⟨i| + Σ g_i |i⟩⟨i| (a† + a)
    
    参数:
        electron_energies: 电子态能量 [ε₀, ε₁, ...]
        g_list: 每个电子态的耦合常数 [g₀, g₁, ...]
        n_phonon: Fock 空间截断数
    
    返回:
        H: 完整哈密顿量矩阵
    """
    M = len(electron_energies)      # 电子态数
    N = n_phonon + 1                # 声子维度
    
    # 声子位移算符 D = a† + a (非对角矩阵)
    a = np.diag(np.sqrt(np.arange(1, N)), k=1)
    a_dag = a.T
    D = a + a_dag  # 位移算符
    
    # 对每个电子态构建块
    blocks = []
    for i in range(M):
        eps = electron_energies[i]
        g = g_list[i]
        
        # H_i = ε_i * I + g_i * D
        H_block = eps * np.eye(N) + g * D
        blocks.append(H_block)
    
    # 分块对角拼接
    H_total = block_diag(*blocks)
    
    return H_total


# ============================================================
# 使用示例：分子基态和激发态
# ============================================================

def demo_no_phonon():
    """演示无纯声子项的哈密顿量"""
    print("="*60)
    print("分子电子-核耦合 (无纯声子项)")
    print("H = Σ ε_i |i⟩⟨i| + Σ g_i |i⟩⟨i| (a† + a)")
    print("="*60)
    
    # 电子态: 基态和第一激发态
    electron_energies = [0.0, 5.0]  # eV
    g_list = [0.3, 1.2]             # 耦合强度 (eV)
    n_phonon = 10
    
    # 构建哈密顿量
    H = build_hamiltonian_no_phonon(electron_energies, g_list, n_phonon)
    
    print(f"电子态数: {len(electron_energies)}")
    print(f"声子维度: {n_phonon + 1}")
    print(f"总维度: {len(electron_energies) * (n_phonon + 1)}")
    print(f"哈密顿量形状: {H.shape}")
    
    # 对角化
    energies = eigvalsh(H)
    
    print(f"\n最低15个能级 (eV):")
    for i, E in enumerate(energies[:15]):
        print(f"  E_{i:2d} = {E:.6f}")
    
    # 分析能级归属
    print(f"\n能级归属 (每个电子态子空间的声子位移能级):")
    for i in range(len(electron_energies)):
        print(f"\n电子态 |{i}⟩ (ε_i = {electron_energies[i]:.2f} eV, g_i = {g_list[i]:.2f} eV):")
        # 解析解: E_n = ε_i - g_i²/ω + ω(n+1/2) 但这里ω=0
        # 因为没有纯声子项，这个系统的能级是位移算符的本征值
        # 对gD对角化
        D = np.diag(np.sqrt(np.arange(1, n_phonon+1)), k=1) + np.diag(np.sqrt(np.arange(1, n_phonon+1)), k=-1)
        eig_D = eigvalsh(D)
        for n in range(min(5, len(eig_D))):
            E_n = electron_energies[i] + g_list[i] * eig_D[n]
            print(f"    n={n}: E = {E_n:.6f} eV")
    
    return H


# ============================================================
# 特殊情况：只有一个电子态（你导师可能给的）
# ============================================================

def demo_single_state():
    """只有一个电子态的情况"""
    print("\n" + "="*60)
    print("单电子态: H = ε d†d + g d†d (a† + a)")
    print("="*60)
    
    eps = 1.0
    g = 0.5
    n_phonon = 10
    
    # 声子位移算符
    a = np.diag(np.sqrt(np.arange(1, n_phonon+1)), k=1)
    a_dag = a.T
    D = a + a_dag
    
    # H = ε I + g D
    H = eps * np.eye(n_phonon+1) + g * D
    
    energies = eigvalsh(H)
    
    print(f"电子能量: ε = {eps} eV")
    print(f"耦合强度: g = {g} eV")
    print(f"\n能级:")
    for i, E in enumerate(energies[:8]):
        print(f"  E_{i} = {E:.6f}")
    
    # 解析解: 位移算符的本征值
    print(f"\n解析解: 位移算符 D 的本征值乘以 g")
    eig_D = eigvalsh(D)[:8]
    for i, eD in enumerate(eig_D):
        print(f"  E_{i} = {eps + g*eD:.6f}")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    demo_no_phonon()
    demo_single_state()
    
    print("\n" + "="*60)
    print("核心物理:")
    print("1. 没有纯声子项 → 原子核动能被忽略")
    print("2. 电子占据不同态 → 振动势能面发生平移 (位移量 = -g_i)")
    print("3. 能级 = 电子能量 ε_i + g_i × (位移算符本征值)")
    print("4. 位移算符本征值关于0对称分布")
    print("="*60)