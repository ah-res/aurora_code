import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 读取数据
def load_data_from_string(data_string):
    """从多行字符串读取CSV数据"""
    from io import StringIO
    return pd.read_csv(StringIO(data_string))

# 你的数据
data_string = """data_name,cutoff,reorthogonalize,elapsed_seconds,spectrum_mae_vs_interval_1,spectrum_max_abs_vs_interval_1,peak_eV,peak_intensity,max_orthogonality_loss,mean_directional_orthogonality_loss
H2O_sto3g_8_6,90,0,0.023412466020090505,4.9270559515123676e-12,5.211261457083172e-10,22.122122122122125,1.0,0.7147037931355277,0.011256505758743608
H2O_sto3g_8_6,90,1,0.03337384999031201,0.0,0.0,22.122122122122125,1.0,1.3322689559023814e-15,3.031864815656055e-17
H2O_sto3g_8_6,90,2,0.02713193799718283,8.880082382676e-16,2.5625335187129394e-14,22.122122122122125,1.0,6.265979440222197e-13,1.4454845106895158e-14
H2O_sto3g_8_6,90,3,0.026035626011434942,1.1834104705874418e-15,6.381006834033087e-14,22.122122122122125,1.0,0.06221336068149141,1.3753972800947839e-05
H2O_sto3g_8_6,90,5,0.025282331014750525,2.1777860400459304e-07,2.024667749436944e-05,22.122122122122125,1.0,0.9969275194529883,0.027601639578054254
H2O_sto3g_8_6,90,10,0.024261445010779426,1.4682417627204345e-07,1.1077541012452356e-05,22.122122122122125,1.0,0.9670841386540148,0.03841251495908599
H2O_sto3g_8_6,90,15,0.02343981698504649,7.502083864112373e-07,2.9290628453900206e-05,22.122122122122125,1.0,0.9434402083663056,0.046635228247604854
H2O_sto3g_8_6,90,30,0.02295348502229899,1.4900212872888463e-08,6.901545997724592e-07,22.122122122122125,1.0,0.6700464489418408,0.02448341217688207
H2O_sto3g_8_6,90,45,0.023042706976411864,9.522134199570518e-10,5.6028171145118544e-08,22.122122122122125,1.0,0.5700714552484076,0.028686470768449674
H2O_sto3g_8_6,90,90,0.022893818008014932,4.9270559515123676e-12,5.211261457083172e-10,22.122122122122125,1.0,0.7147037931355277,0.011256505758743608
NH3_sto3g_8_7,90,0,0.16162000302574597,2.5086759663602575e-05,0.0010299216613816956,24.674674674674677,1.0,0.4346286725594678,0.0034833161331555324
NH3_sto3g_8_7,90,1,0.2529880540096201,0.0,0.0,24.674674674674677,1.0,2.4424907393289245e-15,4.4476018162784175e-17
NH3_sto3g_8_7,90,2,0.22398702701320872,6.830783488597131e-11,3.5614525508397e-09,24.674674674674677,1.0,3.029407823242839e-14,3.2946075536722968e-15
NH3_sto3g_8_7,90,3,0.21646861801855266,1.9075033412028386e-10,1.3773999046808733e-08,24.674674674674677,1.0,1.3638898501236075e-05,5.481406425465563e-08
NH3_sto3g_8_7,90,5,0.1885848849778995,7.204849214082936e-06,0.0002800468123182621,24.674674674674677,1.0,0.2371079826737111,0.0015724954440513948
NH3_sto3g_8_7,90,10,0.1787535189941991,6.407400529136698e-06,0.0002582669687187511,24.674674674674677,1.0,0.26302008376430064,0.0041379979013090595
NH3_sto3g_8_7,90,15,0.2070786390104331,2.1455340980216983e-05,0.0009658968779221316,24.674674674674677,1.0,0.42141341606352783,0.0062324793320184995
NH3_sto3g_8_7,90,30,0.1722139040066395,2.116548960983394e-05,0.0009380707152527516,24.674674674674677,1.0,0.40145806735921863,0.003531655885786041
NH3_sto3g_8_7,90,45,0.17425499099772424,2.4101690247178725e-05,0.00100474447498852,24.674674674674677,1.0,0.4002314835750165,0.0034442473211046855
NH3_sto3g_8_7,90,90,0.16984539100667462,2.5086759663602575e-05,0.0010299216613816956,24.674674674674677,1.0,0.4346286725594678,0.0034833161331555324
N2_sto3g_10_8_pyscf,90,0,0.17437817601603456,2.634961103588512e-07,2.384609993670312e-05,33.333333333333336,1.0,0.3237134941186184,0.0040987844400356905
N2_sto3g_10_8_pyscf,90,1,0.4402999220183119,0.0,0.0,33.333333333333336,1.0,9.103828817314514e-15,5.632026124340304e-17
N2_sto3g_10_8_pyscf,90,2,0.3103687739931047,2.1253617971614802e-07,1.924771174518624e-05,33.333333333333336,1.0,1.0778620247708475e-13,4.092457957817529e-15
N2_sto3g_10_8_pyscf,90,3,0.26718602000619285,1.811185761120699e-07,1.6115815928119588e-05,33.333333333333336,1.0,0.00017579278660091364,4.971827135078772e-07
N2_sto3g_10_8_pyscf,90,5,0.23570661002304405,2.0576375828476958e-07,1.799952014672375e-05,33.333333333333336,1.0,0.36872544644758326,0.0007203670329648136
N2_sto3g_10_8_pyscf,90,10,0.20236496400320902,2.0441894517489567e-07,1.767097923404716e-05,33.333333333333336,1.0,0.5330844063784471,0.0058732399295997675
N2_sto3g_10_8_pyscf,90,15,0.19757290100096725,2.873535057772757e-07,2.5469762684434023e-05,33.333333333333336,1.0,0.6338083806477697,0.010311101473224856
N2_sto3g_10_8_pyscf,90,30,0.18528991099447012,2.7195628906915277e-07,2.480550348832669e-05,33.333333333333336,1.0,0.3837101865170718,0.007677671682007549
N2_sto3g_10_8_pyscf,90,45,0.18310606299201027,2.975492896859354e-07,2.5398345329006103e-05,33.333333333333336,1.0,0.408219723179165,0.012548063194441475
N2_sto3g_10_8_pyscf,90,90,0.18103256801259704,2.634961103588512e-07,2.384609993670312e-05,33.333333333333336,1.0,0.3237134941186184,0.0040987844400356905
"""

# 读取数据
df = load_data_from_string(data_string)

# 提取分子名称（去除后缀）
df['molecule'] = df['data_name'].str.split('_').str[0]

# 设置图形样式
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Reorthogonalization Interval Analysis', fontsize=16, fontweight='bold')

# 颜色方案
colors = {'H2O': 'blue', 'NH3': 'orange', 'N2': 'green'}
markers = {'H2O': 'o', 'NH3': 's', 'N2': '^'}

# 1. 正交性损失 vs 重正交化间隔
ax1 = axes[0, 0]
for molecule in df['molecule'].unique():
    mask = df['molecule'] == molecule
    ax1.plot(df.loc[mask, 'reorthogonalize'][1:], 
             df.loc[mask, 'max_orthogonality_loss'][1:],
             marker=markers[molecule], color=colors[molecule], 
             label=molecule, linewidth=2, markersize=8)
ax1.set_xlabel('Reorthogonalization Interval', fontsize=12)
ax1.set_ylabel('Max Orthogonality Loss', fontsize=12)
ax1.set_yscale('log')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_title('(a) Max Orthogonality Loss', fontsize=12)

# 2. 平均方向正交性损失 vs 重正交化间隔
ax2 = axes[0, 1]
for molecule in df['molecule'].unique():
    mask = df['molecule'] == molecule
    ax2.plot(df.loc[mask, 'reorthogonalize'][1:], 
             df.loc[mask, 'mean_directional_orthogonality_loss'][1:],
             marker=markers[molecule], color=colors[molecule], 
             label=molecule, linewidth=2, markersize=8)
ax2.set_xlabel('Reorthogonalization Interval', fontsize=12)
ax2.set_ylabel('Mean Directional Orthogonality Loss', fontsize=12)
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_title('(b) Mean Directional Orthogonality Loss', fontsize=12)

# 3. Spectrum MAE vs 重正交化间隔
ax3 = axes[1, 0]
for molecule in df['molecule'].unique():
    mask = df['molecule'] == molecule
    ax3.plot(df.loc[mask, 'reorthogonalize'][1:], 
             df.loc[mask, 'spectrum_mae_vs_interval_1'][1:],
             marker=markers[molecule], color=colors[molecule], 
             label=molecule, linewidth=2, markersize=8)
ax3.set_xlabel('Reorthogonalization Interval', fontsize=12)
ax3.set_ylabel('Spectrum MAE', fontsize=12)
ax3.set_yscale('log')
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.set_title('(c) Spectrum MAE vs Interval 1', fontsize=12)

# 4. 计算时间 vs 重正交化间隔
ax4 = axes[1, 1]
for molecule in df['molecule'].unique():
    mask = df['molecule'] == molecule
    ax4.plot(df.loc[mask, 'reorthogonalize'][1:], 
             df.loc[mask, 'elapsed_seconds'][1:],
             marker=markers[molecule], color=colors[molecule], 
             label=molecule, linewidth=2, markersize=8)
ax4.set_xlabel('Reorthogonalization Interval', fontsize=12)
ax4.set_ylabel('Elapsed Time (seconds)', fontsize=12)
ax4.grid(True, alpha=0.3)
ax4.legend()
ax4.set_yscale('log')
ax4.set_title('(d) Computational Time', fontsize=12)

plt.tight_layout()
plt.savefig('mkct_reorthogonalization_benchmark.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印总结统计
print("\n" + "="*60)
print("Summary Statistics")
print("="*60)
for molecule in df['molecule'].unique():
    mask = df['molecule'] == molecule
    print(f"\n{molecule}:")
    print(f"  Best max orthogonality loss (reorth=1): {df.loc[(mask) & (df['reorthogonalize']==1), 'max_orthogonality_loss'].values[0]:.2e}")
    print(f"  Worst max orthogonality loss (reorth=0): {df.loc[(mask) & (df['reorthogonalize']==0), 'max_orthogonality_loss'].values[0]:.2e}")
    print(f"  Improvement factor: {df.loc[(mask) & (df['reorthogonalize']==0), 'max_orthogonality_loss'].values[0] / df.loc[(mask) & (df['reorthogonalize']==1), 'max_orthogonality_loss'].values[0]:.2e}")
    print(f"  Best spectrum MAE (reorth=1): {df.loc[(mask) & (df['reorthogonalize']==1), 'spectrum_mae_vs_interval_1'].values[0]:.2e}")
    print(f"  Worst spectrum MAE (reorth=0): {df.loc[(mask) & (df['reorthogonalize']==0), 'spectrum_mae_vs_interval_1'].values[0]:.2e}")