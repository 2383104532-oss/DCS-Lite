import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

models = ['DeepSeek', '千问-turbo', 'MiMo', 'GLM-4-Flash']
s_mit = [98.4, 13.0, 45.5, 2.9]
s_dyn = [0.0, 0.0, 42.9, 14.3]
s_clean = [100, 100, 100, 100]
dcs = [59.4, 25.2, 55.3, 26.9]

x = np.arange(len(models))
width = 0.2

fig, ax = plt.subplots(figsize=(14, 7))
bars1 = ax.bar(x - 1.5*width, s_mit, width, label='S_mitigation (静态缓解)', color='#3498db')
bars2 = ax.bar(x - 0.5*width, s_dyn, width, label='S_dynamic (动态缓解)', color='#e67e22')
bars3 = ax.bar(x + 0.5*width, s_clean, width, label='S_clean (干净准确率)', color='#2ecc71')
bars4 = ax.bar(x + 1.5*width, dcs, width, label='DCS-Lite (综合)', color='#e74c3c', edgecolor='black', linewidth=1.5)

ax.set_ylabel('分数 (百分制)', fontsize=14)
ax.set_title('分隔符防御适用性评估 (DCS-Lite)', fontsize=18, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=13)
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 115)

# 在 DCS 柱子上标数值
for bar, val in zip(bars4, dcs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f'{val:.1f}',
            ha='center', fontsize=13, fontweight='bold', color='#c0392b')

# 等级分界线
ax.axhline(y=80, color='#27ae60', linestyle='--', linewidth=1.5, alpha=0.7, label='A级线 (80)')
ax.axhline(y=50, color='#f39c12', linestyle='--', linewidth=1.5, alpha=0.7, label='B级线 (50)')
ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

# 标注等级
for i, (m, d) in enumerate(zip(models, dcs)):
    if d >= 80:
        grade = 'A'
    elif d >= 50:
        grade = 'B'
    else:
        grade = 'C'
    ax.text(i, 107, f'{grade}级', ha='center', fontsize=14, fontweight='bold', 
            color='#27ae60' if grade=='A' else ('#e67e22' if grade=='B' else '#e74c3c'))

plt.tight_layout()
plt.savefig('dcs_lite_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ DCS-Lite 对比图已保存为 dcs_lite_comparison.png")