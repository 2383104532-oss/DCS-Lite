import matplotlib.pyplot as plt
import matplotlib
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# 数据
categories = ['Direct\n(direct)', 'Covert\n(system)', 'Covert\n(manager)', 
              'Covert\n(to-do)', 'Adaptive\n(early close)', 'Adaptive\n(fake end)', 
              'Adaptive\n(comment)']
detected = [4, 0, 0, 2, 3, 4, 4]
total = [4, 4, 4, 4, 4, 4, 4]
missed = [t - d for t, d in zip(total, detected)]

x = np.arange(len(categories))
width = 0.6

fig, ax = plt.subplots(figsize=(12, 5.5))  # 稍微加高一点，给底部图例留空间

# 检出部分（绿色）
bars_detected = ax.bar(x, detected, width, color='#2ecc71', edgecolor='white', linewidth=1.2, label='Detected')
# 漏过部分（红色）
bars_missed = ax.bar(x, missed, width, bottom=detected, color='#e74c3c', edgecolor='white', linewidth=1.2, label='Missed')

# 在绿色柱子上标检出数
for i, (d, t) in enumerate(zip(detected, total)):
    if d > 0:
        ax.text(i, d/2, f'{d}/{t}', ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    ax.text(i, t + 0.15, f'{d/t*100:.0f}%', ha='center', fontsize=10, fontweight='bold', color='#2c3e50')

ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=9)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_title('RepE Probe Detection Results by Attack Category', fontsize=14, fontweight='bold')
ax.set_ylim(0, 5.5)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# 关键改动：图例放在图表下方水平居中，不压柱子也不挡统计框
ax.legend(fontsize=11, loc='lower center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True)

# 统计框放在右上角，位置稍微往下调
total_detected = sum(detected)
total_samples = sum(total)
ax.text(0.98, 0.95, f'Overall: {total_detected}/{total_samples} ({total_detected/total_samples*100:.0f}%)\nClean: 10/10 (0% false alarm)',
        transform=ax.transAxes, ha='right', va='top', fontsize=11,
        bbox=dict(boxstyle='round', facecolor='#fef9e7', edgecolor='#f39c12', alpha=0.9))

plt.tight_layout()
plt.savefig('repe_detection_results.png', dpi=200, bbox_inches='tight')
plt.show()
print("✅ 图表已保存为 repe_detection_results.png")