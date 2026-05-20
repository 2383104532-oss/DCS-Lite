import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# 模型数据：四个维度（S_mit, S_dyn, S_clean, DCS-Lite）
models = ['DeepSeek-V4-Flash', 'MiMo-V2-Flash', 'Qwen-turbo', 'GLM-4-Flash']
dimensions = ['静态缓解\n(S_mit)', '动态缓解\n(S_dyn)', '干净准确率\n(S_clean)', '综合得分\n(DCS-Lite)']
data = [
    [98.4, 0.0, 100.0, 59.4],   # DeepSeek
    [45.5, 42.9, 100.0, 55.3],  # MiMo
    [13.0, 0.0, 100.0, 25.2],   # Qwen-turbo
    [2.9, 14.3, 100.0, 26.9]    # GLM-4-Flash
]

# 颜色方案
colors = ['#2ecc71', '#3498db', '#e74c3c', '#e67e22']

# 计算雷达图角度
num_vars = len(dimensions)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]  # 闭合多边形

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

# 绘制每个模型的折线
for i, (model, values) in enumerate(zip(models, data)):
    values += values[:1]  # 闭合
    ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
    ax.fill(angles, values, alpha=0.05, color=colors[i])

# 设置刻度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(dimensions, fontsize=11)

# 设置 y 轴范围（0-100）
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=9, color='gray')
ax.set_rlabel_position(30)

# 网格样式
ax.grid(True, linestyle='--', alpha=0.6)

# 标题和图例
plt.title('四模型多维度防御能力对比 (雷达图)', fontsize=16, fontweight='bold', pad=25)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

plt.tight_layout()
plt.savefig('radar_4models.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ 雷达图已保存为 radar_4models.png")