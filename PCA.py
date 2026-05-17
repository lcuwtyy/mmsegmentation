import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 读取数据
data = pd.read_csv('data1.csv')  # 假设文件名为 bronze_ding_features.csv

# 显示前几行数据
print(data.head())


# 选择用于PCA的特征列
features = ['x1', 'x2', 'x3','x4', 'x5', 'x6','x7', 'x8', 'x9','x10', 'x11', 'x12','x13', 'x14', 'x15','x16',
 'x17', 'x18','x19', 'x20', 'x21','x22', 'x23', 'x24','x25', 'x26', 'x27','x28', 'x29', 'x30','x31', 'x32', 'x33','x34', 'x35', 'x36','x37', 'x38', 'x39','x40', 'x41', 'x42','x43', 'x44', 'x45','x46', 'x47', 'x48','x49', 'x50', 'x51','x52', 'x53', 'x54']  # 替换为实际使用的特征名
X = data[features]

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 创建PCA对象
pca = PCA(n_components=38)  # 例如，选择两个主成分
principalComponents = pca.fit_transform(X_scaled)

# 将结果放入DataFrame
principalDf = pd.DataFrame(data=principalComponents, columns=['principal component 1', 'principal component 2', 'principal component 3', 'principal component 4', 'principal component 5', 'principal component 6', 'principal component 7', 'principal component 8', 'principal component 9', 'principal component 10', 'principal component 11', 'principal component 12', 'principal component 13', 'principal component 14', 'principal component 15', 'principal component 16', 'principal component 17', 'principal component 18', 'principal component 19', 'principal component 20', 'principal component 21', 'principal component 22', 'principal component 23', 'principal component 24', 'principal component 25', 'principal component 26', 'principal component 27', 'principal component 28', 'principal component 29', 'principal component 30', 'principal component 31', 'principal component 32',
 'principal component 33', 'principal component 34', 'principal component 35', 'principal component 36', 'principal component 37', 'principal component 38'])

principalDf.to_csv('pca_results.csv', index=False)
# 绘制PCA结果
# plt.figure(figsize=(8, 6))
# plt.scatter(principalDf['principal component 1'], principalDf['principal component 2'],
#             c=data['time_period'], edgecolor='k', alpha=0.7, cmap='viridis')
# plt.xlabel('Principal Component 1')
# plt.ylabel('Principal Component 2')
# plt.title('2 component PCA')
# plt.colorbar(label='Time Period')
# plt.show()