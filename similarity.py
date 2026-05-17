import pandas as pd  
from sklearn.metrics.pairwise import cosine_similarity  
import numpy as np  
  
# 读取CSV文件   
df = pd.read_csv('pca_results.csv')
# 计算余弦相似度矩阵  
cosine_sim_matrix = cosine_similarity(df)  
  
# 将余弦相似度矩阵转换为DataFrame  
cosine_sim_df = pd.DataFrame(cosine_sim_matrix)  
  
# 添加行索引和列索引  
cosine_sim_df.index = df.index  
cosine_sim_df.columns = df.index  
  
# 重命名列名以更清晰地表示相似度（可选）  
renamed_columns = [f'Sim_to_row_{i}' for i in cosine_sim_df.columns]  
cosine_sim_df.columns = renamed_columns  
  
# 将相似度结果保存到新的Excel文件中  
output_file = 'similarity_results.xlsx'  # 输出文件的名称  
cosine_sim_df.to_excel(output_file)  
  
print('相似度计算结果已保存到Excel文档中。')