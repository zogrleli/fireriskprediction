# raw data 

import importlib_resources
import numpy as np
import pandas as pd

FF = pd.read_csv(r"D:\DTU\Machine learning\project\algerian+forest+fires+dataset\Algerian_forest_fires_dataset_UPDATE.csv")
#FF的格式是一个dataframe， 这个dataframe 只有一列，名字为'Bejaia Region Dataset'，每行的index是12种信息，每行对应的值是fire 或 not fire。
print(FF.iloc[1])

area1 = FF.iloc[1:123]
area2= FF.iloc[125:248]

columns_name= ['day', 'month', 'year', 'Temperature', 'Relative Humidity', 'Wind speed', 'Rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI', 'Classes']

# 将area1 和area 2 的数据连接起来，FF_new是dataframe格式的
FF_new = pd.concat([area1, area2], axis=0)
# FF_new 去除了原始数据中的空行，但是现在前13项数据还是index，fire 和not fire是值，下面的操作，将index存储在list中，fire和not fire也存储在list中，

#------------将index 12个值存储在mix_df中--------------------
# 将1列分开13列，index_data 总列表
mix_list = [list(idx) for idx in FF_new.index]

#将原来的'Bejaia Region Dataset'标题改为col1、col2……col13
mix_df = pd.DataFrame(mix_list, columns=[f'Col{i+1}' for i in range(13)])


#----------------------将fire 或 not fire 的值存储到mix_df中----------------
#将FF_new 的columns格式都改为字符串类型
FF_new.columns = FF_new.columns.str.strip()
#这行代码的作用是从 FF_new 这个 DataFrame 中提取 'Bejaia Region Dataset' 列的数据，并将其转换为一个 Python 列表，存储在变量 values 中
values = FF_new['Bejaia Region Dataset'].tolist()

mix_df['Col14'] = values

# 将正确的columns name 给mix_df，到现在mix_df 中有了12个值， 和fire， not fire的结果
mix_df.columns = columns_name

#------------------将fire， not fire 转化为0和1
mix_df['Classes'] = mix_df['Classes'].astype(str) #转化为字符串类型
mix_df['Classes'] = mix_df['Classes'].str.strip()  # 去除空格
mix_df['Classes'] = mix_df['Classes'].replace({'fire': 1, 'not fire': 0})

mix_df = mix_df.replace('\s+', '', regex=True)  # 去掉所有字符串中的空格
#根据原数据，原数据缺少了FWI的值，此位置被fire占据，经计算，FWI值为34，
# 找到 'fire' 的位置并替换为 34, 但此时Classes列中还有一个nan值，留到转换为matrix的时候替换
mix_df[mix_df == 'fire'] = 34

#print (mix_df) # 此时，mix_df中值包括数字

#建一个新的matrix，把new_df的数值放进去
mix_matrix = np.empty((244, 14)) #建一个空的matrix

mix_matrix = mix_df.to_numpy()   

# 找到 nan 的位置并替换为 1
mix_matrix[np.isnan(mix_matrix.astype(float))] = 1

mix_matrix = mix_matrix.astype(float)

area1_matrix = mix_matrix[:122,:] #area1 的数据
area2_matirx = mix_matrix[122:,:] #area2 的数据

#print(area1)


