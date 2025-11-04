import logging

import torch

from kairos_utils import *
from config import *
import pandas as pd
import numpy as np
import csv
import matplotlib.pyplot as plt

# uuid=pd.DataFrame()
# re=pd.read_csv("./node_Nginx_Backdoor_06.csv",names=['uuid','path','index'])
# uuid=pd.concat([uuid,re['uuid']],ignore_index=True)
# re=pd.read_csv("./node_Nginx_Backdoor_12.csv",names=['uuid','path','index'])
# uuid=pd.concat([uuid,re['uuid']],ignore_index=True)
# re=pd.read_csv("./node_Nginx_Backdoor_13.csv",names=['uuid','path','index'])
# uuid=pd.concat([uuid,re['uuid']],ignore_index=True)
# re=pd.read_excel(f"{artifact_dir}/sum8.6.xlsx")
# re.columns=['uuid','path','index']
# uuid_set = set(re['uuid'].tolist())
# # print(uuid)
# result=[]
# cur, connect = init_database_connection()
# start_timestamp = datetime_to_ns_time_US('2018-04-' + str(6) + ' 00:00:00')
# end_timestamp = datetime_to_ns_time_US('2018-04-' + str(14 + 1) + ' 00:00:00')
# sql = """
#         SELECT * FROM hash2uuid
#         WHERE
#         timestamp_rec>'%s' and timestamp_rec<'%s'
#                ORDER BY timestamp_rec;
#     """% (start_timestamp, end_timestamp)
# cur.execute(sql)
# rows = cur.fetchall()
# for row in rows:
#     if row[0] in uuid_set and row[3] in uuid_set:
#         print(row)
#         result.append([row[0],row[1],row[3],row[4],row[5]])
#
#
# pd.DataFrame(result).to_csv(f"{artifact_dir}/annode1.csv", index=False)



#1跳邻居
# sum=pd.read_excel(f"{artifact_dir}/sum8.6.xlsx")
# sum.columns=['uuid','path','index']
# cur, connect = init_database_connection()
# result=set()
# hop1=pd.DataFrame(columns=['uuid'])
# uuid=pd.DataFrame(sum['uuid'])
# for rowt in uuid.itertuples():
#     print(rowt.uuid)
#     sql = """
#         SELECT * FROM hash2uuid
#         WHERE
#         src_uuid = %s::varchar;
#     """
#
#     cur.execute(sql, (str(rowt.uuid),))
#     rows = cur.fetchall()
#     for row in rows:
#         print(row)
#         result.add(row[3])
#     sql = """
#             SELECT * FROM hash2uuid
#             WHERE
#             dst_uuid = %s::varchar;
#         """
#
#     cur.execute(sql, (str(rowt.uuid),))
#     rows = cur.fetchall()
#     for row in rows:
#         print(row)
#         result.add(row[0])
# hop1['uuid']=list(result)
#
# #2跳邻居,找1跳邻居的邻居，但是也有可能找到攻击节点，所以result是包含攻击节点的2跳邻居，需要排除攻击节点
# for rowt in hop1.itertuples():
#     print(rowt.uuid)
#     sql = """
#             SELECT * FROM hash2uuid
#             WHERE
#             src_uuid = %s::varchar;
#         """
#
#     cur.execute(sql, (str(rowt.uuid),))
#     rows = cur.fetchall()
#     for row in rows:
#         if row[0] not in sum['uuid']:
#             print(row)
#             result.add(row[3])
#         else:
#             print(false)
#     sql = """
#                 SELECT * FROM hash2uuid
#                 WHERE
#                 dst_uuid = %s::varchar;
#             """
#
#     cur.execute(sql, (str(rowt.uuid),))
#     rows = cur.fetchall()
#     for row in rows:
#         if row[3] not in sum['uuid']:
#             print(row)
#             result.add(row[0])
#         else:
#             print(false)
#
# hop2=pd.DataFrame(columns=['uuid'])
# hop2['uuid']=list(result)
# hop2.to_csv(f"{artifact_dir}/hop2.csv")



# sum=pd.read_excel("tim.xlsx")
# sum.columns=['time']
# plt.bar(range(sum.shape[0]), sum['time'], color='skyblue')
# plt.xlabel('Time Window',fontsize=10)
# plt.ylabel('Time(s)',fontsize=10)
# plt.xticks(fontsize=10)
# plt.yticks(fontsize=10)
# plt.savefig('time.png',dpi=800)

# y=[6.064027309417725,6.096946716308594,6.178075313568115,6.199298858642578,6.321976184844971]
# x=[0,1000,2000,3000,4000]
# plt.plot(x,y,marker='o', markersize=8, linestyle='-', color='skyblue', linewidth=2)
# plt.xlabel('Edges Added')
# plt.ylabel('Loss')
# plt.savefig('addedge.png',dpi=800)

# fig, ax1 = plt.subplots(figsize=(10, 6))
# ax1.plot([0,1000,2000,3000,4000],[6.064027309417725,6.096946716308594,6.178075313568115,6.199298858642578,6.321976184844971], color='red',marker='o',markersize=5,label='KGIDS')
# ax1.set_xlabel('Edges Added',size=20)
# ax1.set_ylabel('loss',size=20)
# ax1.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
# ax1.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
# ax2 = ax1.twinx()
# ax2.plot([0,1000,2000,3000,4000],[0.948,0.91,0.872,0.895,0.922],color='blue',marker='o',markersize=5,label='Flash')  # 转换为百分比
# ax2.set_ylabel('Anomaly Score',size=20)
# ax2.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
# ax2.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
# ax1.set_ylim(0,7)
# ax2.set_ylim( 0, 1)
# lines1, labels1 = ax1.get_legend_handles_labels()
# lines2, labels2 = ax2.get_legend_handles_labels()
# ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
# # font = {'size':15}
# # # 如果多张子图的x轴标签相同，为整张图在最底部添加相同的标签
# # plt.figtext(x = 0.5, y = 0, s = 'rates', fontdict = font)
# # plt.title('The effects of different window overlap rates ', fontsize=20)
# plt.savefig('edgeadd.png',dpi=800)



# 设置中文字体支持
# plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
#
# # 数据准备
# systems = ['Cadets-3', 'Theia', 'Trace']
# metrics = ['Avg CPU', 'Max CPU', 'Avg Memory', 'Max Memory']
# data = np.array([
#     [26.55, 38.20, 13.03, 13.10],  # Cadets-3
#     [13.35, 53.00, 15.59, 16.60],  # Theia
#     [8.08, 50.40, 11.47, 11.60]  # Trace
# ])
#
# # 创建图表
# fig, ax = plt.subplots(figsize=(12, 8))
#
# # 设置柱状图位置
# x = np.arange(len(systems))
# width = 0.1
#
# # 绘制柱状图
# colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
# for i, metric in enumerate(metrics):
#     bars = ax.bar(x + i * width, data[:, i], width, label=metric, color=colors[i], alpha=0.8)
#
#     # 添加数据标签
#     for bar, value in zip(bars, data[:, i]):
#         ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
#                 f'{value}%', ha='center', va='bottom', fontsize=9)
#
# # 设置图表属性
# ax.set_xlabel('System Name')
# ax.set_ylabel('Usage (%)')
# ax.set_title('System Resource Usage Comparison')
# ax.set_xticks(x + width*1.5)
# ax.set_xticklabels(systems)
# ax.legend()
# ax.grid(axis='y', linestyle='--', alpha=0.7)
#
# # 调整布局
# plt.tight_layout()
#
# # 保存图片
# plt.savefig('combined_resource_usage.png', dpi=300, bbox_inches='tight')


# 设置图表样式
# 设置图表样式
plt.style.use('default')
plt.rcParams['font.size'] = 20

# 数据准备
systems = ['E3-Cadets', 'E3-Theia', 'E3-Trace']
cpu_avg = [26.55, 13.35, 8.08]      # Average CPU Usage
cpu_max = [38.20, 53.00, 50.40]     # Maximum CPU Usage
memory_avg = [13.03, 15.59, 11.47]  # Average Memory Usage
memory_max = [13.10, 16.60, 11.60]  # Maximum Memory Usage

# 创建图表
fig, ax = plt.subplots(figsize=(14, 8))

# 设置柱状图参数 - 缩小柱子宽度并增加间隔
n_systems = len(systems)
bar_width = 0.12  # 进一步缩小柱子宽度
group_width = bar_width * 4  # 每组柱子的总宽度（4个指标）
group_spacing = 0.5  # 进一步增加组与组之间的间隔

# 计算每组柱子的位置
x = np.arange(n_systems) * (group_width + group_spacing)

# 绘制柱状图 - 增加同一系统内柱子间的间隔
bars1 = ax.bar(x - bar_width*1.5, cpu_avg, bar_width,
               label='Average CPU Usage', color='#1f77b4', alpha=0.8)
bars2 = ax.bar(x - bar_width*0.5, cpu_max, bar_width,
               label='Maximum CPU Usage', color='#ff7f0e', alpha=0.8)
bars3 = ax.bar(x + bar_width*0.5, memory_avg, bar_width,
               label='Average Memory Usage', color='#2ca02c', alpha=0.8)
bars4 = ax.bar(x + bar_width*1.5, memory_max, bar_width,
               label='Maximum Memory Usage', color='#d62728', alpha=0.8)

# 配置图表属性
ax.set_xlabel('System Name')
ax.set_ylabel('Usage (%)')
# ax.set_title('System Resource Usage Comparison')
ax.set_xticks(x)
ax.set_xticklabels(systems)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

# 设置Y轴范围，留出空间显示数据标签
ax.set_ylim(0, max(cpu_max) * 1.1)

# 在柱子上添加数值标签
def add_value_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.5,
               f'{height}%', ha='center', va='bottom', fontsize=12)

add_value_labels(bars1)
add_value_labels(bars2)
add_value_labels(bars3)
add_value_labels(bars4)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('adjusted_grouped_bar_chart.png', dpi=800, bbox_inches='tight')


#判断所有有的误报事件误报的进程节点数，以uuid为唯一标识符
# cur, connect = init_database_connection()
# sql = """
#             SELECT * FROM subject_node_table;
#         """
# cur.execute(sql)
# rows = cur.fetchall()
# first_column_data = [row[0] for row in rows]
# prenode=pd.read_csv(f"{artifact_dir}/edge_set4_6_50.csv")
# prenode.columns=['srcnode','dstnode','time','loss']
# annode=pd.read_csv(f"{artifact_dir}/annode1.csv")
# annode.columns=['src_uuid','srcnode','dst_uuid','dstnode','time']
# prenode['Exists'] = prenode.merge(####所有警报的节点中攻击的节点
#     annode,
#     on=['srcnode','dstnode','time'],
#     how='left',
#     indicator=True
# )['_merge'] == 'both'
# restp=prenode[prenode['Exists']==False]####所有误报的节点事件
# print(restp.shape)
# tt=set()
# start_timestamp = datetime_to_ns_time_US('2018-04-' + str(6) + ' 00:00:00')
# end_timestamp = datetime_to_ns_time_US('2018-04-' + str(6 + 1) + ' 00:00:00')
# sql = """
#     SELECT * FROM hash2uuid
#     WHERE
#         src_index_id = %s::varchar
#         AND dst_index_id = %s::varchar
#         AND timestamp_rec = %s::bigint
#         AND timestamp_rec > %s::bigint
#         AND timestamp_rec < %s::bigint
#     ORDER BY timestamp_rec;
# """
#
# # 收集所有参数
# for row in restp.itertuples():
#     params = (
#         row.srcnode,
#         row.dstnode,
#         row.time,
#         start_timestamp,
#         end_timestamp
#     )
#     cur.execute(sql,params)
#     results = cur.fetchall()[0]
#     print(results)
#     # 处理结
#     tt.add(results[0])
#     tt.add(results[3])
# def save_set_to_csv(set_data, filename):
#     with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
#         writer = csv.writer(csvfile)
#         # 写入集合元素
#         for item in set_data:
#             writer.writerow([item])
# # 使用
# save_set_to_csv(tt, 'nonn.csv')
# count=0
# for i in tt:
#     if i in first_column_data:
#         count+=1
# print(count)

# prenode=pd.read_csv("nonn.csv")
# prenode.columns=['uuid']
# day=6
# cur, connect = init_database_connection()
# start_timestamp = datetime_to_ns_time_US('2018-04-' + str(6) + ' 00:00:00')
# end_timestamp = datetime_to_ns_time_US('2018-04-' + str(14 + 1) + ' 00:00:00')
# sql = """
#         select * from hash2uuid
#         where
#               timestamp_rec>'%s' and timestamp_rec<'%s'
#                ORDER BY timestamp_rec;
#         """ % (start_timestamp, end_timestamp)
# cur.execute(sql)
# events = cur.fetchall()
# edge_list = list()
# for e in events:
#     if e[2] in include_edge_type:##以uuid为节点的唯一标识符
#         # print(e[0]==str('06222711-395D-11E8-BF66-D9AA8AFF4A69'))
#         edge_list.append((e[0],e[3]))
# G = nx.Graph()
# G.add_edges_from(edge_list)
# attack_node=pd.read_excel(f"{artifact_dir}/sum8.6.xlsx")
# attack_node=list(attack_node['uuid'])
# valid_attackndoe=set(attack_node) & set(G.nodes)
# neig2=set(attack_node)####记录了所有攻击节点的2跳内邻居，包括1跳邻居和攻击节点本身
# neig1=set(attack_node)
# for node in valid_attackndoe:
#     for target,dist in nx.single_source_shortest_path_length(G,node,cutoff=2).items():
#         neig2.add(target)
#     for target, dist in nx.single_source_shortest_path_length(G,node,cutoff=1).items():
#         neig1.add(target)
#     # print(len(neig1),len(neig2))
# pure_hot1=neig1-valid_attackndoe
# pure_attnode=neig2-neig1
# hop0=set()##1跳
# hop1=set()
# hopfp=set()##无关误报
# for i in prenode.itertuples():
#     if i in pure_hot1:##误报事件中有一个是攻击节点，说明是1跳影响的节点，获取的是攻击事件的uuid
#         hop0.add(i)
#     if i in pure_attnode :#2跳误报
#         hop1.add(i)
#     else:#误报事件中与攻击无关/是n跳攻击的邻居，代表与攻击关系不大'7
#         hopfp.add(i)
#     print(len(hop0),len(hop1),len(hopfp))


pdk=pd.read_csv('lossk.csv',header=None,names=['loss'])
pdg=pd.read_csv('lossg.csv',header=None,names=['loss'])

# plt.scatter(range(3791),pdg['loss'][:3791],color='pink',label="lossg1",s=10,alpha=0.5)
# plt.scatter(range(3791),pdk['loss'][:3791],color='blue',label="lossgk1",s=10,alpha=0.5)
# plt.scatter(range(3791),pdg['loss'][3791:],color='green',label="lossg2",s=10,alpha=0.5)
# plt.scatter(range(3791),pdk['loss'][3791:],color='yellow',label="lossk2",s=10,alpha=0.5)
plt.plot([3,934,2484,3790],pdg.iloc[[3,934,2484,3790],[0]],color='red',marker='o',markersize=5,label='1 turn')
plt.plot([3,934,2484,3790],pdk.iloc[[3,934,2484,3790],[0]],color='blue',marker='o',markersize=5,label='2 turn')
plt.plot([4,934,2484,3790],pdg.iloc[[3793,4725,6275,7581],[0]],color='green',marker='o',markersize=5,label='3 turn')
plt.plot([4,934,2484,3790],pdk.iloc[[3793,4725,6275,7581],[0]],color='yellow',marker='o',markersize=5,label='4 turn')
plt.xlabel('batch')
plt.ylabel('loss')
# plt.title('Number of LLM iterations')
plt.legend()
plt.savefig('loss23.png',dpi=800)

# plt.scatter(range(7582),pdg['loss'],color='red',s=10,alpha=0.5)
# plt.scatter(range(7582),pdk['loss'],color='blue',s=10,alpha=0.5)
# plt.savefig('loss_sca.png')

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot([5,10,15,20,30],[1.2309,1.2040,1.1909,1.1834,1.1846], color='red',marker='o',markersize=5,label='loss')
ax1.set_xlabel('rates',size=20)
ax1.set_ylabel('loss',size=20)
ax1.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
ax1.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
ax2 = ax1.twinx()
ax2.plot([5,10,15,20,30],[4605,5494,5646,6286,7917],color='blue',marker='o',markersize=5,label='Runtime')  # 转换为百分比
ax2.set_ylabel('time/s',size=20)
ax2.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
ax2.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
ax1.set_ylim(0, 1.5)
ax2.set_ylim( 0, 8500)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
# font = {'size':15}
# # 如果多张子图的x轴标签相同，为整张图在最底部添加相同的标签
# plt.figtext(x = 0.5, y = 0, s = 'rates', fontdict = font)
# plt.title('The effects of different window overlap rates ', fontsize=20)
plt.savefig('window.png',dpi=800)



fig, ax1 = plt.subplots(figsize=(10, 6))
plt.rcParams['font.size'] = 20
ax1.plot([256,512,1024,1536,2048],[0.8602,0.9019,1.1092,1.1477,1.2603], color='red',marker='o',markersize=5,label='loss')
ax1.set_xlabel('rates',size=20)
ax1.set_ylabel('loss',size=20)
ax1.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
ax1.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
ax2 = ax1.twinx()
ax2.plot([256,512,1024,1536,2048],[5566, 3014,1592,897,835],color='blue',marker='o',markersize=5,label='Runtime')  # 转换为百分比
ax2.set_ylabel('time/s',size=20)
ax2.tick_params(axis='both', which='major', labelsize=14)  # 主刻度标签
ax2.tick_params(axis='both', which='minor', labelsize=14)  # 次刻度标签
ax1.set_ylim(0, 1.5)
ax2.set_ylim( 0, 8500)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
# plt.title('The effects of different window batchsize rates ', fontsize=20)
plt.savefig('batchsize.png',dpi=800)
