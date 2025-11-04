import logging
from time import process_time_ns

import torch

from kairos_utils import *
from config import *
import pandas as pd
import numpy as np
import csv

# Setting for logging
logger = logging.getLogger("anomalous_nodeuuid")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'anomalous_node.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)



def cal_anomaly_loss(edge_set,node_set,loss_list, edge_list):
    if len(loss_list) != len(edge_list):
        print("error!")
        return 0
    
    count = 0
    loss_sum = 0
    # loss_std = std(loss_list)
    # loss_mean = mean(loss_list)
    #
    # thr = loss_mean + 3.5 * loss_std
    # print(thr)
    thr=5.5#5.5不行，

    # logger.info(f"thr:{thr}")
    # print("thr:", thr)
    # t_node = [
    #     #'198312',#imapd
    #     '198244',#losf
    #     '33'#/dev/tty
    # ]

    for i in range(len(loss_list)):
        # if loss_list[i] > thr and edge_list[i][0]  not in t_node and edge_list[i][1] not in t_node:
        if loss_list[i] > thr:
            count += 1
            src_node = edge_list[i][0]
            dst_node = edge_list[i][1]
            loss_sum += loss_list[i]

            node_set.add(src_node)
            node_set.add(dst_node)
            edge_set.append([edge_list[i][0] , edge_list[i][1],edge_list[i][2]])

    if count == 0:
        result=0
    else:
        result = loss_sum / count

    return count, result, node_set, edge_set


def anomalous_queue_construction(graph_dir_path):
    file_list = []
    file_path = artifact_dir + "graph_4_10/"
    file_l = os.listdir(file_path)
    for i in file_l:
        file_list.append(file_path + i)

    file_path = artifact_dir + "graph_4_12/"
    file_l = os.listdir(file_path)
    for i in file_l:
        file_list.append(file_path + i)

    index_count = 0
    edge_set =list()
    node_set = set()#所有异常节点的不重复数
    for f_path in sorted(file_list):
        # logger.info("**************************************************")
        # logger.info(f"Time window: {f_path}")

        f = open(f"{f_path}")
        edge_loss_list = []
        edge_list = []
        # logger.info(f'Time window index: {index_count}')
        # print('index_count:', index_count)

        # Figure out which nodes are anomalous in this time window
        for line in f:
            l = line.strip()
            jdata = eval(l)
            edge_loss_list.append(jdata['loss'])
            edge_list.append([str(jdata['srcnode']), str(jdata['dstnode']),str(jdata['time'])])
        count, loss_avg, node_set, edge_set = cal_anomaly_loss(edge_set,node_set,edge_loss_list, edge_list)
        # current_tw['name'] = f_path
        # current_tw['loss'] = loss_avg
        # current_tw['index'] = index_count
        # current_tw['nodeset'] = node_set


        index_count += 1

        # print(f_path, "  ", loss_avg, " count:", count, " percentage:", count / len(edge_list), " node count:",
        #       len(node_set), " edge count:", len(edge_set))
        # logger.info(f"Average loss: {loss_avg}")
        print(len(node_set))
    # print(['198340','213957','1523029384976142609'] in edge_set)
    pd.DataFrame(edge_set).to_csv(f"{artifact_dir}edge_set4_10x.csv", index=False)


        # logger.info(f"Percentage of anomalous edges: {count / len(edge_list)}")
        # logger.info(f"Anomalous node count: {len(node_set)}")
        # logger.info(edge_set)
        # logger.info("**************************************************")

    return 1
def readFromcsv(filename):
    dic_from_csv={}
    with open(filename, newline='') as csvfile:
        csvreader = csv.reader(csvfile)
        print(csvreader)
        for row in csvreader:
            if row[0]!='node_id':
                dic_from_csv[int(row[0])]=float(row[1])
    return dic_from_csv

# history_list = anomalous_queue_construction(
#         graph_dir_path=f"{artifact_dir}graph_4_10/"
#     )

day=10
cur, connect = init_database_connection()
start_timestamp = datetime_to_ns_time_US('2018-04-' + str(day) + ' 00:00:00')
end_timestamp = datetime_to_ns_time_US('2018-04-' + str(14+ 1) + ' 00:00:00')
sql = """
        select * from hash2uuid
        where
              timestamp_rec>'%s' and timestamp_rec<'%s'
               ORDER BY timestamp_rec;
        """ % (start_timestamp, end_timestamp)
cur.execute(sql)
events = cur.fetchall()
edge_list = list()
for e in events:
    if e[2] in include_edge_type:##以uuid为节点的唯一标识符
        # print(e[0]==str('06222711-395D-11E8-BF66-D9AA8AFF4A69'))
        edge_list.append((e[0],e[3]))
G = nx.Graph()
G.add_edges_from(edge_list)
attack_node=pd.read_excel(f"{artifact_dir}/sum1.xlsx")
attack_node=list(attack_node['uuid'])
valid_attackndoe=set(attack_node) & set(G.nodes)
neig2=set(attack_node)####记录了所有攻击节点的2跳内邻居，包括1跳邻居和攻击节点本身
neig1=set(attack_node)
for node in valid_attackndoe:
    for target,dist in nx.single_source_shortest_path_length(G,node,cutoff=2).items():
        neig2.add(target)
    for target, dist in nx.single_source_shortest_path_length(G,node,cutoff=1).items():
        neig1.add(target)
    # print(len(neig1),len(neig2))
pure_attnode=neig2-neig1




# cur, connect = init_database_connection()
# 
# node_set = set()
# 
# edge = pd.read_csv(f"{artifact_dir}/edge_set4_6.csv",names=['src_index_id', 'dst_index_id', 'timestamp_rec']).iloc[10000:]
# print(edge)
# 
# uuidedge =list()
# # 迭代每一行数据
# sql = """
# SELECT * FROM hash2uuid
# WHERE
#     src_index_id = %s::varchar
#     AND dst_index_id = %s::varchar
#     AND timestamp_rec = %s::bigint;
# """
# 
# for i in edge.itertuples(index=False):
# 
#     params = (
#         str(i.src_index_id),  # 转为字符串
#         str(i.dst_index_id),  # 转为字符串
#         int(i.timestamp_rec)  # 转为整数
#     )
# 
#     try:
#         cur.execute(sql, params)
#         rows = cur.fetchall()
#         print(rows)
#         node_set.add(rows[0][0])
#         node_set.add(rows[0][3])
#         uuidedge.append([rows[0][0],rows[0][3]])
#     except psycopg2.Error as e:
#         print(f"查询错误: {e}")
#         conn.rollback()
# 
# 
# pd.DataFrame(uuidedge).to_csv(f"{artifact_dir}/edgeuuid_2.csv", index=False)
# print(len(node_set))
# logger.info(node_set)

###############
prenode=pd.read_csv(f"{artifact_dir}edge_set4_10x.csv")
prenode.columns=['srcnode','dstnode','time']
# condition = (
#     (prenode['srcnode'] == 198373) &
#     (prenode['dstnode'] == 198263) &
#     (prenode['time'] == 1523028967586155151)
# )
#
# 获取匹配行
# resultt = prenode.loc[condition]
# print(resultt)
# print(prenode.dtypes)
annode=pd.read_csv(f"{artifact_dir}annode1.csv")
annode.columns=['src_uuid','srcnode','dst_uuid','dstnode','time']
# print(annode.dtypes)
# condition = (
#     (annode['src_uuid'] == '397695B1-39B0-11E8-BF66-D9AA8AFF4A69') &
#     (annode['srcnode'] == 198373) &
#     (annode['dst_uuid'] == '395631CB-39B0-11E8-BF66-D9AA8AFF4A69') &
#     (annode['dstnode'] == 198263) &
#     (annode['time'] == 1523028967586155151)
# )
#
# # 获取匹配行
# result = annode.loc[condition]
# print(result)
#
annode['Exists'] = annode.merge(
    prenode,
    on=['srcnode','dstnode','time'],
    how='left',
    indicator=True
)['_merge'] == 'both'

res=annode[annode['Exists']==True]
print(res.shape)

prenode['Exists'] = prenode.merge(####所有警报的节点中攻击的节点
    annode,
    on=['srcnode','dstnode','time'],
    how='left',
    indicator=True
)['_merge'] == 'both'
restp=prenode[prenode['Exists']==False]####所有误报的节点
print(restp.head(2))
sum=pd.read_excel(f"{artifact_dir}/sum1.xlsx")
anuuid=list(sum['uuid'])
# print(anuuid)
# hop0=0
# hop1=0
# hopfp=0
# cur, connect = init_database_connection()
# for i in restp.itertuples():
#     print(i)
#     sql = """
#             SELECT * FROM hash2uuid
#             WHERE
#             src_index_id = %s::varchar
#             AND dst_index_id = %s::varchar
#             AND timestamp_rec = %s::bigint;
#         """
#
#     cur.execute(sql, (str(i.srcnode),str(i.dstnode),i.time))
#     rows = cur.fetchall()[0]
#     # print(type(rows[0]),type(anuuid[0]))
#     if rows[0] in anuuid  or rows[3] in anuuid:##误报事件中有一个是攻击节点，说明是1跳影响的节点
#         hop0+=1
#     if rows[3] in pure_attnode or rows[0] in pure_attnode:
#         hop1+=1
#     else:#误报事件中与攻击无关/是n跳攻击的邻居，代表与攻击关系不大
#         hopfp+=1
#     print(hop0,hop1,hopfp)

hop0=set()##1跳
hop0_e=0
hop1=set()
hop1_e=0
hopfp=set()##无关误报
hopfp_e=0
cur, connect = init_database_connection()
#判断是不是进程节点
for i in restp.itertuples():
    print(i)
    sql = """
            SELECT * FROM hash2uuid
            WHERE
            src_index_id = %s::varchar
            AND dst_index_id = %s::varchar
            AND timestamp_rec = %s::bigint;
        """

    cur.execute(sql, (str(i.srcnode),str(i.dstnode),i.time))
    rows = cur.fetchall()[0]
    # print(type(rows[0]),type(anuuid[0]))
    if rows[0] in anuuid  or rows[3] in anuuid:##误报事件中有一个是攻击节点，说明是1跳影响的节点，获取的是攻击事件的uuid
        if rows[0] in anuuid:
            hop0.add(rows[3])
        else:
            hop0.add(rows[0])
        hop0_e+=1
    if rows[3] in pure_attnode or rows[0] in pure_attnode:#2跳误报
        if rows[0] in pure_attnode:
            hop1.add(rows[0])
        if rows[3] in pure_attnode:
            hop1.add(rows[3])
        hop1_e+=1
    else:#误报事件中与攻击无关/是n跳攻击的邻居，代表与攻击关系不大'7
        hopfp.add(rows[3])
        hopfp.add(rows[0])
        hopfp_e+=1
    print(len(hop0),len(hop1),len(hopfp),hop0_e,hop1_e,hopfp_e)

# prenode['Exists'] = prenode.merge(
#     annode,
#     on=['srcnode','dstnode','time'],
#     how='left',
#     indicator=True
# )['_merge'] == 'both'
#
# res=prenode[prenode['Exists']==True]
# print(res.shape)
# condition = (
#     (annode['src_uuid'] == '397695B1-39B0-11E8-BF66-D9AA8AFF4A69') &
#     (annode['srcnode'] == 198373) &
#     (annode['dst_uuid'] == '395631CB-39B0-11E8-BF66-D9AA8AFF4A69') &
#     (annode['dstnode'] == 198263) &
#     (annode['time'] == 1523028967586155151)
# )
#
# # 获取匹配行
# result = annode.loc[condition]
# print(result)
# print(resultt['srcnode'].values==result['srcnode'].values,resultt['dstnode'].values==result['dstnode'].values,resultt['time'].values==result['time'].values)
# tt=set()
# for row in res.itertuples():
#     tt.add(row.src_uuid)
#     tt.add(row.dst_uuid)
#
# df = pd.DataFrame(list(tt), columns=['uuid'])
#
# sum=pd.read_excel(f"{artifact_dir}sum1.xlsx")
# sum.columns=['uuid','path','index']
# # print(sum)
#
# sum['exist']=sum.merge(
#     df,
#     on=['uuid'],
#     how='left',
#     indicator=True
# )['_merge'] == 'both'
#
# sum.to_csv(f"{artifact_dir}prenode_resx.csv", index=False)





