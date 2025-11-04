##########################################################################################
# Some of the code is adapted from:
# https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
##########################################################################################

import logging

import numpy as np
import pandas as pd

from kairos_utils import *
from config import *
from model import *
import random
# import openai
import csv
from sklearn.feature_extraction import FeatureHasher
import os
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import time
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
import psutil
import threading
import time
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier


def monitor_resources(interval=0.5):
    """监控 CPU 和内存使用率"""
    global monitoring_data, monitoring
    start_time = time.time()
    while monitoring:
        # 获取 CPU 使用率
        cpu_percent = psutil.cpu_percent(interval=interval)

        # 获取内存使用率
        memory = psutil.virtual_memory()
        memory_percent = memory.percent

        # 记录数据
        current_time = time.time() - start_time
        monitoring_data.append({
            'timestamp': current_time,
            'cpu_usage': cpu_percent,
            'memory_usage': memory_percent
        })

        time.sleep(interval)


# # 存储 CPU 使用率数据
# cpu_usage = []
# timestamps = []
# start_time = None
#
# # 监控函数
# def monitor_cpu():
#     global start_time
#     if start_time is None:
#         start_time = time.time()
#
#     current_time = time.time()
#     cpu_percent = psutil.cpu_percent()
#     cpu_usage.append(cpu_percent)
#     timestamps.append(current_time - start_time)

# Setting for logging
logger = logging.getLogger("training_logger")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'training.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

OVERLAP_RATIO = 0  # 重叠率，可调整 (0.0-1.0)


def create_overlapping_windows(data, window_size, overlap_ratio=OVERLAP_RATIO):
    """创建重叠窗口的数据批次"""
    windows = []
    step_size = int(window_size * (1 - overlap_ratio))  # 计算步长

    num_events = data.num_events
    if num_events <= window_size:
        # 如果数据量小于窗口大小，直接返回整个数据
        return [data]

    # 创建重叠窗口
    for start in range(0, num_events - window_size + 1, step_size):
        end = start + window_size
        #print(data.t[start])
        window_data = TemporalData(
            src=data.src[start:end],
            dst=data.dst[start:end],
            t=data.t[start:end],
            msg=data.msg[start:end]
        ).to(device)
        windows.append(window_data)
    print(len(windows))

    return windows


def train(lossr, train_data, memory, gnn, link_pred, optimizer, neighbor_loader, w_db):
    memory.train()
    gnn.train()
    link_pred.train()

    total_loss = 0
    processed_events = 0
    # start_time = time.time()

    # 存储监控数据
    global monitoring,monitoring_data
    monitoring_data = []
    monitoring = True
    # 启动监控线程
    monitor_thread = threading.Thread(target=monitor_resources)
    monitor_thread.daemon = True
    monitor_thread.start()


    # 创建重叠窗口
    windows = create_overlapping_windows(train_data, BATCH, OVERLAP_RATIO)

    for window in windows:
        memory.reset_state()  # 每个窗口开始时重置内存状态
        neighbor_loader.reset_state()  # 每个窗口开始时重置邻居加载器

        # 处理当前窗口内的所有事件
        for batch in window.seq_batches(batch_size=BATCH):
            optimizer.zero_grad()

            src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg

            n_id = torch.cat([src, pos_dst]).unique()
            n_id, edge_index, e_id = neighbor_loader(n_id)

            weight = find_weight(n_id, edge_index, w_db)
            weight = torch.Tensor(weight).reshape(-1, 1).to(device=device)

            assoc[n_id] = torch.arange(n_id.size(0), device=device)

            z, last_update = memory(n_id)
            msg_e = window.msg[e_id] * weight
            z = gnn(z, last_update, edge_index, window.t[e_id], msg_e)
            pos_out = link_pred(z[assoc[src]], z[assoc[pos_dst]])
            y_pred = torch.cat([pos_out], dim=0)

            y_true = []
            for m in msg:
                l = tensor_find(m[node_embedding_dim:-node_embedding_dim], 1) - 1
                y_true.append(l)

            y_true = torch.tensor(y_true).to(device=device)
            y_true = y_true.reshape(-1).to(torch.long).to(device=device)

            loss = criterion(y_pred, y_true)

            memory.update_state(src, pos_dst, t, msg)
            neighbor_loader.insert(src, pos_dst)

            loss.backward()
            optimizer.step()
            memory.detach()

            total_loss += float(loss) * batch.num_events
            lossr.append(loss.item())
            processed_events += batch.num_events
            # monitor_cpu()

    # print(f"训练耗时: {time.time() - start_time:.2f}秒")
    # print(f"平均 CPU 使用率: {np.mean(cpu_usage):.2f}%")
    # print(f"最大 CPU 使用率: {np.max(cpu_usage):.2f}%")

    monitoring = False
    monitor_thread.join()

    # 转换为 DataFrame
    df = pd.DataFrame(monitoring_data)

    # 分析结果
    print(f"平均 CPU 使用率: {df['cpu_usage'].mean():.2f}%")
    print(f"最大 CPU 使用率: {df['cpu_usage'].max():.2f}%")
    print(f"平均内存使用率: {df['memory_usage'].mean():.2f}%")
    print(f"最大内存使用率: {df['memory_usage'].max():.2f}%")



    return total_loss / processed_events if processed_events > 0 else 0

def load_train_data():
    # graph_4_2 = torch.load(graphs_dir + "/graph_4_2.TemporalData.simple").to(device=device)
    # graph_4_3 = torch.load(graphs_dir + "/graph_4_3.TemporalData.simple").to(device=device)
    graph_4_4 = torch.load(graphs_dir + "/graph_4_4.TemporalData.simple").to(device=device)
    return [graph_4_4]
    # return [graph_4_3, graph_4_4]

def init_models(node_feat_size):
    # 将图的特征嵌入到TGN中
    memory = TGNMemory(
        max_node_num,
        node_feat_size,
        node_state_dim, # 节点状态维度，捕获节点领域随时间的变化
        time_dim,
        message_module=IdentityMessage(node_feat_size, node_state_dim, time_dim),
        aggregator_module=LastAggregator(),
    ).to(device)

    gnn = GraphAttentionEmbedding(
        in_channels=node_state_dim,
        out_channels=edge_dim,
        msg_dim=node_feat_size,
        time_enc=memory.time_enc,
    ).to(device)

    out_channels = len(include_edge_type)
    link_pred = LinkPredictor(in_channels=edge_dim, out_channels=out_channels).to(device)     # 解码

    optimizer = torch.optim.Adam(
        set(memory.parameters()) | set(gnn.parameters())
        | set(link_pred.parameters()), lr=lr, eps=eps, weight_decay=weight_decay)

    neighbor_loader = LastNeighborLoader(max_node_num, size=neighbor_size, device=device)

    return memory, gnn, link_pred, optimizer, neighbor_loader


def find_way(rows,n_id,edge_index,event):
    if edge_index.size()[1]!=0:
        t,c=torch.sort(edge_index,dim=1,descending=False)
        d=t
        for i in range(c.size()[1]):
            d[1][i]=edge_index[1][c[0][i]]#d是排好序的edge_index
        dict={}
        tmp=d[0][0]
        p=[(n_id[tmp].item(),rows[n_id[tmp]][2])]
        for j in range(event.size()[0]):
            if d[0][j]==tmp:
                dst=(n_id[d[1][j]].item(),rows[n_id[d[1][j]]][2])
                edge = edge_type[tensor_find(event[j][node_embedding_dim:-node_embedding_dim], 1) - 1]
                p.append(edge)
                p.append(dst)#目标节点
            else:
                dict[(n_id[tmp].item(),rows[n_id[tmp]][2])]=p
                p=[(n_id[d[0][j]].item(),rows[n_id[d[0][j]]][2])]
                tmp=d[0][j]
                dst = (n_id[d[1][j]].item(),rows[n_id[d[1][j]]][2])
                edge = edge_type[tensor_find(event[j][node_embedding_dim:-node_embedding_dim], 1) - 1]
                p.append(edge)
                p.append(dst)  # 目标节点
        return dict
    else:
        return {}
def make_context(node, paths):
    node_name = node[1]
    node_id=node[0]
    # node_type_list = [set(), set()]
#     for n, t in n_result.items():
#         if t == 'benign':
#             node_type_list[0].add(n[1])
#         else:
#             node_type_list[1].add(n[1])
#
#     if len(node_type_list[0]) != 0 and len(node_type_list[1]) != 0:
#         p = """Currently known """ + str(node_type_list[0]) + """ is benign, """ + str(node_type_list[1]) + """ is malicious. """ + """Now the underlying system has a node '""" + node_name + """' which is involved in the following system interactions:
# """
#     elif len(node_type_list[0]) == 0 and len(node_type_list[1]) != 0:
#         p = """Currently known """ + str(node_type_list[1]) + """ is malicious. """ + """Now the underlying system has a node '""" + node_name + """' which is involved in the following system interactions:
# """
#     elif len(node_type_list[0]) != 0 and len(node_type_list[1]) == 0:
#         p = """Currently known """ + str(node_type_list[0]) + """ is benign. """ + """Now the underlying system has a node '""" + node_name + """' which is involved in the following system interactions:
# """
#     else:
    p = """Now the underlying system has a node '""" + node_name + """with ID'""" + str(node_id) + """' which is involved in the following system interactions:
"""
    # for pp in paths:
    #     p += str(pp) + '\n'
    p+=str(paths)+'\n'

    p += """Based on the above information please help me find the specific neighbors of node'""" + node_name + """' ,nodes include files, processes, and sockets，Combined with the significance of nodes in system activities, list the id and weight of each neirghbor,the value of weight is between 0 and 1，Only the neighbor id and the corresponding weight are outputed, and the reason is not explained."""

    return p



def make_prompt():
    # if epoch % 10 == 0 or epoch == 1:
    c = """A cyberattack event has occurred on a current host, and you are a network security expert who can determine whether target node is malicious or benign based on the log information (path information). Event abbreviations are mapped as: {"EVENT_WRITE": "WR", "EVENT_READ": "RD", "EVENT_CLOSE": "CE", "EVENT_OPEN": "OP", "EVENT_EXECUTE": "EX", "EVENT_SENDTO": "ST", "EVENT_RECVFROM": "RF"}.
"""
    # c = """A cyberattack event has occurred on a current host, and you are a network security expert who can determine whether target node is malicious or benign based on the log information (path information). Event abbreviations are mapped as: {"EVENT_WRITE": "WR", "EVENT_READ": "RD", "EVENT_MMAP": "MP", "EVENT_SENDTO": "ST", "EVENT_RECVFROM": "RF", "EVENT_EXECUTE": "EX", "EVENT_FORK": "FR"}.
    # Here are some path-level event messages on this host for you to make a sound judgment: """
    # else:
    #     c = """Using the following hints, help me determine if the target node is malicious."""

    # for p in path_prompt:
    #     c += '\n' + p
    return c

# def cosine_similarity(vec1, vec2):
#     dot_product = np.dot(vec1,vec2)  # 向量点积
#     norm_vec1 = np.linalg.norm(vec1)  # 向量1的范数
#     norm_vec2 = np.linalg.norm(vec2)  # 向量2的范数
#     similarity = dot_product / (norm_vec1 * norm_vec2)  # 余弦相似度公式
#     return similarity

#设计一种新节点的权重计算方法：根据节点相似度来比较
def find_weight(n_id,edge_index,w_db):  #传入邻居边
    # prompt = make_prompt()
    # context = make_context(node, path)
    # print(prompt)
    # print(context)
    # print('-'*100)
    # response = chat(prompt, context)
    # print(response)
    weight=[]
    # t=edge_index.shape-
    if edge_index.shape[1]==0:
        return []
    else:
        for i in range(edge_index.shape[1]):
            # t1=n_id[edge_index[0][i]].item()
            # t2=w_db.keys()
            if n_id[edge_index[0][i]].item() in w_db.keys():#nid就是
                weight.append(w_db[n_id[edge_index[0][i]].item()])
            else:
                # FH_string = FeatureHasher(n_features=10, input_type="string")
                # t1=[row[n_id[edge_index[0][i]].item()][2]]
                # vec_1 = FH_string.transform(t1).toarray()
                tmp=[]
                for j in w_db.keys():
                #     aa=row[j][2]
                #     vec_2=FH_string.transform([row[j][2]]).toarray()
                #     cosv = cosine_similarity(np.array(vec_1[0]),np.array(vec_2[0]))
                    tmp.append(node2higvec[j])
                    # if cosv != np.nan:
                    #     tmp.append(cosv)
                cosv = cosine_similarity([node2higvec[n_id[edge_index[0][i]].item()]], tmp)
                # print(cosv)
                index=np.nanargmax(cosv)
                max=np.max(cosv)
                wei_tmp=list(w_db.values())[index]*random.uniform((1-(1-max)*0.1)*100,(1+(1-max)*0.1)*100)/100
                if len(w_db.keys())<200:
                    if wei_tmp>0.0001:#权重小的去掉
                        w_db[n_id[edge_index[0][i]].item()] = wei_tmp
                weight.append(wei_tmp)

    return weight

def readFromcsv(filename):
    data = []
    dic_from_csv={}
    with open(filename, newline='') as csvfile:
        csvreader = csv.reader(csvfile)
        for row in csvreader:
            if row[0]!='node_id':
                dic_from_csv[int(row[0])]=float(row[1])
    return dic_from_csv


if __name__ == "__main__":
    logger.info("Start logging.")

    # cur, _ = init_database_connection()

    # Load data for training
    # 2、3、4这几天的数据拿去训练
    train_data = load_train_data()
    w_db=readFromcsv('w_dball2.csv')
    # w_db = readFromcsv('theia_weig.csv')
    lossr=[]
    node2higvec = torch.load(artifact_dir + "node2higvec", map_location=device)

    # Initialize the models and the optimizer
    node_feat_size = train_data[0].msg.size(-1)
    memory, gnn, link_pred, optimizer, neighbor_loader = init_models(node_feat_size=node_feat_size)

    # train the model
    for epoch in tqdm(range(1, epoch_num+1)):
        for g in train_data:

            loss = train(
                lossr,
                train_data=g,
                memory=memory,
                gnn=gnn,
                link_pred=link_pred,
                optimizer=optimizer,
                neighbor_loader=neighbor_loader,
                w_db=w_db
            )
            logger.info(f'  Epoch: {epoch:02d}, Loss: {loss:.4f}')


    # Save the trained model
    # model = [memory, gnn, link_pred, neighbor_loader]
    # df=pd.DataFrame.from_dict(w_db,orient='index',columns=['values'])
    # df.to_csv("w_dball2.csv",header=False)
    # with open('lossg.csv', 'w', encoding='utf-8') as f:
    #     for item in lossr:
    #         f.write(f"{item}\n")
    #
    # x=range(len(lossr))
    # plt.plot(x, lossr)
    # plt.savefig('my_plot.png')

    # os.system(f"mkdir -p {models_dir}")
    # torch.save(model, f"{models_dir}/models_c_theia.pt")
