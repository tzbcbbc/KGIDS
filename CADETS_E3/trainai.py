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
import openai
import csv
from sklearn.feature_extraction import FeatureHasher
import os
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Setting for logging
logger = logging.getLogger("training_logger")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'training.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

openai.api_key = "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"
def chat(prompt, context):
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": prompt},  # 提示信息
            {"role": "user", "content": context}      # 用户问题
        ],
        temperature=0.5
    )
    answer = response.choices[0].message['content']
    return answer

def train(lossr,train_data,
          memory,
          gnn,
          link_pred,
          optimizer,
          neighbor_loader,
          w_db
          ):
    memory.train()
    gnn.train()
    link_pred.train()

    memory.reset_state()  # Start with a fresh memory.
    neighbor_loader.reset_state()  # Start with an empty graph.
    sql = "select * from node2id ORDER BY index_id;"
    cur.execute(sql)
    rows = cur.fetchall()

    total_loss = 0
    for batch in tqdm(train_data.seq_batches(batch_size=BATCH)):
        optimizer.zero_grad()

        src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg
        # print("1111",src.size())
        # print(pos_dst)

        n_id = torch.cat([src, pos_dst]).unique()
        n_id, edge_index, e_id = neighbor_loader(n_id)
        result_path=find_way(rows,n_id,edge_index,train_data.msg[e_id])#最后这个batch的所有事件
        # print(result_path)
        weg=[]#用来记录当前batch的每个事件权重
        weight={}#初始化当前batch的权重，后续需要进行重新计算
        # src_dst_dict= {}
        nodes_list={}#用来记录当前新生成的节点和权重
        if result_path!={}:
            nodes_list = find_weight(result_path.values()).split('\n')
            # for key,value in result_path.items():
            #         nodes_dict = {}
            #     # if key==(3, '/etc/libmap.conf'):
            #     #对应节点和权重，由于后续输入网络的边可能存在重复，因此需要对weight重新进行整理（按照输入边的个数）
            #         nodes_list=find_weight(key,value).split('\n')
            # for node in nodes_list:
            #     t=node.split(',')
            #     # 提取节点路径和权重
            #     node_path = t[0].strip().replace("(", "").strip().strip("'")
            #     weight = float(t[1].replace(")", "").strip().strip("'"))
            #     nodes_dict[node_path] = weight#所有节点的权重，但是不是边的顺序
            # src_dst_dict[key[0]]=nodes_dict
        # print(nodes_list)
        if nodes_list!={}:
            for key,value in nodes_list:
                if key in weight.keys():
                    weight[key]=max(weight[key],nodes_list[key])
                    nodes_list[key]=weight[key]#如果存在，则取新旧两个值的高值
                else:
                    weight[key]=nodes_list[key]#如果不存在则新加入节点和权重
        for dst in range(edge_index.size()[1]):
            wg=nodes_list[n_id[edge_index[0][dst]].item()]*nodes_list[n_id[edge_index[1][dst]].item()]#边的权重是源节点和目标节点的乘积
            weg.append(wg)
        # weight=find_weight(n_id,edge_index,w_db)
        weg=torch.Tensor(weg).reshape(-1,1).to(device=device)

        assoc[n_id] = torch.arange(n_id.size(0), device=device)
        # print(assoc)
        # Get updated memory of all nodes involved in the computation.
        z, last_update = memory(n_id)   # 状态更新，状态这个应该和TGN有关,当前内存状态和最近更新时间
        # train_data.msg[e_id]=train_data.msg[e_id]*random_floats
        msg_e=train_data.msg[e_id]*weg#更新所有当前所有嵌入值
        z = gnn(z, last_update, edge_index, train_data.t[e_id], msg_e)   # 编码
        pos_out = link_pred(z[assoc[src]], z[assoc[pos_dst]])    # 边预测，解码
        y_pred = torch.cat([pos_out], dim=0)
        y_true = []
        for m in msg:
            l = tensor_find(m[node_embedding_dim:-node_embedding_dim], 1) - 1
            y_true.append(l)
        # GT
        y_true = torch.tensor(y_true).to(device=device)
        y_true = y_true.reshape(-1).to(torch.long).to(device=device)

        loss = criterion(y_pred, y_true)

        # Update memory and neighbor loader with ground-truth state.
        memory.update_state(src, pos_dst, t, msg)
        neighbor_loader.insert(src, pos_dst)

        loss.backward()
        optimizer.step()
        memory.detach()
        total_loss += float(loss) * batch.num_events
        lossr.append(loss.item())
    return total_loss / train_data.num_events

def load_train_data():
    graph_4_2 = torch.load(graphs_dir + "/graph_4_2.TemporalData.simple").to(device=device)
    # graph_4_3 = torch.load(graphs_dir + "/graph_4_3.TemporalData.simple").to(device=device)
    # graph_4_4 = torch.load(graphs_dir + "/graph_4_4.TemporalData.simple").to(device=device)
    return [graph_4_2]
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
        d=t#排序后的张量【1，2，3，4】，但是只排序了src的顺序，没有把整条边进行移动。所以需要对边进行重新移动。
        for i in range(c.size()[1]):
            d[1][i]=edge_index[1][c[0][i]]#d是排好序的edge_index
        dict={}
        tmp=d[0][0]#第一个src
        p=[(n_id[tmp].item(),rows[n_id[tmp]][2])]#id和对应的name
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
def make_context(paths):
    # node_name = node[1]
    # node_id=node[0]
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
    p = """Now the underlying system has edges which is involved in the following system interactions:
"""
    # for pp in paths:
    #     p += str(pp) + '\n'
    p+=str(paths)+'\n'

    p += """Based on the above information please give me the weights of nodes,nodes include files, processes, and sockets，Combined with the significance of nodes in system activities, list the id and weight of each node,the value of weight is between 0 and 1，Only the neighbor id and the corresponding weight are outputed such as "'(198238, 0.5) \n (198240, 0.3)'", and the reason is not explained."""

    return p



def make_prompt():
    # if epoch % 10 == 0 or epoch == 1:
    c = """A cyberattack event has occurred on a current host, and you are a network security expert who can determine whether target node is malicious or benign based on the log information (path information). Event abbreviations are mapped as: {"EVENT_WRITE": "WR", "EVENT_READ": "RD", "EVENT_CLOSE": "CE", "EVENT_OPEN": "OP", "EVENT_EXECUTE": "EX", "EVENT_SENDTO": "ST", "EVENT_RECVFROM": "RF"}.
"""
    #当前主机发生了网络攻击事件，您是一位网络安全专家，可以根据日志信息（路径信息）判断目标节点是恶意的还是良性的。事件缩写映射为：{"EVENT_WRITE": "WR", "EVENT_READ": "RD", "EVENT_CLOSE": "CE", "EVENT_OPEN": "OP", "EVENT_EXECUTE": "EX", "EVENT_SENDTO": "ST", "EVENT_RECVFROM": "RF"}.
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
def find_weight(path):  #传入邻居边
    prompt = make_prompt()
    context = make_context(path)
    print(prompt)
    print(context)
    print('-'*100)
    response = chat(prompt, context)
    print(response)
    nodes_list = response.split('\n')
    weight=[]#是最终的节点权重，需要经过重合计算
    nodes_dict = {}
    for node in nodes_list:
        t = node.split(',')
        # 提取节点路径和权重
        node_path = t[0].strip().replace("(", "").strip().strip("'")
        weight = float(t[1].replace(")", "").strip().strip("'"))
        nodes_dict[node_path] = weight  #所有节点的权重，但是不是边的顺序
    # t=edge_index.shape-
    # if edge_index.shape[1]==0:
    #     return []
    # else:
    #     for i in range(edge_index.shape[1]):
    #         # t1=n_id[edge_index[0][i]].item()
    #         # t2=w_db.keys()
    #         if n_id[edge_index[0][i]].item() in w_db.keys():#nid就是
    #             weight.append(w_db[n_id[edge_index[0][i]].item()])
    #         else:
    #             # FH_string = FeatureHasher(n_features=10, input_type="string")
    #             # t1=[row[n_id[edge_index[0][i]].item()][2]]
    #             # vec_1 = FH_string.transform(t1).toarray()
    #             tmp=[]
    #             for j in w_db.keys():
    #             #     aa=row[j][2]
    #             #     vec_2=FH_string.transform([row[j][2]]).toarray()
    #             #     cosv = cosine_similarity(np.array(vec_1[0]),np.array(vec_2[0]))
    #                 tmp.append(node2higvec[j])
    #                 # if cosv != np.nan:
    #                 #     tmp.append(cosv)
    #             cosv = cosine_similarity([node2higvec[n_id[edge_index[0][i]].item()]], tmp)
    #             # print(cosv)
    #             index=np.nanargmax(cosv)
    #             max=np.max(cosv)
    #             wei_tmp=list(w_db.values())[index]*random.uniform((1-(1-max)*0.1)*100,(1+(1-max)*0.1)*100)/100
    #             if len(w_db.keys())<200:
    #                 if wei_tmp>0.0001:#权重小的去掉
    #                     w_db[n_id[edge_index[0][i]].item()] = wei_tmp
    #             weight.append(wei_tmp)

    return nodes_dict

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

    cur, _ = init_database_connection()

    # Load data for training
    # 2、3、4这几天的数据拿去训练
    train_data = load_train_data()
    w_db=[]
    # w_db=readFromcsv('w_dball2.csv')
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
    with open('lossai1.csv', 'w', encoding='utf-8') as f:
        for item in lossr:
            f.write(f"{item}\n")

    x=range(len(lossr))
    plt.plot(x, lossr)
    plt.savefig('plotai.png')

    # os.system(f"mkdir -p {models_dir}")
    # torch.save(model, f"{models_dir}/models_c_theia.pt")
