##########################################################################################
# Some of the code is adapted from:
# https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
##########################################################################################

import logging

import torch
from kairos_utils import *
from config import *
from model import *
import csv
import random
from sklearn.metrics.pairwise import cosine_similarity

# Setting for logging
logger = logging.getLogger("reconstruction_logger")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'reconstruction.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
from sklearn.feature_extraction import FeatureHasher

OVERLAP_RATIO = 1024  # 重叠率，可调整 (0.0-1.0)

def create_overlapping_windows(datat,data, window_size, overlap_ratio=OVERLAP_RATIO):#windowsize等于batch
    """创建重叠窗口的数据批次"""
    windows = []
    step_size = 1024  # 计算步长

    num_events = data.num_events
    print(step_size,num_events)
    if num_events <= window_size:
        # 如果数据量小于窗口大小，直接返回整个数据
        return [data]

    # for start in range(0, num_events - window_size + 1, step_size):
    #     end = start + window_size
    #     #构造模仿数据
    #     # print(data.t[start].item())
    #     if data.t[start].item() == 1523028754576156046:#t是经过loss排序的，所以窗口的第一个节点t不是正确的
    #         # print(data.src[start:end],data.dst[start:end],data.t[start:end])
    #         # print('3'*100)
    #         src1 = torch.hstack([data.src[start],datat.src[0]])
    #         dst1 =torch.hstack([data.dst[start],datat.dst[0]])
    #         t1 = torch.hstack([data.t[start],data.t[start]])
    #         msg1 = torch.stack([data.msg[start],datat.msg[0]])
    #         # print(msg1)
    #         src2 = torch.Tensor()
    #         dst2 = torch.Tensor()
    #         t2 =torch.Tensor()
    #         msg2 =torch.Tensor(0,39)
    #
    #         # print(data.msg[start:end])
    #         # tt1=torch.stack([data.src[start:end],data.dst[start:end],data.msg[start:end],data.t[start:end]],dim=1)
    #         # tt2=torch.stack([datat.src[0:window_size],datat.dst[0:window_size],datat.msg[0:window_size],data.t[start:end]],dim=1)
    #         # tt=torch.stack([tt1,tt2],dim=0)
    #         # print(tt.shape)
    #         # print(data.src[start:start+10],data.dst[start:start+10])
    #         # print(tt[:,0])
    #         for i in range(1, 512):
    #             # print(src1,data.src[start + i],datat.src[i])
    #             src1=torch.hstack([src1,data.src[start + i],datat.src[i]])
    #             dst1=torch.hstack([dst1,data.dst[start + i],datat.dst[i]])
    #             t1=torch.hstack([t1,data.t[start + i],data.t[start+i]])
    #             msg1=torch.vstack([msg1,data.msg[start + i],datat.msg[i]])
    #
    #         for i in range(512,1024):
    #             src2 = torch.hstack([src2, data.src[start + i],datat.src[i]])
    #             dst2 = torch.hstack([dst2, data.dst[start + i],datat.dst[i]])
    #             t2 = torch.hstack([t2, data.t[start + i],data.t[start+i]])
    #             msg2 = torch.vstack([msg2,data.msg[start + i],datat.msg[i]])
    #         src1=src1.to(torch.long)
    #         src2=src2.to(torch.long)
    #         dst1=dst1.to(torch.long)
    #         dst2 = dst2.to(torch.long)
    #         t1=t1.to(torch.long)
    #         t2=t2.to(torch.long)
    #         # print(src1,src2,data.src[start:end])
    #         # print(dst1,dst2,data.dst[start:end])
    #         # print(t1,t2,data.t[start:end])
    #         # print(msg1,msg2,data.msg[start:end])
    #         # 1024个进行封装:
    #         window_data = TemporalData(
    #             src=src1,
    #             dst=dst1,
    #             t=t1,
    #             msg=msg1
    #         ).to(device)
    #         windows.append(window_data)
    #         window_data = TemporalData(
    #             src=src2,
    #             dst=dst2,
    #             t=t2,
    #             msg=msg2
    #         ).to(device)
    #         windows.append(window_data)
    #     else:
    #         # print('1' * 100)
    #         # print(data.dst[start:end])
    #         window_data = TemporalData(
    #             src=data.src[start:end].to(torch.long),
    #             dst=data.dst[start:end].to(torch.long),
    #             t=data.t[start:end],
    #             msg=data.msg[start:end]
    #         ).to(device)
    #         windows.append(window_data)

    # 创建重叠窗口

    for start in range(0, num_events - window_size + 1, step_size):
        end = start + window_size
        #构造模仿数据
        # if data.t[start].item() == 1523028754576156046 :
            # print(data.src[start:end],data.dst[start:end],data.t[start:end])
                # print('3'*100)
            ###伪造1024个节点
                # src1 = torch.hstack([data.src[start],datat.src[0]])
                # dst1 =torch.hstack([data.dst[start],datat.dst[0]])
                # t1 = torch.hstack([data.t[start],data.t[start]])
                # msg1 = torch.stack([data.msg[start],datat.msg[0]])
                # # print(msg1)
                # src2 = torch.Tensor()
                # dst2 = torch.Tensor()
                # t2 =torch.Tensor()
                # msg2 =torch.Tensor(0,39)
                # for i in range(1, 512):
                #     # print(src1,data.src[start + i],datat.src[i])
                #     src1=torch.hstack([src1,data.src[start + i],datat.src[i]])
                #     dst1=torch.hstack([dst1,data.dst[start + i],datat.dst[i]])
                #     t1=torch.hstack([t1,data.t[start + i],data.t[start+i]])
                #     msg1=torch.vstack([msg1,data.msg[start + i],datat.msg[i]])
                #
                # for i in range(512,1024):
                #     src2 = torch.hstack([src2, data.src[start + i],datat.src[i]])
                #     dst2 = torch.hstack([dst2, data.dst[start + i],datat.dst[i]])
                #     t2 = torch.hstack([t2, data.t[start + i],data.t[start+i]])
                #     msg2 = torch.vstack([msg2,data.msg[start + i],datat.msg[i]])
                # src1=src1.to(torch.long)
                # src2=src2.to(torch.long)
                # dst1=dst1.to(torch.long)
                # dst2 = dst2.to(torch.long)
                # t1=t1.to(torch.long)
                # t2=t2.to(torch.long)
                # # 1024个进行封装:
                # window_data = TemporalData(
                #     src=src1,
                #     dst=dst1,
                #     t=t1,
                #     msg=msg1
                # ).to(device)
                # windows.append(window_data)
                # window_data = TemporalData(
                #     src=src2,
                #     dst=dst2,
                #     t=t2,
                #     msg=msg2
                # ).to(device)
                # windows.append(window_data)
###伪造512个节点
        if data.t[start].item() == 1523028754576156046:
            print('aaaaa')
            src1 = torch.hstack([data.src[start], datat.src[0]])
            dst1 = torch.hstack([data.dst[start], datat.dst[0]])
            t1 = torch.hstack([data.t[start], data.t[start]])
            msg1 = torch.stack([data.msg[start], datat.msg[0]])
            # print(msg1)
            src2 = torch.Tensor()
            dst2 = torch.Tensor()
            t2 = torch.Tensor()
            msg2 = torch.Tensor(0, 39)
            for i in range(1, 512):#有1024条日志
                # print(src1,data.src[start + i],datat.src[i])
                src1 = torch.hstack([src1, data.src[start + i], datat.src[i]])
                dst1 = torch.hstack([dst1, data.dst[start + i], datat.dst[i]])
                t1 = torch.hstack([t1, data.t[start + i], data.t[start + i]])
                msg1 = torch.vstack([msg1, data.msg[start + i], datat.msg[i]])

            for i in range(512, 1024):#只有512条日志
                src2 = torch.hstack([src2, data.src[start + i]])
                dst2 = torch.hstack([dst2, data.dst[start + i]])
                t2 = torch.hstack([t2, data.t[start + i]])
                msg2 = torch.vstack([msg2, data.msg[start + i]])
            src1 = src1.to(torch.long)
            src2 = src2.to(torch.long)
            dst1 = dst1.to(torch.long)
            dst2 = dst2.to(torch.long)
            t1 = t1.to(torch.long)
            t2 = t2.to(torch.long)
            # 1024个进行封装:
            window_data = TemporalData(
            src=src1,
            dst=dst1,
            t=t1,
            msg=msg1
        ).to(device)
            windows.append(window_data)
            window_data = TemporalData(
            src=src2,
            dst=dst2,
            t=t2,
            msg=msg2
        ).to(device)
            windows.append(window_data)
        # elif data.t[start].item() == 1523028815116170745:#4000win
        #     src1 = torch.Tensor()
        #     dst1 = torch.Tensor()
        #     t1 = torch.Tensor()
        #     msg1 = torch.Tensor(0, 39)
        #     # print(msg1)
        #     src2 = torch.Tensor()
        #     dst2 = torch.Tensor()
        #     t2 = torch.Tensor()
        #     msg2 = torch.Tensor(0, 39)
        #     for i in range(0, 512):
        #         # print(src1,data.src[start + i],datat.src[i])
        #         src1 = torch.hstack([src1, data.src[start + i], datat.src[1024+i]])
        #         dst1 = torch.hstack([dst1, data.dst[start + i], datat.dst[1024+i]])
        #         t1 = torch.hstack([t1, data.t[start + i], data.t[start + i-1024]])
        #         msg1 = torch.vstack([msg1, data.msg[start + i], datat.msg[1024+i]])
        #
        #     for i in range(512, 1024):
        #         src2 = torch.hstack([src2, data.src[start + i], datat.src[1024+i]])
        #         dst2 = torch.hstack([dst2, data.dst[start + i], datat.dst[1024+i]])
        #         t2 = torch.hstack([t2, data.t[start + i], data.t[start + i-1024]])
        #         msg2 = torch.vstack([msg2, data.msg[start + i], datat.msg[1024+i]])
        #     src1 = src1.to(torch.long)
        #     src2 = src2.to(torch.long)
        #     dst1 = dst1.to(torch.long)
        #     dst2 = dst2.to(torch.long)
        #     t1 = t1.to(torch.long)
        #     t2 = t2.to(torch.long)
        #     window_data = TemporalData(
        #         src=src1,
        #         dst=dst1,
        #         t=t1,
        #         msg=msg1
        #     ).to(device)
        #     windows.append(window_data)
        #     window_data = TemporalData(
        #         src=src2,
        #         dst=dst2,
        #         t=t2,
        #         msg=msg2
        #     ).to(device)
        #     windows.append(window_data)
        # elif data.t[start].item() == 1523028881396152829:#3000win
        #     src1 = torch.Tensor()
        #     dst1 = torch.Tensor()
        #     t1 = torch.Tensor()
        #     msg1 = torch.Tensor(0, 39)
        #     # print(msg1)
        #     src2 = torch.Tensor()
        #     dst2 = torch.Tensor()
        #     t2 = torch.Tensor()
        #     msg2 = torch.Tensor(0, 39)
        #     for i in range(0, 512):
        #         # print(src1,data.src[start + i],datat.src[i])
        #         src1 = torch.hstack([src1, data.src[start + i], datat.src[1024*2 + i]])
        #         dst1 = torch.hstack([dst1, data.dst[start + i], datat.dst[1024*2 + i]])
        #         t1 = torch.hstack([t1, data.t[start + i], data.t[start + i-2048]])
        #         msg1 = torch.vstack([msg1, data.msg[start + i], datat.msg[1024*2 + i]])
        #
        #     for i in range(512, 1024):
        #         src2 = torch.hstack([src2, data.src[start + i], datat.src[1024*2 + i]])
        #         dst2 = torch.hstack([dst2, data.dst[start + i], datat.dst[1024*2 + i]])
        #         t2 = torch.hstack([t2, data.t[start + i], data.t[start + i-2048]])
        #         msg2 = torch.vstack([msg2, data.msg[start + i], datat.msg[1024*2 + i]])
        #     src1 = src1.to(torch.long)
        #     src2 = src2.to(torch.long)
        #     dst1 = dst1.to(torch.long)
        #     dst2 = dst2.to(torch.long)
        #     t1 = t1.to(torch.long)
        #     t2 = t2.to(torch.long)
        #     window_data = TemporalData(
        #         src=src1,
        #         dst=dst1,
        #         t=t1,
        #         msg=msg1
        #     ).to(device)
        #     windows.append(window_data)
        #     window_data = TemporalData(
        #         src=src2,
        #         dst=dst2,
        #         t=t2,
        #         msg=msg2
        #     ).to(device)
        #     windows.append(window_data)
        # elif data.t[start].item() == 1523028967846152818:#2000win
        #     src1 = torch.Tensor()
        #     dst1 = torch.Tensor()
        #     t1 = torch.Tensor()
        #     msg1 = torch.Tensor(0, 39)
        #     # print(msg1)
        #     src2 = torch.Tensor()
        #     dst2 = torch.Tensor()
        #     t2 = torch.Tensor()
        #     msg2 = torch.Tensor(0, 39)
        #     for i in range(0, 512):
        #         # print(src1,data.src[start + i],datat.src[i])
        #         src1 = torch.hstack([src1, data.src[start + i], datat.src[1024 * 3 + i]])
        #         dst1 = torch.hstack([dst1, data.dst[start + i], datat.dst[1024 * 3 + i]])
        #         t1 = torch.hstack([t1, data.t[start + i], data.t[start + i-3072]])
        #         msg1 = torch.vstack([msg1, data.msg[start + i], datat.msg[1024 * 3 + i]])
        #
        #     for i in range(512, 1024):
        #         src2 = torch.hstack([src2, data.src[start + i], datat.src[1024 * 3 + i]])
        #         dst2 = torch.hstack([dst2, data.dst[start + i], datat.dst[1024 * 3 + i]])
        #         t2 = torch.hstack([t2, data.t[start + i], data.t[start + i-3072]])
        #         msg2 = torch.vstack([msg2, data.msg[start + i], datat.msg[1024 * 3 + i]])
        #     src1 = src1.to(torch.long)
        #     src2 = src2.to(torch.long)
        #     dst1 = dst1.to(torch.long)
        #     dst2 = dst2.to(torch.long)
        #     t1 = t1.to(torch.long)
        #     t2 = t2.to(torch.long)
        #     window_data = TemporalData(
        #         src=src1,
        #         dst=dst1,
        #         t=t1,
        #         msg=msg1
        #     ).to(device)
        #     windows.append(window_data)
        #     window_data = TemporalData(
        #         src=src2,
        #         dst=dst2,
        #         t=t2,
        #         msg=msg2
        #     ).to(device)
        #     windows.append(window_data)
        else:
            window_data = TemporalData(
                src=data.src[start:end],
                dst=data.dst[start:end],
                t=data.t[start:end],
                msg=data.msg[start:end]
            ).to(device)
            windows.append(window_data)


    print(len(windows))
    return windows
# OVERLAP_RATIO = 0  # 重叠率，可调整 (0.0-1.0)
# def create_overlapping_windows(datat,data, window_size, overlap_ratio=OVERLAP_RATIO):
#     """创建重叠窗口的数据批次"""
#     windows = []
#     step_size = int(window_size * (1 - overlap_ratio))  # 计算步长
#
#     num_events = data.num_events
#     if num_events <= window_size:
#         # 如果数据量小于窗口大小，直接返回整个数据
#         return [data]
#
#     # 创建重叠窗口
#     for start in range(0, num_events - window_size + 1, step_size):
#         end = start + window_size
#         print(data.t[start])
#         window_data = TemporalData(
#             src=data.src[start:end],
#             dst=data.dst[start:end],
#             t=data.t[start:end],
#             msg=data.msg[start:end]
#         ).to(device)
#         windows.append(window_data)
#     print(len(windows))
#     return windows

@torch.no_grad()
def test(datat,
        inference_data,
          memory,
          gnn,
          link_pred,
          neighbor_loader,
          nodeid2msg,
          path,
         w_db
          ):
    if os.path.exists(path):
        pass
    else:
        os.mkdir(path)

    memory.eval()
    gnn.eval()
    link_pred.eval()

    memory.reset_state()  # Start with a fresh memory.
    neighbor_loader.reset_state()  # Start with an empty graph.
    # sql = "select * from node2id ORDER BY index_id;"
    # cur.execute(sql)
    # rows = cur.fetchall()

    time_with_loss = {}  # key: time，  value： the losses
    total_loss = 0
    edge_list = []

    unique_nodes = torch.tensor([]).to(device=device)
    total_edges = 0


    start_time = inference_data.t[0]
    event_count = 0
    pos_o = []

    # Record the running time to evaluate the performance
    start = time.perf_counter()
    windows = create_overlapping_windows(datat,inference_data, BATCH, OVERLAP_RATIO)
    for window in windows:
        for batch in window.seq_batches(batch_size=BATCH):
        # batch的个数是1024，1024个三元组
            src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg
            unique_nodes = torch.cat([unique_nodes, src, pos_dst]).unique()
            total_edges += BATCH

            n_id = torch.cat([src, pos_dst]).unique()

            n_id, edge_index, e_id = neighbor_loader(n_id)
            weight = find_weight(nodeid2msg, n_id, edge_index, w_db)

            weight = torch.Tensor(weight).reshape(-1, 1).to(device=device)


            assoc[n_id] = torch.arange(n_id.size(0), device=device)

            z, last_update = memory(n_id)
            msg_e = inference_data.msg[e_id] * weight
            z = gnn(z, last_update, edge_index, inference_data.t[e_id], msg_e)

            pos_out = link_pred(z[assoc[src]], z[assoc[pos_dst]])

            pos_o.append(pos_out)   # size: (1024, 7)
            y_pred = torch.cat([pos_out], dim=0)
            y_true = []
            for m in msg:
                l = tensor_find(m[node_embedding_dim:-node_embedding_dim], 1) - 1
                y_true.append(l)
            y_true = torch.tensor(y_true).to(device=device)
            y_true = y_true.reshape(-1).to(torch.long).to(device=device)

            loss = criterion(y_pred, y_true)
            total_loss += float(loss) * batch.num_events

        # update the edges in the batch to the memory and neighbor_loader
            memory.update_state(src, pos_dst, t, msg)
            neighbor_loader.insert(src, pos_dst)

        # compute the loss for each edge
            each_edge_loss = cal_pos_edges_loss_multiclass(pos_out, y_true)

            for i in range(len(pos_out)):
                srcnode = int(src[i])
                dstnode = int(pos_dst[i])

                srcmsg = str(nodeid2msg[srcnode])
                dstmsg = str(nodeid2msg[dstnode])
                t_var = int(t[i])
                edgeindex = tensor_find(msg[i][node_embedding_dim:-node_embedding_dim], 1)
                edge_type = rel2id[edgeindex]
                loss = each_edge_loss[i]

                temp_dic = {}
                temp_dic['loss'] = float(loss)
                temp_dic['srcnode'] = srcnode
                temp_dic['dstnode'] = dstnode
                temp_dic['srcmsg'] = srcmsg
                temp_dic['dstmsg'] = dstmsg
                temp_dic['edge_type'] = edge_type
                temp_dic['time'] = t_var

                edge_list.append(temp_dic)

            event_count += len(batch.src)
            if t[-1] > start_time + time_window_size:
            # Here is a checkpoint, which records all edge losses in the current time window
                time_interval = ns_time_to_datetime_US(start_time) + "~" + ns_time_to_datetime_US(t[-1])

                end = time.perf_counter()
                time_with_loss[time_interval] = {'loss': loss,

                                             'nodes_count': len(unique_nodes),
                                             'total_edges': total_edges,
                                             'costed_time': (end - start)}

                log = open(path + "/" + time_interval + ".txt", 'w')

                for e in edge_list:
                    loss += e['loss']

                loss = loss / event_count
                logger.info(
                f'Time: {time_interval}, Loss: {loss:.4f}, Nodes_count: {len(unique_nodes)}, Edges_count: {event_count}, Cost Time: {(end - start):.2f}s')
                edge_list = sorted(edge_list, key=lambda x: x['loss'], reverse=True)  # Rank the results based on edge losses
                for e in edge_list:
                    log.write(str(e))
                    log.write("\n")
                event_count = 0
                total_loss = 0
                start_time = t[-1]
                log.close()
                edge_list.clear()

    return time_with_loss

def load_data():
    graph_4_2 = torch.load(graphs_dir + "/graph_4_2.TemporalData.simple").to(device=device)
    # graph_4_3 - graph_4_5 will be used to initialize node IDF scores.
    # graph_4_3 = torch.load(graphs_dir + "/graph_4_3.TemporalData.simple").to(device=device)
    # graph_4_4 = torch.load(graphs_dir + "/graph_4_4.TemporalData.simple").to(device=device)
    # graph_4_5 = torch.load(graphs_dir + "/graph_4_5.TemporalData.simple").to(device=device)
    graph_4_6 = torch.load(graphs_dir + "/graph_4_6.TemporalData.simple").to(device=device)


    # Testing set
    # graph_4_6 = torch.load(graphs_dir + "/graph_4_10.TemporalData.simple").to(device=device)
    # graph_4_7 = torch.load(graphs_dir + "/graph_4_11.TemporalData.simple").to(device=device)
    # graph_4_8 = torch.load(graphs_dir + "/graph_4_12.TemporalData.simple").to(device=device)

    return [graph_4_2,graph_4_6]

# def cosine_similarity(vec1, vec2):
#     dot_product = np.dot(vec1,vec2)  # 向量点积
#     norm_vec1 = np.linalg.norm(vec1)  # 向量1的范数
#     norm_vec2 = np.linalg.norm(vec2)  # 向量2的范数
#     similarity = dot_product / (norm_vec1 * norm_vec2)  # 余弦相似度公式
#     return similarity

def find_weight(row,n_id,edge_index,w_db):  #传入邻居边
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

    # load the map between nodeID and node labels
    cur, _ = init_database_connection()
    nodeid2msg = gen_nodeid2msg(cur=cur)

    # Load data
    graph4_2,graph_4_6 = load_data()

    models_dir = "/home/kairos-main/DARPA/CADETS_E3_cqq/artifact/models"
    # load trained model
    memory, gnn, link_pred, neighbor_loader = torch.load(f"{models_dir}/models_c.pt",map_location=device)
    w_db=readFromcsv('w_dball2.csv')
    node2higvec = torch.load(artifact_dir + "node2higvec", map_location=device)
    # Reconstruct the edges in each day
    # test(inference_data=graph_4_3,
    #      memory=memory,
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_3",
    #      w_db=w_db)
    #
    # test(inference_data=graph_4_4,
    #      memory=memory,
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_4",
    #      w_db=w_db)
    # print('2'*100)
    # test(inference_data=graph_4_5,
    #      memory=memory,
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_5",
    #      w_db=w_db)

    #print('2'*100)
    test(datat=graph4_2,inference_data=graph_4_6,
         memory=memory,
         gnn=gnn,
         link_pred=link_pred,
         neighbor_loader=neighbor_loader,
         nodeid2msg=nodeid2msg,
         path=artifact_dir + "graph_4_win5121",
         w_db=w_db)

    # test(inference_data=graph_4_10,
     #      memory=0
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_10",
    #      w_db=w_db)
    #
    # test(inference_data=graph_4_11,
    #      memory=memory,
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_11",
    #      w_db=w_db)
    # test(inference_data=graph_4_12,
    #      memory=memory,
    #      gnn=gnn,
    #      link_pred=link_pred,
    #      neighbor_loader=neighbor_loader,
    #      nodeid2msg=nodeid2msg,
    #      path=artifact_dir + "graph_4_12",
    #      w_db=w_db)