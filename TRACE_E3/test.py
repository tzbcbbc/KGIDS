##########################################################################################
# Some of the code is adapted from:
# https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
##########################################################################################

import logging

import torch.cuda
from kairos_utils import *
from config import *
from model import *
import csv
import random
from sklearn.metrics.pairwise import cosine_similarity
import os
# print(torch_geometric.__version__)

# torch.cuda.empty_cache()
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# device = torch.device('cuda')
# print("Using:", torch.cuda.get_device_name(device))
# print(torch.cuda.current_device(),torch.cuda.get_device_name(device),torch.cuda.device_count())
# Setting for logging
logger = logging.getLogger("reconstruction_logger")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'reconstruction.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
from sklearn.feature_extraction import FeatureHasher


@torch.no_grad()
def test(inference_data,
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

    for batch in inference_data.seq_batches(batch_size=BATCH):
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
    # graph_4_3 - graph_4_5 will be used to initialize node IDF scores.
    graph_4_3 = torch.load(graphs_dir + "graph_4_3.TemporalData.simple").to(device=device)
    # graph_4_4 = torch.load(graphs_dir + "graph_4_4.TemporalData.simple").to(device=device)
    # graph_4_5 = torch.load(graphs_dir + "graph_4_5.TemporalData.simple").to(device=device)
    # graph_4_9 = torch.load(graphs_dir + "graph_4_9.TemporalData.simple").to(device=device)


    # # Testing set
    # graph_4_10 = torch.load(graphs_dir + "graph_4_10.TemporalData.simple").to(device=device)
    graph_4_13 = torch.load(graphs_dir + "graph_4_13.TemporalData.simple").to(device=device)
    # graph_4_8 = torch.load(graphs_dir + "/graph_4_12.TemporalData.simple").to(device=device)

    return [graph_4_3 ,graph_4_13]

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
    graph_4_3,graph_4_13 = load_data()

    models_dir = "/home/kairos-main/DARPA/THEIA_E3_cqq/artifact/models"
    # load trained model
    memory, gnn, link_pred, neighbor_loader = torch.load(f"{models_dir}/models_c_theia.pt",map_location="cuda")
    memory=memory.to(device="cuda:1")
    gnn=gnn.to(device="cuda:0")
    link_pred=link_pred.to(device="cuda:0")
    memory = torch.nn.DataParallel(memory, device_ids=[0, 1])
    gnn = torch.nn.DataParallel(gnn, device_ids=[0, 1])
    link_pred = torch.nn.DataParallel(link_pred, device_ids=[0, 1])

    w_db = readFromcsv('trace_weig.csv')
    node2higvec = torch.load(artifact_dir + "node2higvec", map_location=device)
    # print(torch.cuda.current_device(),torch.cuda.get_device_name(device),torch.cuda.device_count())
    # Reconstruct the edges in each day
    test(inference_data=graph_4_3,
         memory=memory,
         gnn=gnn,
         link_pred=link_pred,
         neighbor_loader=neighbor_loader,
         nodeid2msg=nodeid2msg,
         path=artifact_dir + "graph_4_3",
         w_db=w_db)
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
    #
    # print('2'*100)
    # # test(inference_data=graph_4_9,
    # #      memory=memory,
    # #      gnn=gnn,
    # #      link_pred=link_pred,
    # #      neighbor_loader=neighbor_loader,
    # #      nodeid2msg=nodeid2msg,
    # #      path=artifact_dir + "graph_4_9",
    # #      w_db=w_db)
    #
    # test(inference_data=graph_4_10,
    #      memory=memory,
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
    # loader = TemporalNeighborLoader(
    #     data=graph_4_13,
    #     batch_size=128,
    #     num_neighbors=[10],  # 控制邻居数量防止爆炸
    #     time_attr='t',
    # )
    #
    # for batch in loader:
    #     batch = batch.to(device)
    test(inference_data=graph_4_13,
         memory=memory,
         gnn=gnn,
         link_pred=link_pred,
         neighbor_loader=neighbor_loader,
         nodeid2msg=nodeid2msg,
         path=artifact_dir + "graph_4_13",
         w_db=w_db)