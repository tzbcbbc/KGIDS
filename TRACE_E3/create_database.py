import os
import re
import torch
from tqdm import tqdm
import hashlib

# 目前tc_e3_trace_dataset_db_new是按照SOK的config创建的，还没有按照kairos创建

from config import *
from kairos_utils import *

filelist = ['ta1-trace-e3-official.json.103', 'ta1-trace-e3-official.json.38', 'ta1-trace-e3-official.json.44', 'ta1-trace-e3-official.json.98', 'ta1-trace-e3-official.json.117', 'ta1-trace-e3-official.json.56', 'ta1-trace-e3-official.json.76', 'ta1-trace-e3-official.json.30', 'ta1-trace-e3-official.json.90', 'ta1-trace-e3-official.json.24', 'ta1-trace-e3-official.json.192', 'ta1-trace-e3-official.json.150', 'ta1-trace-e3-official.json.48', 'ta1-trace-e3-official.json.22', 'ta1-trace-e3-official.json.88', 'ta1-trace-e3-official.json.92', 'ta1-trace-e3-official.json.66', 'ta1-trace-e3-official.json.46', 'ta1-trace-e3-official.json.58', 'ta1-trace-e3-official.json.77', 'ta1-trace-e3-official.json.37', 'ta1-trace-e3-official.json.27', 'ta1-trace-e3-official.json.96', 'ta1-trace-e3-official.json.67', 'ta1-trace-e3-official.json.129', 'ta1-trace-e3-official.json.149', 'ta1-trace-e3-official-1.json.4', 'ta1-trace-e3-official.json.124', 'ta1-trace-e3-official.json.41', 'ta1-trace-e3-official.json.133', 'ta1-trace-e3-official.json.21', 'ta1-trace-e3-official.json.190', 'ta1-trace-e3-official.json.32', 'ta1-trace-e3-official.json.85', 'ta1-trace-e3-official.json.19', 'ta1-trace-e3-official.json.131', 'ta1-trace-e3-official.json.95', 'ta1-trace-e3-official.json.166', 'ta1-trace-e3-official.json.12', 'ta1-trace-e3-official.json.177', 'ta1-trace-e3-official-1.json.1', 'ta1-trace-e3-official.json.57', 'ta1-trace-e3-official.json.93', 'ta1-trace-e3-official.json.118', 'ta1-trace-e3-official.json.184', 'ta1-trace-e3-official.json.140', 'ta1-trace-e3-official.json.60', 'ta1-trace-e3-official.json.62', 'ta1-trace-e3-official.json.87', 'ta1-trace-e3-official.json.81', 'ta1-trace-e3-official.json.121', 'ta1-trace-e3-official.json.138', 'ta1-trace-e3-official.json.197', 'ta1-trace-e3-official.json.15', 'ta1-trace-e3-official.json.171', 'ta1-trace-e3-official.json.189', 'ta1-trace-e3-official.json.42', 'ta1-trace-e3-official.json.80', 'ta1-trace-e3-official.json.148', 'ta1-trace-e3-official.json.33', 'ta1-trace-e3-official.json.198', 'ta1-trace-e3-official.json.196', 'ta1-trace-e3-official.json.23', 'ta1-trace-e3-official.json.84', 'ta1-trace-e3-official.json.106', 'ta1-trace-e3-official.json.139', 'ta1-trace-e3-official.json.160', 'ta1-trace-e3-official.json.107', 'ta1-trace-e3-official.json.28', 'ta1-trace-e3-official.json.69', 'ta1-trace-e3-official.json.159', 'ta1-trace-e3-official.json.154', 'ta1-trace-e3-official.json.49', 'ta1-trace-e3-official.json.125', 'ta1-trace-e3-official.json.188', 'ta1-trace-e3-official.json.40', 'ta1-trace-e3-official.json.89', 'ta1-trace-e3-official.json.68', 'ta1-trace-e3-official.json.123', 'ta1-trace-e3-official.json.4', 'ta1-trace-e3-official.json.173', 'ta1-trace-e3-official.json.31', 'ta1-trace-e3-official.json.79', 'ta1-trace-e3-official.json.135', 'ta1-trace-e3-official.json.127', 'ta1-trace-e3-official.json.201', 'ta1-trace-e3-official.json.115', 'ta1-trace-e3-official.json.175', 'ta1-trace-e3-official.json.130', 'ta1-trace-e3-official.json.104', 'ta1-trace-e3-official.json.108', 'ta1-trace-e3-official.json.200', 'ta1-trace-e3-official.json.126', 'ta1-trace-e3-official.json.102', 'ta1-trace-e3-official.json.132', 'ta1-trace-e3-official.json.163', 'ta1-trace-e3-official-1.json.3', 'ta1-trace-e3-official.json.145', 'ta1-trace-e3-official.json.53', 'ta1-trace-e3-official.json.195', 'ta1-trace-e3-official.json.75', 'ta1-trace-e3-official.json.113', 'ta1-trace-e3-official.json.186', 'ta1-trace-e3-official.json.155', 'ta1-trace-e3-official.json.25', 'ta1-trace-e3-official.json.36', 'ta1-trace-e3-official-1.json.5', 'ta1-trace-e3-official.json.147', 'ta1-trace-e3-official.json.16', 'ta1-trace-e3-official.json.191', 'ta1-trace-e3-official.json.179', 'ta1-trace-e3-official.json.5', 'ta1-trace-e3-official.json.54', 'ta1-trace-e3-official.json.99', 'ta1-trace-e3-official.json.122', 'ta1-trace-e3-official.json.34', 'ta1-trace-e3-official.json.174', 'ta1-trace-e3-official.json.116', 'ta1-trace-e3-official.json.35', 'ta1-trace-e3-official-1.json.6', 'ta1-trace-e3-official.json.39', 'ta1-trace-e3-official.json.170', 'ta1-trace-e3-official.json.83', 'ta1-trace-e3-official.json.120', 'ta1-trace-e3-official.json.13', 'ta1-trace-e3-official.json.202', 'ta1-trace-e3-official.json.82', 'ta1-trace-e3-official.json.50', 'ta1-trace-e3-official.json.181', 'ta1-trace-e3-official.json.71', 'ta1-trace-e3-official.json.187', 'ta1-trace-e3-official.json.183', 'ta1-trace-e3-official.json.94', 'ta1-trace-e3-official.json.153', 'ta1-trace-e3-official.json.137', 'ta1-trace-e3-official.json.7', 'ta1-trace-e3-official-1.json.2', 'ta1-trace-e3-official.json.51', 'ta1-trace-e3-official.json.74', 'ta1-trace-e3-official.json.52', 'ta1-trace-e3-official.json.182', 'ta1-trace-e3-official.json.101', 'ta1-trace-e3-official.json.157', 'ta1-trace-e3-official.json.11', 'ta1-trace-e3-official.json.164', 'ta1-trace-e3-official.json.152', 'ta1-trace-e3-official.json.178', 'ta1-trace-e3-official.json.10', 'ta1-trace-e3-official.json.128', 'ta1-trace-e3-official.json.29', 'ta1-trace-e3-official.json.55', 'ta1-trace-e3-official.json.86', 'ta1-trace-e3-official.json.158', 'ta1-trace-e3-official.json.199', 'ta1-trace-e3-official.json.78', 'ta1-trace-e3-official.json.180', 'ta1-trace-e3-official.json.110', 'ta1-trace-e3-official.json.73', 'ta1-trace-e3-official.json.91', 'ta1-trace-e3-official.json.1', 'ta1-trace-e3-official.json.9', 'ta1-trace-e3-official.json.6', 'ta1-trace-e3-official.json.61', 'ta1-trace-e3-official.json.146', 'ta1-trace-e3-official.json.105', 'ta1-trace-e3-official.json.143', 'ta1-trace-e3-official.json.20', 'ta1-trace-e3-official.json.194', 'ta1-trace-e3-official.json.185', 'ta1-trace-e3-official.json.136', 'ta1-trace-e3-official.json.14', 'ta1-trace-e3-official.json.17', 'ta1-trace-e3-official.json.168', 'ta1-trace-e3-official.json.59', 'ta1-trace-e3-official.json.65', 'ta1-trace-e3-official.json.156', 'ta1-trace-e3-official.json.203', 'ta1-trace-e3-official.json.26', 'ta1-trace-e3-official.json.45', 'ta1-trace-e3-official.json.112', 'ta1-trace-e3-official.json.63', 'ta1-trace-e3-official.json.8', 'ta1-trace-e3-official.json.70', 'ta1-trace-e3-official.json.134', 'ta1-trace-e3-official.json.169', 'ta1-trace-e3-official.json.144', 'ta1-trace-e3-official.json.72', 'ta1-trace-e3-official.json.97', 'ta1-trace-e3-official.json.47', 'ta1-trace-e3-official.json.43', 'ta1-trace-e3-official.json.114', 'ta1-trace-e3-official.json.151', 'ta1-trace-e3-official.json.119', 'ta1-trace-e3-official.json.161', 'ta1-trace-e3-official.json.64', 'ta1-trace-e3-official.json.193', 'ta1-trace-e3-official.json.165', 'ta1-trace-e3-official.json.109', 'ta1-trace-e3-official.json.142', 'ta1-trace-e3-official.json.176', 'ta1-trace-e3-official.json.2', 'ta1-trace-e3-official.json.162', 'ta1-trace-e3-official.json.172', 'ta1-trace-e3-official.json.141', 'ta1-trace-e3-official.json.18', 'ta1-trace-e3-official.json.3', 'ta1-trace-e3-official.json.167', 'ta1-trace-e3-official.json', 'ta1-trace-e3-official.json.100', 'ta1-trace-e3-official.json.111', 'ta1-trace-e3-official-1.json']
# filelist = ['ta1-trace-e3-official.json.103']
def stringtomd5(originstr):
    originstr = originstr.encode("utf-8")
    signaturemd5 = hashlib.sha256()
    signaturemd5.update(originstr)
    return signaturemd5.hexdigest()

def store_netflow(file_path, cur, connect):
    # Parse data from logs
    netobj2hash = {} # {'UUID':[hash, nodeProperty], 'hash':UUID}
    netobjset = set()
    for file in tqdm(filelist):
        with open(file_path + file, "r") as f:
            for line in f:
                if "NetFlowObject" in line:
                    try:
                        res = re.findall(
                            'NetFlowObject":{"uuid":"(.*?)"(.*?)"localAddress":"(.*?)","localPort":(.*?),"remoteAddress":"(.*?)","remotePort":(.*?),',
                            line)[0]

                        nodeid = res[0] # UUID
                        srcaddr = res[2] # src ip
                        srcport = res[3] # src port
                        dstaddr = res[4] # dst ip
                        dstport = res[5] # dst port

                        nodeproperty = srcaddr + "," + srcport + "," + dstaddr + "," + dstport
                        hashstr = stringtomd5(nodeproperty)
                        netobj2hash[nodeid] = [hashstr, nodeproperty]
                        netobj2hash[hashstr] = nodeid
                        netobjset.add(hashstr)
                    except:
                        pass

    # Store data into database
    datalist = []
    for i in netobj2hash.keys():
        if len(i) != 64:#选择uuid
            datalist.append([i] + [netobj2hash[i][0]] + netobj2hash[i][1].split(","))  # 节点 UUID、节点属性的哈希值以及节点属性的拆分值, 蛮奇怪，为啥前面不直接构建datalist?
    # print(len(datalist))
    sql = '''insert into netflow_node_table
                         values %s
            '''

    ex.execute_values(cur, sql, datalist, page_size=10000)
    connect.commit()

#! 很怪，根据event来查找subject，而不是根据subject的申明来找
def store_subject(file_path, cur, connect):
    # Parse data from logs
    # scusess_count = 0
    # fail_count = 0
    subject_objset = set()
    subject_obj2hash = {}  #
    for file in tqdm(filelist):
        with open(file_path + file, "r") as f:
            for line in f:
                # if "Event" in line:
                #     subject_uuid = re.findall(
                #         '"subject":{"com.bbn.tc.schema.avro.cdm18.UUID":"(.*?)"}(.*?)"exec":"(.*?)"', line)
                if "com.bbn.tc.schema.avro.cdm18.Subject" in line:
                    # print(line)
                    subject_uuid = re.findall('Subject":{"uuid":"(.*?)",(.*?)"cmdLine":{"string":"(.*?)"}', line)
                    try:
                        subject_obj2hash[subject_uuid[0][0]] = subject_uuid[0][-1].split(' ')[0]
                    except:
                        try:
                            subject_obj2hash[subject_uuid[0]] = "null"
                        except:
                            pass
                    # subject_obj2hash[subject_uuid[0]] = subject_uuid[-1]
    # Store into database
    datalist = []
    for i in subject_obj2hash.keys():
        if len(i) != 64:
            datalist.append([i] + [stringtomd5(subject_obj2hash[i]), subject_obj2hash[i]])
    sql = '''insert into subject_node_table
                         values %s
            '''
    ex.execute_values(cur, sql, datalist, page_size=10000)
    connect.commit()

def store_file(file_path, cur, connect):
    file_node = set()
    file_obj2hash = {}
    for file in tqdm(filelist):
        with open(file_path + file, "r") as f:
            for line in f:
                if "com.bbn.tc.schema.avro.cdm18.FileObject" in line:
                    Object_uuid = re.findall('FileObject":{"uuid":"(.*?)",(.*?)"path":"(.*?)"', line)[0]
                    try:
                        nodeid = Object_uuid[0]
                        filepath = Object_uuid[2]
                        nodeproperty = filepath
                        hashstr = stringtomd5(nodeproperty)
                        file_obj2hash[nodeid] = [hashstr, nodeproperty]
                        file_obj2hash[hashstr] = nodeid
                    except:
                        print(line)

    # file_obj2hash = {}
    # for file in tqdm(filelist):
    #     with open(file_path + file, "r") as f:
    #         for line in f:
    #             if '{"datum":{"com.bbn.tc.schema.avro.cdm18.Event"' in line:
    #                 predicateObject_uuid = re.findall('"predicateObject":{"com.bbn.tc.schema.avro.cdm18.UUID":"(.*?)"}',
    #                                                   line)
    #                 if len(predicateObject_uuid) > 0:
    #                     if predicateObject_uuid[0] in file_node:
    #                         if '"predicateObjectPath":null,' not in line and '<unknown>' not in line:  # predicateObjectPath不能为空
    #                             path_name = re.findall('"predicateObjectPath":{"string":"(.*?)"', line)
    #                             file_obj2hash[predicateObject_uuid[0]] = path_name

    datalist = []
    for i in file_obj2hash.keys():
        if len(i) != 64:
            datalist.append([i] + file_obj2hash[i])
    sql = '''insert into file_node_table
                         values %s
            '''
    ex.execute_values(cur, sql, datalist, page_size=10000)
    connect.commit()

def create_node_list(cur, connect):
    node_list = {}

    # file
    sql = """
    select * from file_node_table;
    """
    cur.execute(sql)
    records = cur.fetchall()

    for i in records:
        node_list[i[1]] = ["file", i[-1]]
    file_uuid2hash = {}
    for i in records:
        file_uuid2hash[i[0]] = i[1]

    print("file")

    # subject
    sql = """
    select * from subject_node_table;
    """
    cur.execute(sql)
    records = cur.fetchall()
    for i in records:
        node_list[i[1]] = ["subject", i[-1]]
    subject_uuid2hash = {}
    for i in records:
        subject_uuid2hash[i[0]] = i[1]
    print("subject")

    # netflow
    sql = """
    select * from netflow_node_table;
    """
    cur.execute(sql)
    records = cur.fetchall()
    for i in records:
        node_list[i[1]] = ["netflow", i[-4] + ":" + i[-3] + "->" + i[-2] + ":" + i[-1]]
    net_uuid2hash = {}
    for i in records:
        net_uuid2hash[i[0]] = i[1]
    print("netflow")

    # # #! 重复插入，测试时需要注释
    node_list_database = [] # 所有类型node合而为一，用递增的index表示
    node_index = 0
    for i in node_list:
        node_list_database.append([i] + node_list[i] + [node_index])
        node_index += 1

    # sql = '''insert into node2id
    #                      values %s
    #         '''
    # ex.execute_values(cur, sql, node_list_database, page_size=10000)
    # connect.commit()
    print("node2id")

    sql = "select * from node2id ORDER BY index_id;"
    cur.execute(sql)
    rows = cur.fetchall()
    nodeid2msg = {}
    for i in rows:
        nodeid2msg[i[0]] = i[-1]
        nodeid2msg[i[-1]] = {i[1]: i[2]}  # uuid_id -> index_id
    return nodeid2msg, subject_uuid2hash, file_uuid2hash, net_uuid2hash

#! 进行了大量的修改和优化，新增了边类型，优化了速度(估摸着快了十几倍)
def store_event(file_path, cur, connect, reverse, nodeid2msg, subject_uuid2hash, file_uuid2hash, net_uuid2hash):
    valid_subjects = set(subject_uuid2hash.keys())
    valid_allnodes =set(file_uuid2hash) | set(net_uuid2hash)
    # relMapKeys = set(relMap.keys())

    subject_uuid_pattern = re.compile('"subject":{"com.bbn.tc.schema.avro.cdm18.UUID":"(.*?)"}')
    predicateObject_uuid_pattern = re.compile('"predicateObject":{"com.bbn.tc.schema.avro.cdm18.UUID":"(.*?)"}')
    type_pattern = re.compile('"type":"(.*?)"')
    timestamp_pattern = re.compile('"timestampNanos":(.*?),')

    datalist = []
    for file in tqdm(filelist):
        with open(file_path + file, "r") as f:
            for line in f:
                if '{"datum":{"com.bbn.tc.schema.avro.cdm18.Event"' in line:
                    relation_type_match = type_pattern.search(line)
                    if relation_type_match:
                        relation_type = relation_type_match.group(1)
                        subject_uuid_match = subject_uuid_pattern.search(line)
                        predicateObject_uuid_match = predicateObject_uuid_pattern.search(line)
                        if subject_uuid_match and predicateObject_uuid_match:
                            subject_uuid = subject_uuid_match.group(1)
                            predicateObject_uuid = predicateObject_uuid_match.group(1)
                            if subject_uuid in valid_subjects and predicateObject_uuid in valid_allnodes:
                                time_rec_match = timestamp_pattern.search(line)
                                if time_rec_match:
                                    time_rec = int(time_rec_match.group(1))
                                    subjectId = subject_uuid2hash[subject_uuid]
                                    try:
                                        objectId = file_uuid2hash[predicateObject_uuid]
                                    except:
                                        objectId = net_uuid2hash[predicateObject_uuid]
                                    if relation_type in reverse:
                                        datalist.append(
                                            [predicateObject_uuid, nodeid2msg[objectId], relation_type, subject_uuid, nodeid2msg[subjectId],
                                            time_rec])
                                    else :
                                        datalist.append(
                                            [subject_uuid, nodeid2msg[subjectId], relation_type, predicateObject_uuid, nodeid2msg[objectId],
                                            time_rec])

    sql = '''insert into hash2uuid
                         values %s
            '''
    ex.execute_values(cur, sql, datalist, page_size=10000)
    connect.commit()


if __name__ == "__main__":
    # 先处理所有类型的节点，然后汇总分配index，然后再处理事件
    cur, connect = init_database_connection()

    # There will be 36747 netflow nodes stored in the table
    # print("Processing netflow data")
    # store_netflow(file_path=raw_dir, cur=cur, connect=connect)

    # There will be 1264440 subject nodes stored in the table
    # print("Processing subject data")
    # store_subject(file_path=raw_dir, cur=cur, connect=connect)

    # There will be 984937 file nodes stored in the table
    # print("Processing file data")
    # store_file(file_path=raw_dir, cur=cur, connect=connect)

    # There will be 2286124 entities stored in the table
    print("Extracting the node list")
    nodeid2msg, subject_uuidList, file_uuidList, netflow_uuidList = create_node_list(cur=cur, connect=connect)

    # There will be 140994662 events stored in the table
    print("Processing the events")
    store_event(
        file_path=raw_dir,
        cur=cur,
        connect=connect,
        reverse=edge_reversed,
        nodeid2msg=nodeid2msg,
        subject_uuid2hash=subject_uuidList,
        file_uuid2hash=file_uuidList,
        net_uuid2hash=netflow_uuidList
    )


