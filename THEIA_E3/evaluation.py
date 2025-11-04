from sklearn.metrics import confusion_matrix
import logging

from kairos_utils import *
from config import *
from model import *


# Setting for logging
logger = logging.getLogger("evaluation_logger")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(artifact_dir + 'evaluation.log')
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)


def classifier_evaluation(y_test, y_test_pred):
    tn, fp, fn, tp =confusion_matrix(y_test, y_test_pred).ravel()
    logger.info(f'tn: {tn}')
    logger.info(f'fp: {fp}')
    logger.info(f'fn: {fn}')
    logger.info(f'tp: {tp}')

    precision=tp/(tp+fp)
    recall=tp/(tp+fn)
    accuracy=(tp+tn)/(tp+tn+fp+fn)
    fscore=2*(precision*recall)/(precision+recall)
    auc_val=roc_auc_score(y_test, y_test_pred)
    logger.info(f"precision: {precision}")
    logger.info(f"recall: {recall}")
    logger.info(f"fscore: {fscore}")
    logger.info(f"accuracy: {accuracy}")
    logger.info(f"auc_val: {auc_val}")
    return precision,recall,fscore,accuracy,auc_val

def ground_truth_label():
    labels = {}
    filelist = os.listdir(f"{artifact_dir}/graph_4_10")
    for f in filelist:
        labels["graph_4_10/" +f] = 0
    filelist = os.listdir(f"{artifact_dir}/graph_4_12")
    for f in filelist:
        labels["graph_4_12/" +f] = 0

    # attack_list = [
    #     '2018-04-06 11:18:26.126177915~2018-04-06 11:33:35.116170745.txt',
    #     '2018-04-06 11:33:35.116170745~2018-04-06 11:48:42.606135188.txt',
    #     '2018-04-06 11:48:42.606135188~2018-04-06 12:03:50.186115455.txt',
    #     '2018-04-06 12:03:50.186115455~2018-04-06 14:01:32.489584227.txt',
    # ]
    attack_list = [

        'graph_4_10/2018-04-10 13:32:01.621943369~2018-04-10 13:47:36.202106977.txt',
        'graph_4_10/2018-04-10 14:04:06.588903734~2018-04-10 14:19:47.001526534.txt',
        'graph_4_10/2018-04-10 14:19:47.001526534~2018-04-10 14:35:44.815186327.txt',
        'graph_4_10/2018-04-10 14:35:44.815186327~2018-04-10 14:51:19.002026543.txt',
        'graph_4_10/2018-04-10 14:51:19.002026543~2018-04-10 15:06:43.093450640.txt',

        'graph_4_12/2018-04-12 12:44:41.501404885~2018-04-12 13:01:35.287213632.txt',
        'graph_4_12/2018-04-12 13:01:35.287213632~2018-04-12 13:17:33.046840369.txt',
        'graph_4_12/2018-04-12 13:17:33.046840369~2018-04-12 13:32:43.346667367.txt',
        'graph_4_12/2018-04-12 13:32:43.346667367~2018-04-12 13:47:46.439778915.txt',
    ]
    for i in attack_list:
        labels[i] = 1

    return labels

def calc_attack_edges():
    def keyword_hit(line):
        # attack_nodes = [
        #     'vUgefal',
        #     '/var/log/devc',
        #     'nginx',
        #     '81.49.200.166',
        #     '78.205.235.65',
        #     '200.36.109.214',
        #     '139.123.0.113',
        #     '152.111.159.139',
        #     '61.167.39.128',
        #
        # ]
        attack_nodes = [
            'netflow',
        'null',
        '/dev/pts',
        'salt-minion.log',
        '675',
        'usr',
         'proc',
        '/.cache/mozilla/',
        'tmp',
        'thunderbird',
        '/bin/',
        '/sbin/sysctl',
        '/data/replay_logdb/',
        '/home/admin/eraseme',

        '/stat',


        ]
        flag = False
        for i in attack_nodes:
            if i in line:
                flag = True
                break
        return flag

    files = []
    temp_file = [
        '2018-04-10 13:32:01.621943369~2018-04-10 13:47:36.202106977.txt',
        '2018-04-10 14:04:06.588903734~2018-04-10 14:19:47.001526534.txt',
        '2018-04-10 14:19:47.001526534~2018-04-10 14:35:44.815186327.txt',
        '2018-04-10 14:35:44.815186327~2018-04-10 14:51:19.002026543.txt',
        '2018-04-10 14:51:19.002026543~2018-04-10 15:06:43.093450640.txt',
    ]
    for f in temp_file:
        files.append("./graph_4_10/" + f)

    temp_file = [
        '2018-04-12 12:44:41.501404885~2018-04-12 13:01:35.287213632.txt',
        '2018-04-12 13:01:35.287213632~2018-04-12 13:17:33.046840369.txt',
        '2018-04-12 13:17:33.046840369~2018-04-12 13:32:43.346667367.txt',
        '2018-04-12 13:32:43.346667367~2018-04-12 13:47:46.439778915.txt',
    ]
    for f in temp_file:
        files.append("./graph_4_12/" + f)

    attack_edge_count = 0
    for fpath in (files):
        f = open(fpath)
        for line in f:
            if keyword_hit(line):
                attack_edge_count += 1
    logger.info(f"Num of attack edges: {attack_edge_count}")

if __name__ == "__main__":
    logger.info("Start logging.")

    # Validation date
    anomalous_queue_scores = []
    history_list = torch.load(f"{artifact_dir}/graph_4_5_c_history_list")
    # [[时间窗口的名字，loss阈值，异常的节点队列], []]
    for hl in history_list:
        anomaly_score = 0
        for hq in hl:
            if anomaly_score == 0:
                # Plus 1 to ensure anomaly score is monotonically increasing
                anomaly_score = (anomaly_score + 1) * (hq['loss'] + 1)
            else:
                anomaly_score = (anomaly_score) * (hq['loss'] + 1)
        name_list = []

        for i in hl:
            name_list.append(i['name'])
        # logger.info(f"Constructed queue: {name_list}")
        # logger.info(f"Anomaly score: {anomaly_score}")

        anomalous_queue_scores.append(anomaly_score)
    logger.info(f"The largest anomaly score in validation set is: {max(anomalous_queue_scores)}\n")


    # Evaluating the testing set
    pred_label = {}
    filelist = os.listdir(f"{artifact_dir}/graph_4_10/")
    for f in filelist:
        pred_label["graph_4_10/" + f] = 0

    # filelist = os.listdir(f"{artifact_dir}/graph_4_11/")
    # for f in filelist:
    #     pred_label["graph_4_11/" + f] = 0

    filelist = os.listdir(f"{artifact_dir}/graph_4_12/")
    for f in filelist:
        pred_label["graph_4_12/" + f] = 0

    history_list = torch.load(f"{artifact_dir}/graph_4_10_c_history_list")
    for hl in history_list:
        anomaly_score = 0
        # hl中可能不止一个时间窗口？
        for hq in hl:
            if anomaly_score == 0:
                anomaly_score = (anomaly_score + 1) * (hq['loss'] + 1)
            else:
                anomaly_score = (anomaly_score) * (hq['loss'] + 1)
        name_list = []
        # 窗口的loss超过阈值则一整个窗口判断为异常
        if anomaly_score > 6:
            name_list = []
            for i in hl:
                name_list.append(i['name'])
            logger.info(f"Anomalous queue: {name_list}")
            for i in name_list:
                pred_label["graph_4_10/"+i] = 1
            logger.info(f"Anomaly score: {anomaly_score}")

    # history_list = torch.load(f"{artifact_dir}/graph_4_11_c_history_list")
    # for hl in history_list:
    #     anomaly_score = 0
    #     for hq in hl:
    #         if anomaly_score == 0:
    #             anomaly_score = (anomaly_score + 1) * (hq['loss'] + 1)
    #         else:
    #             anomaly_score = (anomaly_score) * (hq['loss'] + 1)
    #     name_list = []
    #     if anomaly_score > beta_day7:
    #         name_list = []
    #         for i in hl:
    #             name_list.append(i['name'])
    #         logger.info(f"Anomalous queue: {name_list}")
    #         for i in name_list:
    #             pred_label[i]=1
    #         logger.info(f"Anomaly score: {anomaly_score}")

    history_list = torch.load(f"{artifact_dir}/graph_4_12_c_history_list")
    for hl in history_list:
        anomaly_score = 0
        for hq in hl:
            if anomaly_score == 0:
                anomaly_score = (anomaly_score + 1) * (hq['loss'] + 1)
            else:
                anomaly_score = (anomaly_score) * (hq['loss'] + 1)
        name_list = []
        if anomaly_score >7.15:
            name_list = []
            for i in hl:
                name_list.append(i['name'])
            logger.info(f"Anomalous queue: {name_list}")
            for i in name_list:
                pred_label["graph_4_12/"+i] = 1
            logger.info(f"Anomaly score: {anomaly_score}")

    # Calculate the metrics
    labels = ground_truth_label()
    # print(len(labels))
    y = []
    y_pred = []
    for i in labels:
        y.append(labels[i])
        y_pred.append(pred_label[i])
    # print(y)
    classifier_evaluation(y, y_pred)