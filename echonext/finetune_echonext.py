#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import json
from util import save_state_dict, my_eval_with_dynamic_thresh, combo_eval
from finetune_model import ft_12lead_ECGFounder
import resnet
import net1d
from dataset import EchoNextClip, EchoNextDataset

ECHONEXT = "echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1"

def get_data(storage, tasks, batch_size, subsample_size=-1, seed=42):
    all_labels = pd.read_csv(os.path.join(storage, ECHONEXT, "echonext_metadata_100k.csv"))
    train_df = all_labels.loc[all_labels["split"] == "train"].reset_index()[tasks]
    val_df = all_labels.loc[all_labels["split"] == "val"].reset_index()[tasks]
    test_df = all_labels.loc[all_labels["split"] == "test"].reset_index()[tasks]

    if subsample_size < 1:
        train_sample = train_df
    else:
        # stratified on first task (multilabel stratified is non-trivial)
        frac = subsample_size / train_df.shape[0]
        train_sample = train_df.groupby(tasks[0]).sample(frac=frac, random_state=seed)

    # clip is not needed, all samples are 10 seconds
    #train_dataset = EchoNextDataset(ecg_path=os.path.join("data", ECHONEXT, "EchoNext_train_waveforms.npy"),
    #                                                      labels_df=train_df,
    #                                                      transform=EchoNextClip(train=True, w=2500))
    train_dataset = EchoNextDataset(ecg_path=os.path.join(storage, ECHONEXT, "EchoNext_train_waveforms.npy"),
                                                          labels_df=train_sample)
    val_dataset = EchoNextDataset(ecg_path=os.path.join(storage, ECHONEXT, "EchoNext_val_waveforms.npy"),
                                                          labels_df=val_df[:1000])
    test_dataset = EchoNextDataset(ecg_path=os.path.join(storage, ECHONEXT, "EchoNext_test_waveforms.npy"),
                                                          labels_df=test_df)

    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    valloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return trainloader, valloader, testloader

def get_pretrained_model(cp_path, n_classes, device):
    model = ft_12lead_ECGFounder(device,
                                 cp_path,
                                 n_classes, linear_prob=False, use_do=True)
    return model

def get_model(n_classes, device):
    model = net1d.Net1D(
        in_channels=12, 
        base_filters=64, #64
        ratio=1, 
        filter_list=[64, 160, 160, 400, 400, 1024, 1024], #[64, 160, 160, 400, 400, 1024, 1024]
        m_blocks_list=[2,2,2,3,3,4,4], 
        kernel_size=16, 
        stride=2, 
        groups_width=16,
        verbose=False, 
        use_bn=False,
        use_do=False,
        n_classes=1)

    return model.to(device)

def train_loop(model, trainloader, valloader, testloader, config, report_file, cp_path, cp_name, device):
    best_epoch = -1
    best_val_auroc = 0.
    step = 0
    current_lr = config["train"]["lr"]
    all_res = []
    pos_neg_counts = {}
    total_steps_per_epoch = len(trainloader)
    eval_steps = total_steps_per_epoch

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["train"]["lr"], weight_decay=config["train"]["weight_decay"])
    #scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=config["train"]["patience"], factor=0.1, mode='max')
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.1, mode='max')

    for epoch in range(config["train"]["epochs"]):
        ### train
        for batch in tqdm(trainloader,desc='Training'):
            input_x, input_y = tuple(t.to(device) for t in batch)
            outputs = model(input_x)
            loss = criterion(outputs, input_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

            if step % eval_steps == 0:

                # val
                model.eval()
                all_gt = []
                all_pred_prob = []
                with torch.no_grad():
                    for batch_idx, batch in enumerate(valloader):
                        input_x, input_y = tuple(t.to(device) for t in batch)
                        logits = model(input_x)
                        pred = torch.sigmoid(logits)
                        all_pred_prob.append(pred.cpu().data.numpy())
                        all_gt.append(input_y.cpu().data.numpy())
                all_pred_prob = np.concatenate(all_pred_prob)
                all_gt = np.concatenate(all_gt)
                all_gt = np.array(all_gt)
                res_val, res_val_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre = my_eval_with_dynamic_thresh(all_gt, all_pred_prob)
                val_auroc = res_val
                is_best = bool(val_auroc > best_val_auroc)

                # test
                model.eval()
                all_gt = []
                all_pred_prob = []
                with torch.no_grad():
                    for batch_idx, batch in enumerate(testloader):
                        input_x, input_y = tuple(t.to(device) for t in batch)
                        logits = model(input_x)
                        pred = torch.sigmoid(logits)
                        all_pred_prob.append(pred.cpu().data.numpy())
                        all_gt.append(input_y.cpu().data.numpy())
                all_pred_prob = np.concatenate(all_pred_prob)
                all_gt = np.concatenate(all_gt)
                all_gt = np.array(all_gt)
                mean_metrics_dict, metrics_per_task_dict, ci_per_task_dict, optimal_thresholds = combo_eval(all_gt, all_pred_prob, n_bootstrap=10)
                res_test_auroc = metrics_per_task_dict["AUROC"]
                res_test_sens = metrics_per_task_dict["Sensitivity"]
                res_test_spec = metrics_per_task_dict["Specificity"]
                res_test_auprc = metrics_per_task_dict["AUPRC"]
                res_test_auroc_ci = ci_per_task_dict["AUROC"]

                print('Epoch {} step {}, val: {:.4f}, test: {:.4f} '.format(epoch, step, res_val, res_test_auroc[0]))

                ### save model and res
                if epoch < config["train"].get("burnin", 0):
                    best_epoch = epoch
                elif is_best:
                    best_val_auroc = val_auroc
                    print('==> Saving a new val best!')
                    save_state_dict(model.state_dict(), {
                        'epoch': epoch,
                        'step': step,
                        'val_auroc': val_auroc,
                        "cp_name": cp_name
                    }, cp_path)
                    best_epoch = epoch
                    
                for i, task in enumerate(config["tasks"]):
                    pos_count = testloader.dataset.labels_df[task].sum()
                    neg_count = len(testloader.dataset.labels_df) - pos_count
                    auc_lb, auc_rb = res_test_auroc_ci[i]
                    all_res.append([task, epoch, res_test_auroc[i], auc_lb, auc_rb, res_test_sens[i], res_test_spec[i],
                                    res_test_auprc[i], optimal_thresholds[i], pos_count, neg_count])

                columns = ['Field_ID', 'epoch', 'AUROC', 'CI_l', 'CI_u', 'sensitivity', 'specificity', 'auprc', 'thres', 'pos_num','neg_num']
                df = pd.DataFrame(all_res, columns=columns)
                df.to_csv(report_file, index=False, float_format='%.5f')
                
                scheduler.step(val_auroc)
                ### early stop
                current_lr = optimizer.param_groups[0]['lr']
                if current_lr < config["train"]["early_stop_lr"] or epoch > best_epoch + config["train"]["patience"]:
                    print("Early stop")
                    return
                    
                model.train() # set back to train

def run_train(config, storage, model_cp, subsample_size, report_file, device, seed):
    trainloader, valloader, testloader = get_data(storage, config["tasks"], config["train"]["batch_size"],
            subsample_size, seed)

    n_classes = len(config["tasks"])
    if subsample_size > 0:
        cp_name = f"subsample_{subsample_size}"
    else:
        cp_name = "full"
    if config["model"] == "ecgfounder":
        cp_path = os.path.dirname(model_cp)
        model = get_pretrained_model(model_cp, n_classes, device)
    elif config["model"] == "resnet":
        cp_path = model_cp  # from scratch, so we only provide a directory
        model = resnet.get_model(n_classes, seed=seed, device=device)
    train_loop(model, trainloader, valloader, testloader, config, report_file, cp_path, cp_name, device)

