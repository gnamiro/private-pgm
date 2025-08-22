
import sys
import os
sys.path.append('./mechanisms')

import pandas as pd
import numpy as np
from mbi import Dataset

import mst as mst
import our_mst as cmst
# import mst_constraint as hard_mst

import time




degree = 2
num_marginals = None
max_cells = 100000
delta = 1e-9
cv = [0, 1, 2, 3, 4]

data_path = '../data/Compas_S_Y'
file_name = 'Compas'
protected_attr = 'race'

protected=['race'] 
outcome=['is-recid'] 
admissible=['c-charge-degree']
inadmissible=['age-cat', 'priors-count']

FRACTIONS = [1]


eps = [0.1, 1, 10]

cv = [0, 1, 2, 3, 4]
summary_records = []


for i in cv:
    for f in FRACTIONS:
        for e in eps:
            # for r in range(8):
            min_marginal_loss = float('inf')
            min_reg_loss = float('inf')
            min_total_grad = float('inf')
            min_auc_reg = 0.0
            max_marginal_loss = 0.0
            max_auc = [0.0, 0.0]
            min_marg_auc = 0.0
            max_marg_auc = 0.0
            
            auc_list = []
            marg_losses, reg_losses = [], []

            for cmi_ratio in np.arange(0.001, 0.003, 0.005):
                # print(f"[INFO]cv:{i} and fraction: {f} and eps:{e} and mech:{mech} with cmi: {cmi_ratio}")
                dataset = f'{data_path}/cs={i}/train.csv'
                domain = f'{data_path}/domain.json'
                degree = 10
                # degree = 500
                # degree = 550
                degree = 100
                
                # while True:
                #     try:
                print(f"[INFO] cv:{i} and fraction: {f} and eps:{e} with cmi: {cmi_ratio}, degree: {degree}")
                data = Dataset.load(dataset, domain)
                start_time = time.time()
                model, decode_fn = cmst.MST(data, e, delta, 
                                                cmi_ratio=cmi_ratio, 
                                                degree=degree,
                                                protected=protected_attr)

                # model, decode_fn = hard_mst.MST(data, e, delta, 
                #                                 protected=protected, 
                #                                 outcome=outcome, 
                #                                 admissible=admissible, 
                #                                 inadmissible=inadmissible)

                synth = model.synthetic_data()
                synth = decode_fn(synth)
                data = synth.df
                save_path = f"{data_path}/cs={i}/hard_constraint/eps={str(e)}/results_mst_hard_{i}.csv"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                data.to_csv(save_path, index=False);
               
