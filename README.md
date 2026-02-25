code_rnn/
├─ parameters_list.json          
├─ rnn_digest.txt                

├─ alm_data/                     
│  ├─ 0.average.py               
│  ├─ bpod_parse.py              
│  ├─ utils_alm.py               

├─ legacy_rnn/                   # original SingleTrialLicks, for reference
│  ├─ model.py
│  ├─ training.py
│  ├─ main_train.py
│  ├─ main_test.py
│  ├─ cross_validating.py
│  ├─ utils.py
│  ├─ losses.py                  
│  ├─ plotting.py                

├─ current_rnn/                  # current-based RNN for ALM
│  ├─ model_current.py           
│  ├─ data_alm_current.py        
│  ├─ training_current.py        
│  ├─ losses.py                  # reused
│  ├─ plotting.py                # reused
│  ├─ main_train_alm_current.py  
│  ├─ eval_current_alm.py            
│  ├─ multi_session.py           # TODO