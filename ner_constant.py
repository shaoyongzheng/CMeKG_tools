# -*- coding: utf-8 -*-
import os # Add this import
import torch # Ensure torch is imported
# tag-entity:{d:疾病 s:临床表现 b:身体 e:医疗设备 p:医疗程序 m:微生物类 k:科室 i:医学检验项目 y:药物}
l2i_dic = {"o": 0, "d-B": 1, "d-M": 2, "d-E": 3, "s-B": 4, "s-M": 5,"s-E": 6,
           "b-B": 7, "b-M": 8, "b-E": 9, "e-B": 10, "e-M": 11, "e-E": 12, "p-B": 13, "p-M": 14, "p-E": 15, "m-B": 16,"m-M": 17,
           "m-E": 18, "k-B": 19, "k-M": 20, "k-E": 21, "i-B": 22, "i-M": 23,"i-E": 24, "y-B": 25, "y-M": 26, "y-E": 27,"<pad>":28,"<start>": 29, "<eos>": 30}

i2l_dic = {0: "o", 1: "d-B", 2: "d-M", 3: "d-E", 4: "s-B", 5: "s-M",
           6: "s-E", 7: "b-B", 8: "b-M", 9: "b-E", 10: "e-B", 11: "e-M", 12: "e-E",13:"p-B", 14:"p-M", 15:"p-E",
           16: "m-B", 17: "m-M", 18: "m-E", 19: "k-B",20: "k-M", 21: "k-E",
          22: "i-B", 23: "i-M", 24: "i-E", 25: "y-B", 26: "y-M", 27: "y-E", 28: "<pad>",29:"<start>", 30:"<eos>"}

# User-configurable base path for all models
BASE_MODEL_PATH = "H:/zstp/CMeKG_tools-main1" # Example path

# NER specific paths
NER_MODEL_DIR = os.path.join(BASE_MODEL_PATH, 'medical_ner') # Directory for NER model components
NER_DATA_DIR = os.path.join(BASE_MODEL_PATH, 'ner_data') # Example, adjust if needed

# Path to the BERT model used as a base for NER (directory containing config.json, pytorch_model.bin)
# Assuming 'bert_base_chinese' or similar is the name of the bert model directory
NER_BERT_PATH = os.path.join(NER_MODEL_DIR, 'bert_base_chinese')
# Path to the vocabulary file for BERT
NER_VOCAB_PATH = os.path.join(NER_BERT_PATH, 'vocab.txt')

# Path to the trained NER model .pkl file
NER_MODEL_PKL_PATH = os.path.join(NER_MODEL_DIR, 'model.pkl') # Original name was model.pkl

# Paths for training data (if these are to be used by train_ner.py via this file)
train_file = os.path.join(NER_DATA_DIR, 'train.txt') # Was './data/train_data.txt'
dev_file = os.path.join(NER_DATA_DIR, 'dev.txt') # Was './data/val_data.txt'
test_file = os.path.join(NER_DATA_DIR, 'test.txt') # Was './data/test_data.txt'

save_model_dir = os.path.join(NER_MODEL_DIR, 'saved_models/') # Was './data/model/'

max_length = 450 # Kept from original
batch_size = 1 # Kept from original
epochs = 30 # Kept from original
tagset_size = len(l2i_dic) # Kept from original

# Standardize use_cuda and device definition
use_cuda = torch.cuda.is_available()
if use_cuda:
    device = torch.device("cuda", 0) # Default to GPU 0 if available
    # For specific GPU, os.environ["CUDA_VISIBLE_DEVICES"] = "0,1" etc. should be managed by user
    # Or device = torch.device("cuda:X") where X is the desired GPU index.
else:
    device = torch.device("cpu")

# vocab_file = './data/my_bert/vocab.txt' # Replaced by NER_VOCAB_PATH
# medical_tool_model = './data/model/model.pkl' # Replaced by NER_MODEL_PKL_PATH