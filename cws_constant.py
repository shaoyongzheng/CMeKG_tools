# coding: utf-8
import os # Add this import

l2i_dic = {"S":0, "B":1, "M":2, "E":3, "<pad>":4, "<start>":5, "<eos>":6}

i2l_dic = {0:"S", 1:"B", 2:"M", 3:"E", 4:"<pad>", 5:"<start>", 6:"<eos>"}

# 超参
max_length = 150
batch_size = 24
epochs = 10
tagset_size = len(l2i_dic)
use_cuda = False # This will be used by medical_cws.py and can be overridden by its own check
device = None # Can be set to a device index if CUDA is used, e.g., 0

# User-configurable base path for all models
BASE_MODEL_PATH = "H:/zstp/CMeKG_tools-main1" # Example path

# CWS specific paths
CWS_DATA_DIR = os.path.join(BASE_MODEL_PATH, 'cws_data') # Assuming data might also be here
CWS_MODEL_DIR = os.path.join(BASE_MODEL_PATH, 'medical_cws') # Directory for CWS model components

train_file = os.path.join(CWS_DATA_DIR, 'train.txt')
dev_file = os.path.join(CWS_DATA_DIR, 'dev.txt')
test_file = os.path.join(CWS_DATA_DIR, 'test.txt')

# Path to the BERT model used as a base for CWS (directory containing config.json, pytorch_model.bin)
CWS_BERT_PATH = os.path.join(CWS_MODEL_DIR, 'bert_base_chinese') # Or whatever the BERT model dir is named
# Path to the vocabulary file for BERT
CWS_VOCAB_PATH = os.path.join(CWS_BERT_PATH, 'vocab.txt')

# Path to the trained CWS model .pkl file
CWS_MODEL_PKL_PATH = os.path.join(CWS_MODEL_DIR, 'pytorch_model.pkl')

# Directory to save newly trained models (if training is run)
SAVE_MODEL_DIR = os.path.join(CWS_MODEL_DIR, 'saved_models')

# medical_tool_model = './data/model/pytorch_model.pkl'  # 最终工具使用的模型 # Original line, replaced by CWS_MODEL_PKL_PATH
