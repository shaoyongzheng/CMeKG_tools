# coding:utf-8
import codecs
import torch
from torch.autograd import Variable
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

from utils import load_vocab
# Import new path constants and other necessary constants
from cws_constant import (max_length, tagset_size, use_cuda as CWS_USE_CUDA, device as CWS_DEVICE,
                          CWS_BERT_PATH, CWS_VOCAB_PATH, CWS_MODEL_PKL_PATH, i2l_dic, l2i_dic) # Import i2l_dic and l2i_dic

from model_cws import BERT_LSTM_CRF
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2" # User should manage this

class medical_seg(object):
    def __init__(self):
        # Use cuda settings from cws_constant or determine dynamically
        if torch.cuda.is_available() and CWS_USE_CUDA: # Respect constant's preference
            # Assumes CWS_DEVICE from cws_constant.py is an int (e.g., 0) or None
            # If CWS_DEVICE is a string like "cuda:0", it can be used directly.
            # For simplicity, using a fixed index 0 if CWS_USE_CUDA is true.
            # User might need to configure CWS_DEVICE in cws_constant.py for specific GPU.
            self.device = torch.device(f"cuda:{CWS_DEVICE}" if CWS_DEVICE is not None else "cuda:0")
            self.use_cuda = True
        else:
            self.device = torch.device("cpu")
            self.use_cuda = False

        self.vocab = load_vocab(CWS_VOCAB_PATH)
        self.vocab_reverse = {v: k for k, v in self.vocab.items()} # Keep this if used
        self.i2l_dic = i2l_dic # Make i2l_dic available to methods
        self.l2i_dic = l2i_dic # Make i2l_dic available to methods

        # Instantiate the model
        # Ensure BERT_LSTM_CRF can accept self.use_cuda
        # The first argument to BERT_LSTM_CRF is bert_config (path to bert model dir)
        self.model = BERT_LSTM_CRF(bert_config=CWS_BERT_PATH,
                                   tagset_size=tagset_size,
                                   embedding_dim=768, # BERT base embedding size
                                   hidden_dim=200, # Example, ensure this matches original
                                   rnn_layers=2,   # Example, ensure this matches original
                                   dropout_ratio=0.5, # Example
                                   dropout1=0.5,    # Example
                                   use_cuda=self.use_cuda)

        if self.use_cuda:
            self.model.to(self.device) # Correct way to move model to device

        # Load the trained weights
        # Ensure the CWS_MODEL_PKL_PATH is correct and accessible
        try:
            # Check if on GPU before mapping location
            if self.use_cuda:
                self.model.load_state_dict(torch.load(CWS_MODEL_PKL_PATH, map_location=self.device))
            else:
                self.model.load_state_dict(torch.load(CWS_MODEL_PKL_PATH, map_location=torch.device('cpu')))
            print(f"CWS model loaded successfully from {CWS_MODEL_PKL_PATH}")
        except Exception as e:
            print(f"Error loading CWS model from {CWS_MODEL_PKL_PATH}: {e}")
            # Handle error appropriately, maybe raise it or set model to None

        self.model.eval() # Set to evaluation mode once after loading

    def from_input(self, input_str):
        # 单行的输入
        raw_text = []
        textid = []
        textmask = []
        textlength = []
        text = ['[CLS]'] + [x for x in input_str] + ['[SEP]']
        raw_text.append(text)
        cur_len = len(text)
        # raw_textid = [self.vocab[x] for x in text] + [0] * (max_length - cur_len)
        raw_textid = [self.vocab[x] for x in text if self.vocab.__contains__(x)] + [0] * (max_length - cur_len)
        textid.append(raw_textid)
        raw_textmask = [1] * cur_len + [0] * (max_length - cur_len)
        textmask.append(raw_textmask)
        textlength.append([cur_len])
        textid = torch.LongTensor(textid)
        textmask = torch.LongTensor(textmask)
        textlength = torch.LongTensor(textlength)
        return raw_text, textid, textmask, textlength

    def from_txt(self, input_path):
        # 多行输入
        raw_text = []
        textid = []
        textmask = []
        textlength = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                if len(line) > 148:
                    line = line[:148]
                temptext = ['[CLS]'] + [x for x in line[:-1]] + ['[SEP]']
                cur_len = len(temptext)
                raw_text.append(temptext)

                tempid = [self.vocab[x] for x in temptext[:cur_len]] + [0] * (max_length - cur_len)
                textid.append(tempid)
                textmask.append([1] * cur_len + [0] * (max_length - cur_len))
                textlength.append([cur_len])

        textid = torch.LongTensor(textid)
        textmask = torch.LongTensor(textmask)
        textlength = torch.LongTensor(textlength)
        return raw_text, textid, textmask, textlength

    def recover_to_text(self, pred, raw_text):
        # 输入[标签list]和[原文list],batch为1
        pred = [self.i2l_dic[t.item()] for t in pred[0]] # Use self.i2l_dic
        pred = pred[:len(raw_text)]
        pred = pred[1:-1]
        raw_text = raw_text[1:-1]
        raw = ""
        res = ""
        for tag, char in zip(pred, raw_text):
            res += char
            if tag in ["S", 'E']:
                res += ' '
            raw += char
        return raw, res

    def predict_sentence(self, sentence):
        if sentence == '':
            print("输入为空！请重新输入")
            return
        if len(sentence) > 148:
            print("输入句子过长，请输入小于148的长度字符！")
            sentence = sentence[:148]
        raw_text, test_ids, test_masks, test_lengths = self.from_input(sentence)

        test_dataset = TensorDataset(test_ids, test_masks, test_lengths)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=1)
        # Model is already loaded and in eval mode in __init__

        for i, dev_batch in enumerate(test_loader):
            sentence, masks, lengths = dev_batch
            batch_raw_text = raw_text[i]
            sentence, masks, lengths = Variable(sentence), Variable(masks), Variable(lengths)
            if self.use_cuda: # Use self.use_cuda
                sentence = sentence.to(self.device) # Use .to(self.device)
                masks = masks.to(self.device)       # Use .to(self.device)

            predict_tags = self.model(sentence, masks)
            predict_tags.tolist()

            raw, res = self.recover_to_text(predict_tags, batch_raw_text)
            #print("输入：", raw)
            #print("结果：", res)
        return res

    def predict_file(self, input_file, output_file):
        # raw_text, test_ids, test_masks, test_lengths = self.from_txt("./data/raw_text.txt")
        raw_text, test_ids, test_masks, test_lengths = self.from_txt(input_file)

        test_dataset = TensorDataset(test_ids, test_masks, test_lengths)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=1)
        # Model is already loaded and in eval mode in __init__

        op_file = codecs.open(output_file, 'w', 'utf-8')
        for i, dev_batch in enumerate(test_loader):
            sentence, masks, lengths = dev_batch
            batch_raw_text = raw_text[i]
            sentence, masks, lengths = Variable(sentence), Variable(masks), Variable(lengths)
            if self.use_cuda: # Use self.use_cuda
                sentence = sentence.to(self.device) # Use .to(self.device)
                masks = masks.to(self.device)       # Use .to(self.device)

            predict_tags = self.model(sentence, masks)
            predict_tags.tolist()

            raw, res = self.recover_to_text(predict_tags, batch_raw_text)
            op_file.write(res + '\n')

        op_file.close()
        print('处理完成！')
        print("results have been stored in {}".format(output_file))


if __name__ == "__main__":

    meg = medical_seg()
    # meg.predict_file('./data/raw_text.txt', './data/out_raw.txt')
    # Example sentence for testing
    test_sentence = "肾上腺由皮质和髓质两个功能不同的内分泌器官组成，皮质分泌肾上腺皮质激素，髓质分泌儿茶酚胺激素。"
    # Check if model loaded correctly before predicting
    if hasattr(meg, 'model') and meg.model is not None:
        try:
            res = meg.predict_sentence(test_sentence)
            print(f"Input: {test_sentence}")
            print(f"Output: {res}")
        except Exception as e:
            print(f"Error during prediction: {e}")
    else:
        print("Model not loaded, skipping prediction.")
