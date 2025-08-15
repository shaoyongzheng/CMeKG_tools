# coding:utf-8
import codecs
import torch
from torch.autograd import Variable
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import json
from utils import load_vocab
from ner_constant import (NER_BERT_PATH, NER_VOCAB_PATH, NER_MODEL_PKL_PATH,
                          tagset_size, use_cuda as NER_USE_CUDA, device as NER_DEVICE,
                          i2l_dic, l2i_dic, max_length) # Import all needed constants

from model_ner import BERT_LSTM_CRF
import os


class medical_ner(object):
    def __init__(self):
        self.use_cuda = NER_USE_CUDA
        self.device = NER_DEVICE

        self.vocab = load_vocab(NER_VOCAB_PATH)
        self.vocab_reverse = {v: k for k, v in self.vocab.items()}
        self.i2l_dic = i2l_dic
        self.l2i_dic = l2i_dic # If needed by other methods
        self.tag_dic = {"d": "疾病", "b": "身体", "s": "症状", "p": "医疗程序",
                        "e": "医疗设备", "y": "药物", "k": "科室", "m": "微生物类",
                        "i": "医学检验项目"}

        # Instantiate the model
        # The first argument to BERT_LSTM_CRF is bert_config (path to bert model dir)
        self.model = BERT_LSTM_CRF(bert_config=NER_BERT_PATH,
                                   tagset_size=tagset_size,
                                   embedding_dim=768, # BERT base embedding size
                                   hidden_dim=200,    # From original script
                                   rnn_layers=2,      # From original script
                                   dropout_ratio=0.5,
                                   dropout1=0.5,
                                   use_cuda=self.use_cuda)

        if self.use_cuda:
            self.model.to(self.device)

        # Load the trained weights
        try:
            if self.use_cuda:
                self.model.load_state_dict(torch.load(NER_MODEL_PKL_PATH, map_location=self.device))
            else:
                self.model.load_state_dict(torch.load(NER_MODEL_PKL_PATH, map_location=torch.device('cpu')))
            print(f"NER model loaded successfully from {NER_MODEL_PKL_PATH}")
        except Exception as e:
            print(f"Error loading NER model from {NER_MODEL_PKL_PATH}: {e}")
            self.model = None # Set model to None if loading fails

        if self.model: # Only set to eval if model loaded successfully
            self.model.eval()

    def from_input(self, input_str):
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
        raw_text = []
        textid = []
        textmask = []
        textlength = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                if len(line.strip())==0:
                    continue
                if len(line) > 448:
                    line = line[:448]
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
    def split_entity_input(self,label_seq):
        entity_mark = dict()
        entity_pointer = None
        for index, label in enumerate(label_seq):
            #print(f"before: {label_seq}")
            if label.split('-')[-1]=='B':
                category = label.split('-')[0]
                entity_pointer = (index, category)
                entity_mark.setdefault(entity_pointer, [label])
            elif label.split('-')[-1]=='M':
                if entity_pointer is None: continue
                if entity_pointer[1] != label.split('-')[0]: continue # Check category match
                entity_mark[entity_pointer].append(label)
            elif label.split('-')[-1]=='E':
                if entity_pointer is None: continue
                if entity_pointer[1] != label.split('-')[0]: continue # Check category match
                entity_mark[entity_pointer].append(label)
            else: # 'o' or other labels
                entity_pointer = None
           # print(entity_mark)
        return entity_mark

    def predict_sentence(self, sentence):
        # tag_dic is now self.tag_dic, initialized in __init__
        if not self.model:
            print("Model not loaded. Cannot predict.")
            return None

        if sentence == '':
            print("输入为空！请重新输入")
            return {} # Return empty dict for empty input
        if len(sentence) > max_length - 2: # Considering [CLS] and [SEP]
            print(f"输入句子过长，请输入小于{max_length-2}的长度字符！")
            sentence = sentence[:max_length-2]

        raw_text, test_ids, test_masks, test_lengths = self.from_input(sentence)
        test_dataset = TensorDataset(test_ids, test_masks, test_lengths)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=1)
        # Model is already loaded and in eval mode in __init__

        entity_list = {} # Initialize entity_list
        for i, dev_batch in enumerate(test_loader):
            sents, masks, lengths = dev_batch # Renamed sentence to sents to avoid conflict
            batch_raw_text = raw_text[i]
            sents, masks, lengths = Variable(sents), Variable(masks), Variable(lengths)
            if self.use_cuda:
                sents = sents.to(self.device)
                masks = masks.to(self.device)

            predict_tags = self.model(sents, masks)
            predict_tags.tolist() # This seems to be for inspection, original model output is used
            # predict_tags from model is already a list of tag indices for the batch
            predict_tags = [self.i2l_dic[t.item()] for t in predict_tags[0]] # Use self.i2l_dic
            predict_tags = predict_tags[:len(batch_raw_text)] # Trim to actual length
            pred = predict_tags[1:-1] # Remove [CLS] and [SEP] tags
            current_raw_text = batch_raw_text[1:-1] # Remove [CLS] and [SEP] tokens
            entity_mark = self.split_entity_input(pred)
            # entity_list is already initialized
            if entity_mark:
                for item, ent_tags in entity_mark.items(): # ent is a list of tags like ['d-B', 'd-M', 'd-E']
                    entity_text = ''
                    start_index, category_short = item[0], item[1]

                    for k in range(len(ent_tags)):
                        entity_text += current_raw_text[start_index + k]

                    entity_type_full = self.tag_dic.get(category_short, "未知类型") # Use self.tag_dic

                    # If multiple entities of the same type, store as a list or append
                    if entity_type_full not in entity_list:
                        entity_list[entity_type_full] = []
                    entity_list[entity_type_full].append(entity_text)
            # print(entity_list)
        return entity_list

    def predict_file(self, input_file, output_file):
        # tag_dic is now self.tag_dic
        if not self.model:
            print("Model not loaded. Cannot predict.")
            return

        raw_text_list, test_ids, test_masks, test_lengths = self.from_txt(input_file) # raw_text is now raw_text_list
        test_dataset = TensorDataset(test_ids, test_masks, test_lengths)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=1) # batch_size is 1
        # Model is already loaded and in eval mode in __init__

        op_file = codecs.open(output_file, 'w', 'utf-8')
        for i, dev_batch in enumerate(test_loader):
            sents, masks, lengths = dev_batch # Renamed sentence to sents
            batch_raw_text_tokens = raw_text_list[i] # Get the tokenized text for current batch item
            sents, masks, lengths = Variable(sents), Variable(masks), Variable(lengths)
            if self.use_cuda:
                sents = sents.to(self.device)
                masks = masks.to(self.device)

            predict_tags_batch = self.model(sents, masks) # model output is batch_size x seq_len
            # Process each item in the batch (though batch_size is 1 here)
            current_predict_tags_indices = predict_tags_batch[0] # Get first (and only) item's tags

            predict_tags_labels = [self.i2l_dic[t.item()] for t in current_predict_tags_indices] # Use self.i2l_dic
            predict_tags_labels = predict_tags_labels[:len(batch_raw_text_tokens)] # Trim to actual length
            pred_labels = predict_tags_labels[1:-1] # Remove [CLS] and [SEP] tags
            current_raw_text_tokens = batch_raw_text_tokens[1:-1] # Remove [CLS] and [SEP] tokens

            entity_mark = self.split_entity_input(pred_labels)
            entity_list = {} # Initialize for each sentence
            if entity_mark:
                for item, ent_tags in entity_mark.items():
                    entity_text = ''
                    start_index, category_short = item[0], item[1]
                    for k in range(len(ent_tags)):
                        if start_index + k < len(current_raw_text_tokens): # Boundary check
                           entity_text += current_raw_text_tokens[start_index + k]

                    entity_type_full = self.tag_dic.get(category_short, "未知类型") # Use self.tag_dic
                    if entity_type_full not in entity_list:
                        entity_list[entity_type_full] = []
                    entity_list[entity_type_full].append(entity_text)

            op_file.write("".join(current_raw_text_tokens)) # Write original sentence text
            op_file.write("\n")
            op_file.write(json.dumps(entity_list, ensure_ascii=False)) # Write extracted entities
            op_file.write("\n")

        op_file.close()
        print('处理完成！')
        print(f"结果保存至 {output_file}")


if __name__ == "__main__":
    sentence = "抑郁症受遗传的影响。在抑郁症青少年中，约25%～33%的家庭有一级亲属的发病史，是没有抑郁症青少年家庭发病的2倍。"
    print(f"Input sentence: {sentence}")

    my_ner_predictor = medical_ner() # Renamed for clarity
    if hasattr(my_ner_predictor, 'model') and my_ner_predictor.model is not None:
        try:
            extracted_entities = my_ner_predictor.predict_sentence(sentence)
            print("--- Extracted Entities ---")
            print(json.dumps(extracted_entities, ensure_ascii=False, indent=2))

            # Example for predict_file (requires creating a dummy input file)
            # dummy_input_file = "dummy_ner_input.txt"
            # dummy_output_file = "dummy_ner_output.txt"
            # with open(dummy_input_file, "w", encoding="utf-8") as f:
            #     f.write(sentence + "\n")
            #     f.write("糖尿病的典型症状包括多饮、多食、多尿和体重减轻。\n")
            # print(f"\n--- Predicting from file {dummy_input_file} ---")
            # my_ner_predictor.predict_file(dummy_input_file, dummy_output_file)

        except Exception as e:
            print(f"Error during NER prediction: {e}")
    else:
        print("NER Model not loaded, skipping prediction.")
