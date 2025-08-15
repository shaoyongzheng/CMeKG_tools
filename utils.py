# coding: utf-8
from cws_constant import *



class InputFeatures(object):
    def __init__(self, text, label, input_id, label_id, input_mask, length):
        self.text = text
        self.label = label
        self.input_id = input_id
        self.label_id = label_id
        self.input_mask = input_mask
        self.lenght = length


def load_vocab(vocab_file):
    """Loads a vocabulary file into a dictionary."""
    vocab = {}
    index = 0
    with open(vocab_file, "r", encoding="utf-8") as reader:
        while True:
            token = reader.readline()
            if not token:
                break
            token = token.strip()
            vocab[token] = index
            index += 1
    return vocab


def load_file(file_path):
    contents = open(file_path, encoding='utf-8').readlines()
    text = []
    label = []
    texts = []
    labels = []
    for line in contents:
        if line != '\n':
            line = line.strip().split('\t')
            text.append(line[0])
            label.append(line[-1])
        else:
            texts.append(text)
            labels.append(label)
            text = []
            label = []
    return texts, labels


def load_data(file_path, max_length, label_dic, vocab):
    # 返回InputFeatures的list
    texts, labels = load_file(file_path)
    assert len(texts) == len(labels)
    result = []
    for i in range(len(texts)):
        assert len(texts[i]) == len(labels[i])
        token = texts[i]
        label = labels[i]
        if len(token) > max_length - 2:
            token = token[0:(max_length - 2)]
            label = label[0:(max_length - 2)]

        tokens_f = ['[CLS]'] + token + ['[SEP]']
        label_f = ["<start>"] + label + ['<eos>']

        input_ids = [int(vocab[i]) if i in vocab else int(vocab['[UNK]']) for i in tokens_f]
        label_ids = [label_dic[i] for i in label_f]
        input_mask = [1] * len(input_ids)

        length = [len(tokens_f)]

        while len(input_ids) < max_length:
            input_ids.append(0)
            input_mask.append(0)
            label_ids.append(label_dic['<pad>'])
        assert len(input_ids) == max_length
        assert len(input_mask) == max_length
        assert len(label_ids) == max_length
        feature = InputFeatures(text=tokens_f, label=label_f, input_id=input_ids, input_mask=input_mask,
                                label_id=label_ids, length=length)
        result.append(feature)

    return result


def recover_label(pred_var, gold_var, l2i_dic, i2l_dic):
    assert len(pred_var) == len(gold_var)
    pred_variable = []
    gold_variable = []
    for i in range(len(gold_var)):
        start_index = gold_var[i].index(l2i_dic['<start>'])
        end_index = gold_var[i].index(l2i_dic['<eos>'])
        pred_variable.append(pred_var[i][start_index:end_index])
        gold_variable.append(gold_var[i][start_index:end_index])

    pred_label = []
    gold_label = []
    for j in range(len(gold_variable)):
        pred_label.append([i2l_dic[t] for t in pred_variable[j]])
        gold_label.append([i2l_dic[t] for t in gold_variable[j]])

    return pred_label, gold_label


class SegmenterEvaluation():
    def evaluate(self, original_labels, predict_labels):
        right, predict = self.get_order(original_labels, predict_labels)
        print('right, predict: ', right, predict)
        right_count = self.rightCount(right, predict)
        if right_count == 0:
            recall = 0
            precision = 0
            f1 = 0
            error = 1
        else:
            recall = right_count / len(right)
            precision = right_count / len(predict)
            f1 = (2 * recall * precision) / (precision + recall)
            error = (len(predict) - right_count) / len(right)
        return precision, recall, f1, error, right, predict

    def rightCount(self, rightList, predictList):
        count = set(rightList) & set(predictList)
        return len(count)

    def get_order(self, original_labels, predict_labels):

        assert len(original_labels) == len(predict_labels)

        start = 1
        end = len(original_labels) - 1  # 当 len(original_labels) -1 > 1的时候,只要有一个字就没问题
        # 按照origin的长度，且删去开头结尾符
        original_labels = original_labels[start:end]
        predict_labels = predict_labels[start:end]

        def merge(labelList):
            # 输入标签字符串，返回一个个词的(begin,end+1)元组
            new_label = []
            chars = ""
            for i, label in enumerate(labelList):
                if label not in ("B", "M", "E", "S"):  # 可能是其他标签
                    if len(chars) != 0:
                        new_label.append(chars)
                    new_label.append(label)
                    chars = ""
                elif label == "B":
                    if len(chars) != 0:
                        new_label.append(chars)
                    chars = "B"
                elif label == "M":
                    chars += "M"
                elif label == "S":
                    if len(chars) != 0:
                        new_label.append(chars)
                    new_label.append("S")
                    chars = ""
                else:
                    new_label.append(chars + "E")
                    chars = ""
            if len(chars) != 0:
                new_label.append(chars)
            orderList = []
            start = 0
            end = 0
            for each in new_label:
                end = start + len(each)
                orderList.append((start, end))
                start = end

            return orderList

        right = merge(original_labels)
        predict = merge(predict_labels)
        return right, predict


def get_f1(gold_label, pred_label):
    assert len(gold_label) == len(pred_label)
    sege = SegmenterEvaluation()
    total_right = 0
    total_pred = 0
    total_gold = 0
    for i in range(len(gold_label)):
        temp_gold, temp_predict = sege.get_order(gold_label[i], pred_label[i])
        temp_right = sege.rightCount(temp_gold, temp_predict)
        total_right += temp_right
        total_gold += len(temp_gold)
        total_pred += len(temp_predict)
    recall = total_right / total_gold
    precision = total_right / total_pred
    f1 = (2 * recall * precision) / (precision + recall)
    return precision, recall, f1


def save_model(path, model, epoch):
    pass


def load_model(path, model):
    return model


if __name__ == "__main__":
    pass


def get_ner_fmeasure(golden_labels_list, predict_labels_list, label_type="BIO"):
    """
    Calculate P, R, F1 for NER tasks.
    Args:
        golden_labels_list: list of lists of golden tags (e.g., [['B-PER', 'I-PER', 'O'], ['B-LOC']])
        predict_labels_list: list of lists of predicted tags
        label_type: one of ["BIO", "BIOES"]
    Returns:
        A tuple: (token_accuracy, precision, recall, f1_score)
                 Note: token_accuracy is returned as 0.0 as it's not typically the primary NER metric.
    """
    assert len(golden_labels_list) == len(predict_labels_list)

    correct_entities = 0
    predicted_entities = 0
    true_entities = 0

    def get_entities(seq, label_type="BIO"):
        entities = []
        current_entity = None # tuple: ((start_idx, end_idx), entity_type_str)

        for i, label in enumerate(seq):
            # Handle 'O' or empty/None labels explicitly
            if not label or label == 'O': # Treat empty or None string as 'O'
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                continue

            parts = label.split('-')
            if len(parts) < 2: # Not a valid B, I, E, S tag, treat as O
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                continue

            tag_type = parts[0]
            entity_type = parts[-1]

            if label_type == "BIOES":
                if tag_type == 'S':
                    if current_entity: # Should ideally not happen if prev was not O
                        entities.append(current_entity)
                    entities.append(((i, i), entity_type))
                    current_entity = None
                elif tag_type == 'B':
                    if current_entity: # Error in sequence or previous entity not closed
                        entities.append(current_entity)
                    current_entity = ((i, -1), entity_type) # Mark start, end undecided
                elif tag_type == 'I': # BIOES uses I, not M. Treat M as I.
                    if current_entity and current_entity[1] == entity_type and current_entity[0][1] == -1:
                        pass # Still in middle of the entity
                    else: # Error or unexpected I
                        if current_entity: entities.append(current_entity)
                        current_entity = None
                elif tag_type == 'E':
                    if current_entity and current_entity[1] == entity_type and current_entity[0][1] == -1: # Check if type matches and entity is open
                        current_entity = ((current_entity[0][0], i), entity_type)
                        entities.append(current_entity)
                        current_entity = None
                    else: # Error or unexpected E
                        if current_entity: entities.append(current_entity) # Close previous if any
                        # Potentially treat E as S if no B is open, or as an error
                        # For strictness, if no current_entity or type mismatch, this E is part of an invalid sequence.
                        current_entity = None

            elif label_type == "BIO":
                if tag_type == 'B':
                    if current_entity: # Previous entity was not closed by an O tag
                        entities.append(current_entity)
                    current_entity = ((i, i), entity_type) # Start new entity
                elif tag_type == 'I':
                    if current_entity and current_entity[1] == entity_type:
                        # Extend current entity's end index
                        current_entity = ((current_entity[0][0], i), entity_type)
                    else: # 'I' without a preceding 'B' or 'I' of the same type, or after 'O'
                        if current_entity: entities.append(current_entity) # Close previous if any
                        # BIO interpretation: an I without proper start is often an error or sometimes treated as B
                        # For strict evaluation, could ignore this I or start a new entity if policy allows
                        current_entity = None # Reset/ignore malformed I tag start

            # This check is now implicitly handled by the 'O' check at the beginning of the next iteration,
            # or by the final check after the loop.
            # if i == len(seq) - 1 and current_entity:
            #    entities.append(current_entity)
            #    current_entity = None

        # After loop, if an entity is still open (e.g. sequence ends with B-TAG or I-TAG)
        if current_entity:
            if label_type == "BIOES" and current_entity[0][1] == -1 : # Unclosed B/I in BIOES is invalid
                 pass # Invalid entity, ignore or handle as error
            else: # For BIO, or validly ended BIOES (though E or S should close it)
                entities.append(current_entity)
        return set(entities)

    for golden_labels, predict_labels in zip(golden_labels_list, predict_labels_list):
        true_entities_in_seq = get_entities(golden_labels, label_type)
        predict_entities_in_seq = get_entities(predict_labels, label_type)

        correct_entities += len(true_entities_in_seq & predict_entities_in_seq)
        predicted_entities += len(predict_entities_in_seq)
        true_entities += len(true_entities_in_seq)

    if predicted_entities == 0:
        precision = 0.0
    else:
        precision = correct_entities / predicted_entities

    if true_entities == 0:
        recall = 0.0 # Or 1.0 if predicted_entities is also 0 (debated)
    else:
        recall = correct_entities / true_entities

    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    # Returning 0.0 for acc (token-level accuracy) as it's not calculated here
    # and to match the expected tuple size (acc, p, r, f) from train_ner.py context.
    return 0.0, precision, recall, f1
