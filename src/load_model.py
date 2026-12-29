from configs import config
from configs.config import torch

from src.preprocessing import Preprocessing, sequence, pickle, pd
from src.utils import clean_text, plot_confusion_matrix, spacy_tokenizer, calc_metrics
from src.model import LstmPhishingDetector, CnnPhishingDetector
from src.dataset import DataLoader, DatasetMaper

from tqdm import tqdm
import time

def load_new_data_and_predict(model, tokenizer):
    net = Preprocessing()

    model, tokenizer = model, tokenizer
    
    df = pd.read_csv(config.TESTING_FILE)
    df["emails"] = df["emails"].apply(clean_text)
    df["tokens"] = df["emails"].apply(spacy_tokenizer)
    df["strings"] = df["tokens"].str.join(' ')
    Y = df["label"].values
    
    seq = tokenizer.texts_to_sequences(df["strings"].values)
    new_seq = sequence.pad_sequences(seq, maxlen=net.max_len)

    only_phishing = DatasetMaper(new_seq, Y)

    load_phishing = DataLoader(only_phishing, batch_size=32)

    predicted = []
    labels = []

    start_time = time.time()

    with torch.no_grad():
        for x_batch, y_batch in tqdm(load_phishing, desc="Postęp predykcji"):
            x = x_batch.type(torch.LongTensor).to(config.DEVICE)
            y = y_batch.type(torch.FloatTensor).to(config.DEVICE)

            y_pred = model(x).squeeze(1)

            predicted += list(y_pred.cpu().numpy())
            labels += list(y.cpu().numpy())
    
    end_time = time.time()
    total_sec = end_time - start_time
    minutes, sec = divmod(total_sec, 60)
    print(f"Czas trwania predykcji: {minutes} min i {sec} sekund")

    total_ones = 0
    total_zeros = 0

    predicted_labels = []

    for pred in predicted:
        if pred > 0.5:
            predicted_labels.append(1)
            total_ones += 1
        else:
            predicted_labels.append(0)
            total_zeros += 1
    
    accuracy, precision, recall, f1score, cm_data = calc_metrics(labels, predicted)
    # df.insert(0, "predicted_labels", predicted_labels)
    df.to_csv(config.TESTING_FILE, index=False) 
    print(f"Liczba sklasyfikowanych jako phishing: {total_ones}") 
    print(f"Liczba sklasyfikowanych jako bezpieczne: {total_zeros}") 
    print("Accuraccy: %.5f, Precision: %.5f, Recall: %.5f, F1-Score: %.5f" 
            % (accuracy, precision, recall, f1score))
    plot_confusion_matrix(cm_data)
    
def load_models(model_type):
    if model_type == 'lstm':
        loaded_model = LstmPhishingDetector()
        loaded_model.load_state_dict(torch.load('./saved_models/LSTM.pt', weights_only=True, map_location=config.DEVICE))
        loaded_model.to(config.DEVICE)
        loaded_model.eval()
        return loaded_model
    elif model_type == 'cnn':
        loaded_model = CnnPhishingDetector()
        loaded_model.load_state_dict(torch.load('./saved_models/CNN.pt', weights_only=True, map_location=config.DEVICE))
        loaded_model.to(config.DEVICE)
        loaded_model.eval()
        return loaded_model

def load_tokenizer():
    with open(config.TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    return tokenizer