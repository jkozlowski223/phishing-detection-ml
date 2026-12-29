from configs.config import torch
import re
from configs import config
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def clean_text(text):
    text = text.lower()
    text = re.sub(config.REGX_URL, "url", text)
    text = re.sub(config.REGX_EMAIL, "email", text)
    text = re.sub(config.REGX_TRACKING, "tracking", text)
    text = re.sub(config.REGX_PHONE, "phone", text)
    text = re.sub(config.REGX_DATE, "date", text)

    text = re.sub(config.REGX_UKN, " ", text)

    text = re.sub(r"---", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text

def spacy_tokenizer(text):
    doc = config.NLP(text)

    tokens = []

    for token in doc:
        if token.is_stop == False:
            if token.lemma_ != "-PRON-":
                tokens.append(token.lemma_.lower())
            else:
                tokens.append(token.lower_)
    return tokens

def evaluate(model, load_test):
    model.eval()
    predicted = []
    
    with torch.no_grad():
        for x_batch, y_batch in load_test:
            x = x_batch.type(torch.LongTensor).to(config.DEVICE)
            y = y_batch.type(torch.FloatTensor).to(config.DEVICE)
            
            y_pred = model(x).squeeze(1)

            predicted += list(y_pred.cpu().numpy())
    
    return predicted

def calc_metrics(grand_truth, predictions):
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for true, pred in zip(grand_truth, predictions):
        if (pred > 0.5) and (true == 1):
            tp += 1
        elif (pred < 0.5) and (true == 0):
            tn += 1
        elif (pred > 0.5) and (true == 0):
            fp += 1
        elif (pred < 0.5) and (true == 1):
            fn += 1
        else:
            pass

    accuracy = (tp+tn) / len(grand_truth)
    precision = tp / (tp+fp)
    recall = tp / (tp+fn)
    f1score = (2 * precision * recall) / (precision + recall)
    
    confusin_matrix = np.array([[tp,fp], [fn,tn]])

    return accuracy, precision, recall, f1score, confusin_matrix

def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, interpolation="nearest", cmap='Blues') # Zmieniłem na 'Blues' żeby pasowało do niebieskich napisów na foto, ale 'viridis' też zadziała

    ax.figure.colorbar(im, ax=ax)

    # Ustawienie etykiet ZGODNIE ZE ZDJĘCIEM
    # Oś Y (Wiersze) = Predicted
    # Oś X (Kolumny) = Actual (True)
    # Kolejność: najpierw 1, potem 0
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           # Ważne: Etykiety to 1, a potem 0
           xticklabels=['Positive (1)', 'Negative (0)'], 
           yticklabels=['Positive (1)', 'Negative (0)'],
           title='Confusion Matrix',
           ylabel='Predicted Label', 
           xlabel='Actually Label')  

    thresh = cm.max() / 2.
    
    # Pomocnicza tablica z nazwami ćwiartek
    labels_map = [["TP", "FP"], ["FN", "TN"]]

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # Wybór koloru tekstu dla kontrastu
            text_color = "white" if cm[i, j] > thresh else "black"
            
            # Tekst: Wartość liczbowa + nazwa (np. "TP")
            text_content = f"{labels_map[i][j]}\n{cm[i, j]}"
            
            ax.text(j, i, text_content,
                    ha="center", va="center",
                    color=text_color, fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

