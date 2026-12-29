
from src.model import LstmPhishingDetector, torch, config, F, CnnPhishingDetector

from src.utils import calc_metrics, evaluate

import torch.optim as optim
import time
from tqdm import tqdm

def train_lstm(loader_training, loader_test, y_test):
    model = LstmPhishingDetector()
    
    model.to(config.DEVICE)

    optimizer = optim.RMSprop(model.parameters(), lr=0.001)

    start_time = time.time()

    for epoch in range(8):

        predictions = []  
        labels = []  

        model.train()

        for x_batch, y_batch in tqdm(loader_training, desc=f"Epoch {epoch+1}/8"):
            x = x_batch.type(torch.LongTensor).to(config.DEVICE)
            y = y_batch.type(torch.FloatTensor).to(config.DEVICE)

            y_pred = model(x).squeeze(1)

            loss = F.binary_cross_entropy(y_pred, y)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            predictions += list(y_pred.cpu().detach().numpy())
            labels += list(y.cpu().detach().numpy())

        test_pred = evaluate(model, loader_test)

        train_accuracy = calc_metrics(labels, predictions)[0]

        test_accuracy, test_precision, test_recall, test_f1score = calc_metrics(y_test, test_pred)

        print("Epoch: %d, loss: %.5f, Train accuracy: %.5f, Test accuraccy: %.5f, Precision: %.5f, Recall: %.5f, F1-Score: %.5f" 
              % (epoch+1, loss.item(), train_accuracy, test_accuracy, test_precision, test_recall, test_f1score))
    
    end_time = time.time()
    print(f"LSTM Training time: {end_time - start_time:.2f} seconds")
    torch.save(model.state_dict(), "./saved_models/LSTM.pt")

def train_cnn(loader_training, loader_test, y_test):
    model = CnnPhishingDetector()
    
    model.to(config.DEVICE)

    optimizer = optim.RMSprop(model.parameters(), lr=0.001)

    start_time = time.time()

    for epoch in range(8):

        predictions = []  
        labels = []  

        model.train()

        for x_batch, y_batch in tqdm(loader_training, desc=f"Epoch {epoch+1}/8"):
            x = x_batch.type(torch.LongTensor).to(config.DEVICE)
            y = y_batch.type(torch.FloatTensor).to(config.DEVICE)

            y_pred = model(x).squeeze(1)

            loss = F.binary_cross_entropy(y_pred, y)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            predictions += list(y_pred.cpu().detach().numpy())
            labels += list(y.cpu().detach().numpy())

        test_pred = evaluate(model, loader_test)

        train_accuracy = calc_metrics(labels, predictions)[0]

        test_accuracy, test_precision, test_recall, test_f1score = calc_metrics(y_test, test_pred)

        print("Epoch: %d, loss: %.5f, Train accuracy: %.5f, Test accuraccy: %.5f, Precision: %.5f, Recall: %.5f, F1-Score: %.5f" 
              % (epoch+1, loss.item(), train_accuracy, test_accuracy, test_precision, test_recall, test_f1score))
    end_time = time.time()
    
    print(f"CNN Training time: {end_time - start_time:.2f} seconds")
    torch.save(model.state_dict(), "./saved_models/CNN.pt")