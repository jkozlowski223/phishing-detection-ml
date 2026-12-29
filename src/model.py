import torch.nn as nn
import torch.nn.functional as F

from configs import config
from configs.config import torch

class LstmPhishingDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_size = config.LSTM_BATCH_SIZE
        self.hidden_dim = config.LSTM_HIDDEN_DIM
        self.LSTM_layers = config.LSTM_LAYERS
        self.input_size = config.LSTM_INPUT_SIZE

        self.dropout = nn.Dropout(config.LSTM_DROPOUT)
        self.embedding = nn.Embedding(self.input_size, self.hidden_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size = self.hidden_dim,
            hidden_size = self.hidden_dim,
            num_layers = self.LSTM_layers,
            batch_first = True
        )
        self.fc1 = nn.Linear(in_features=self.hidden_dim, out_features=self.hidden_dim*2)
        self.fc2 = nn.Linear(self.hidden_dim*2, 1)

    def forward(self, x):
        
        h = torch.zeros((self.LSTM_layers, x.size(0), self.hidden_dim)).to(config.DEVICE)
        c = torch.zeros((self.LSTM_layers, x.size(0), self.hidden_dim)).to(config.DEVICE)
        
        torch.nn.init.xavier_normal_(h)
        torch.nn.init.xavier_normal_(c)

        out = self.embedding(x)
        out, (hidden, cell) = self.lstm(out, (h,c))
        out = self.dropout(out)
        out = torch.relu_(self.fc1(out[:,-1,:]))
        out = self.dropout(out)
        out = torch.sigmoid(self.fc2(out))

        return out
    
class CnnPhishingDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = config.CNN_HIDDEN_DIM
        self.input_size = config.CNN_INPUT_SIZE

        self.dropout = nn.Dropout(config.CNN_DROPOUT)

        self.embedding = nn.Embedding(self.input_size, self.hidden_dim, padding_idx=0)
        self.conv_1 = nn.Conv1d(self.hidden_dim, self.hidden_dim, 3)
        self.pool_1 = nn.MaxPool1d(3)

        self.conv_2 = nn.Conv1d(self.hidden_dim, 128, 5)
        self.pool_2 = nn.MaxPool1d(5)

        self.fc1 = nn.Linear(128, 1)

    def forward(self, x):
        out = self.embedding(x)
        out = out.permute(0, 2, 1)

        out = F.relu(self.conv_1(out))
        out = self.pool_1(out)
        out = self.dropout(out)

        out = F.relu(self.conv_2(out))
        out = self.pool_2(out)
        out = self.dropout(out)

        out = out.mean(dim=-1)
        out = torch.sigmoid(self.fc1(out))

        return out