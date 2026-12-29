from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from src.preprocessing import pickle, config

class DatasetMaper(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
	    return self.x[idx], self.y[idx]
    
def load_dataset():
    
    with open("./data/processed/dataset.pkl", "rb") as handle:
        x_train, y_train, x_test, y_test = pickle.load(handle)
    
    training_set = DatasetMaper(x_train, y_train)
    test_set = DatasetMaper(x_test, y_test)

    loader_training = DataLoader(training_set, batch_size= config.LSTM_BATCH_SIZE, shuffle=True)
    loader_test = DataLoader(test_set, batch_size=config.LSTM_BATCH_SIZE)

    return loader_training, loader_test, y_test