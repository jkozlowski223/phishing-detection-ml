from src.utils import clean_text, spacy_tokenizer
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.preprocessing.text import Tokenizer

from sklearn.model_selection import train_test_split

import pickle
from configs import config
import pandas as pd

class Preprocessing:
    def __init__(self):
        self.file = config.FILE
        self.max_len = config.MAX_LEN
        self.max_word = config.MAX_WORD
        self.test_size = config.TEST_SIZE

    def load_data(self):
        df = pd.read_csv(self.file)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        df["emails"] = df["emails"].apply(clean_text)

        df["tokens"] = df["emails"].apply(spacy_tokenizer)

        df["strings"] = df["tokens"].str.join(' ')

        df.to_csv("./data/processed/poglad.csv", index=False)

        X = df["strings"].values
        Y = df["label"].values
        
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(X, Y, test_size=self.test_size, stratify=Y, random_state=42)
        
    def prepare_tokens(self):
        self.tokens = Tokenizer(num_words=self.max_word, oov_token="<UNK>")
        self.tokens.fit_on_texts(self.x_train)
        with open(config.TOKENIZER_PATH, "wb") as handle:
            pickle.dump(self.tokens, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def sequence_to_tokens(self, x):
        sequences = self.tokens.texts_to_sequences(x)
        return sequence.pad_sequences(sequences, maxlen=self.max_len)

