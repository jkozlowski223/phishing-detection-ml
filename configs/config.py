import spacy
import torch

#Spacy config
NLP = spacy.load("pl_core_news_lg")

#Initialization of device
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#Regex for cleaning and prepare data
REGX_PHONE = r"(?:\+\d{1,4}[\s-]?)?(?:\d{3}[\s-]?\d{3}[\s-]?\d{3,4}|\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2})"
REGX_EMAIL = r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"
REGX_URL = r"\bhttps?:\/\/(?:[a-zA-Z0-9.-]+\.[a-zA-Z]{2,24}|(?:\d{1,3}\.){3}\d{1,3})(?:\/[^\s]*)?\b"
REGX_DATE = (
    r"\b\d{1,2}\s+"  
    r"(?:stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|października|listopada|grudnia)"
    r"\s+\d{4}"  
    r"(?:\s*(?:roku|r)(?:\.|(?=\W|$)))?"  
    r"|\b\d{4}-\d{2}-\d{2}\b"  
    r"|\b\d{2}[./-]\d{2}[./-]\d{4}\b"  
)
REGX_TRACKING = r"\b1Z[A-Z0-9]{16}\b|\b[A-Z]{2}\d{9}[A-Z]{2}\b|\b\d{12,30}\b"
REGX_UKN = r"[^0-9a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ@._:/\- ]+"

#Preprocessing config
MAX_LEN = 200
FILE = "./data/raw/training_mails_90k.csv"
TESTING_FILE = "./data/raw/benchmark_enron_ph_8k copy 3.csv"
MAX_WORD = 10000
TEST_SIZE = 0.2
TOKENIZER_PATH = "./data/processed/tokenizer.pkl"

#LSTM config
LSTM_BATCH_SIZE = 32
LSTM_HIDDEN_DIM = 256
LSTM_LAYERS = 2
LSTM_INPUT_SIZE = 10000
LSTM_DROPOUT = 0.5

#CNN config
CNN_HIDDEN_DIM = 256
CNN_INPUT_SIZE = 10000
CNN_DROPOUT = 0.25