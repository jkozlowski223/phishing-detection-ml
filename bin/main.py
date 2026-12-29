from src.engine import train_lstm, train_cnn
from src.dataset import load_dataset
from src.load_model import load_models, load_new_data_and_predict, load_tokenizer
import sys


if __name__ == "__main__":
    
    MODEL_TYPE = input("Wpisz nazwę modelu [lstm / cnn]: ").strip().lower()

    if MODEL_TYPE not in ["lstm", "cnn"]:
        print(f"Błąd: Nieznany model '{MODEL_TYPE}'. Dostępne opcje to: lstm, cnn.")
        sys.exit(1) 
    user_pick = input(f"\nWybrano model: {MODEL_TYPE.upper()}\nWybierz działanie [1 - trenowanie, 2 - uruchomienie]: ")

    if user_pick == '1':
        print("Rozpoczynam przygotowanie do trenowania...")
        
        train_loader, test_loader, y_test = load_dataset()

        if MODEL_TYPE == "lstm":
            train_lstm(train_loader, test_loader, y_test)
        elif MODEL_TYPE == "cnn":
            train_cnn(train_loader, test_loader, y_test)

    elif user_pick == '2':
        print("Rozpoczynam tryb predykcji...")

        if MODEL_TYPE == "lstm":
            model, tokenizer = load_models(MODEL_TYPE), load_tokenizer()
            load_new_data_and_predict(model, tokenizer)
        elif MODEL_TYPE == "cnn":
            model, tokenizer = load_models(MODEL_TYPE), load_tokenizer()
            load_new_data_and_predict(model, tokenizer)

    else:
        print("Niewłaściwy numer! Wybierz 1 lub 2.")
