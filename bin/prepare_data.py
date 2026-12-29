from src.preprocessing import Preprocessing, pickle

def prepare_data():
    net = Preprocessing()
    net.load_data()
    net.prepare_tokens()

    x_train = net.sequence_to_tokens(net.x_train)
    x_test = net.sequence_to_tokens(net.x_test)

    with open("data/processed/dataset.pkl", "wb") as handle:
        pickle.dump((x_train, net.y_train, x_test, net.y_test), handle)

if __name__ == "__main__":
    prepare_data()