import pandas as pd
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.model_selection import train_test_split

BATCH_SIZE = 32
EMBED_DIM = 64
HIDDEN_DIM = 128
EPOCHS = 10
MAX_LEN = 200
CSV_PATH = 'IMDB_Dataset.csv'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(CSV_PATH)
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

tokenized_reviews = df['review'].apply(tokenize)
all_tokens = [token for review in tokenized_reviews for token in review]
vocab_counter = Counter(all_tokens)
vocab = {'<pad>': 0, '<unk>': 1}
for token, freq in vocab_counter.items():
    if freq >= 2:
        vocab[token] = len(vocab)

pad_idx = vocab['<pad>']

def encode(review):
    return [vocab.get(token, vocab['<unk>']) for token in tokenize(review)[:MAX_LEN]]

encoded_reviews = df['review'].apply(encode)
labels = df['label'].tolist()

X_train, X_test, y_train, y_test = train_test_split(encoded_reviews.tolist(), labels, test_size=0.2)

class IMDBDataset(Dataset):
    def __init__(self, encoded_texts, labels):
        self.encoded_texts = encoded_texts
        self.labels = labels

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, idx):
        return torch.tensor(self.encoded_texts[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float)

def collate_fn(batch):
    texts, labels = zip(*batch)
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=pad_idx)
    return padded_texts, torch.tensor(labels)

train_loader = DataLoader(IMDBDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(IMDBDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.embedding(x)
        _, (h_n, _) = self.lstm(x)
        return torch.sigmoid(self.fc(h_n.squeeze(0)))

model = LSTMModel(len(vocab), EMBED_DIM, HIDDEN_DIM).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_texts, batch_labels in train_loader:
        batch_texts, batch_labels = batch_texts.to(device), batch_labels.to(device)
        optimizer.zero_grad()
        outputs = model(batch_texts).squeeze()
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_texts, batch_labels in test_loader:
            batch_texts, batch_labels = batch_texts.to(device), batch_labels.to(device)
            outputs = model(batch_texts).squeeze()
            predictions = (outputs >= 0.5).float()
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)

    accuracy = correct / total
    print(f"Test Accuracy: {accuracy:.4f}")
