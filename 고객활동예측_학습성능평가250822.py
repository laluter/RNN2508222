#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils.rnn import pack_padded_sequence
from gensim.models.fasttext import load_facebook_model
from konlpy.tag import Okt
import torch.utils.data as data


# In[2]:


CSV_PATH = "customer_trial_requests.csv"

FASTTEXT_BIN = "cc.ko.300.bin"

MAX_SEQ_LEN =50

BATCH_SIZE = 16

EPOCHS = 100


# In[33]:


SEED = 42

LR = 1e-3

WEIGHT_DECAY = 1e-4

CLIP_NORM = 1.0

VAL_SIZE = 0.1

PATIENCE = 20


# In[34]:


np.random.seed(SEED)

torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 


# In[35]:


default_jdk = r"C:\Program Files\Java\jdk-21"

os.environ["JAVA_HOME"] = default_jdk

os.environ["PATH"] += os.pathsep + os.path.join(default_jdk, 'bin') + os.pathsep + os.path.join(default_jdk, 'bin', 'server')


# In[36]:


df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

df


# In[37]:


df.dropna(subset=['Apply'], inplace=True)

df


# In[38]:


df.drop_duplicates(subset=['Apply'], keep='first', inplace=True)

df


# In[39]:


df.reset_index(drop=True, inplace=True)

df


# In[40]:


def score_to_label(score):

    return 0 if score < 3 else (1 if score == 3 else 2)


# In[41]:


df['label'] = df['Score'].apply(score_to_label)

df


# In[42]:


y = df['label'].values

y


# In[43]:


okt = Okt()

Okt_tokenizer = lambda text: [w for w, t in okt.pos(str(text), stem=True) if t in ["Noun", "Adjective", "Verb", "Adverb"]]


# In[44]:


df['tokens'] = df['Apply'].apply(Okt_tokenizer)


# In[45]:


kv = load_facebook_model(FASTTEXT_BIN).wv

embedding_dim = kv.vector_size

embedding_dim


# In[46]:


def vectorize(tokens, maxlen, kv):

    X = np.zeros((len(tokens), maxlen, kv.vector_size))

    lengths = np.zeros(len(tokens), int)

    for i, toks in enumerate(tokens):
        toks = toks[-maxlen:]
        cnt = 0

        for j, w in enumerate(toks):
            try:
                X[i, j] = kv[w]
                cnt += 1
            except KeyError:
                continue

        lengths[i] = max(1, cnt)
    return X, lengths


# In[47]:


X_vec, lengths_all = vectorize(df['tokens'], MAX_SEQ_LEN, kv)


# In[48]:


X_vec


# In[49]:


lengths_all


# In[50]:


X_train, X_test, y_train, y_test, len_train, len_test = train_test_split(X_vec, y, lengths_all, test_size=0.2, random_state=SEED, stratify=y)


# In[51]:


X_tr, X_val, y_tr, y_val, len_tr, len_val = train_test_split(X_train, y_train, len_train, test_size=VAL_SIZE, random_state=SEED, stratify=y_train)


# In[52]:


get_loader = lambda X, lens, y, shuffle: data.DataLoader(data.TensorDataset(torch.tensor(X).float(), torch.tensor(lens), torch.tensor(y)), BATCH_SIZE, shuffle)


# In[53]:


train_loader = get_loader(X_tr, len_tr, y_tr, True)
val_loader = get_loader(X_val, len_val, y_val, False)
test_loader = get_loader(X_test, len_test, y_test, False)


# In[54]:


class SimpleRNNClassifier(nn.Module):

    def __init__(self, emb_dim, hid_dim, num_classes):
        super().__init__()
        self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True)

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hid_dim, num_classes)
        )

    def forward(self, x, lens):
        _, h = self.rnn(x)

        return self.fc(h[-1])


# In[55]:


simple_rnn_model = SimpleRNNClassifier(embedding_dim, 64, 3)

simple_rnn_model


# In[56]:


simple_rnn_model = simple_rnn_model.to(device)


# In[57]:


criterion = nn.CrossEntropyLoss()


# In[58]:


optimizer = optim.Adam(simple_rnn_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


# In[59]:


scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.9, min_lr=1e-6)


# In[60]:


best_loss = float('inf')

patience_cnt = 0

best_state = None


# In[61]:


print(f"\nTraining")

for epoch in range(EPOCHS):

    simple_rnn_model.train()

    loss_total = 0

    for xb, lb, yb in train_loader:

        optimizer.zero_grad()

        logits = simple_rnn_model(xb.to(device), lb.to(device))

        loss = criterion(logits, yb.to(device))

        loss.backward()

        nn.utils.clip_grad_norm_(simple_rnn_model.parameters(), CLIP_NORM)

        optimizer.step()

        loss_total += loss.item()

    val_loss = 0

    simple_rnn_model.eval()

    with torch.no_grad():

        for xb, lb, yb in val_loader:

            logits = simple_rnn_model(xb.to(device), lb.to(device))

            val_loss += criterion(logits, yb.to(device)).item()

    val_loss /= len(val_loader)

    scheduler.step(val_loss)

    print(f"Epoch{epoch+1} Train:{loss_total/len(train_loader):.4f} Val:{val_loss:.4f}")

    if val_loss < best_loss:
        best_loss = val_loss
        patience_cnt = 0
        best_state = simple_rnn_model.state_dict()
    else:
        patience_cnt += 1

    if patience_cnt >= PATIENCE:
        print(f"Early stopping!")
        break



# In[62]:


simple_rnn_model.load_state_dict(best_state)


# In[63]:


simple_rnn_model.eval()
y_pred = []

with torch.no_grad():

    for xb, lb, _ in test_loader:

        logits = simple_rnn_model(xb.to(device), lb.to(device))

        y_pred.extend(logits.argmax(1).cpu().numpy())


# In[64]:


print(f"\n 모델 평가 결과")

print("정확도(Accuracy):", accuracy_score(y_test, y_pred))


# In[65]:


print("혼동 행렬(Confusion Matrix):\n", confusion_matrix(y_test, y_pred))


# In[66]:


print(classification_report(y_test, y_pred, target_names=['홍보 활동 안함(0)', '홍보 활동 보통(1)', '홍보 활동 잘함(2)']))


# In[67]:


def predict_sentence(model, sentence, tokenizer, kv, maxlen, device):

    tokens = tokenizer(sentence)

    X, lengths = vectorize([tokens], maxlen, kv)

    X_tensor = torch.tensor(X).float().to(device)

    lengths_tensor = torch.tensor(lengths).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(X_tensor, lengths_tensor)

        predicted_label = logits.argmax(1).item()

    labels_meaning = {   0:'홍보 활동 안함(0)',     1:'홍보 활동 보통(1)',    2:'홍보 활동 잘함(2)'   }  

    return labels_meaning[predicted_label]



# In[69]:


while True:

    user_input = input("\n분석할 문장을 입력하세요 (종료하려면 'exit' 입력): ")

    if user_input.lower() == 'exit':
        break

    prediction = predict_sentence(simple_rnn_model, user_input, Okt_tokenizer, kv, MAX_SEQ_LEN, device)

    print(f"입력 문장 예측 결과: {prediction}")


# In[ ]:




