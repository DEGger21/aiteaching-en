import argparse
import os
import re
import time
from collections import Counter, OrderedDict
import mindspore
from mindspore_transformer import *
# from download import download
from tqdm import tqdm
from mindspore import save_checkpoint
from mindspore import load_checkpoint, load_param_into_net
from nltk.translate.bleu_score import corpus_bleu
from mindspore import context

context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="Ascend")

class Multi30K():
    """Multi30K dataset loader.

    Loads the Multi30K dataset and wraps it as a Python iterable object.
    """

    def __init__(self, path):
        self.data = self._load(path)

    def _load(self, path):
        def tokenize(text):
            text = text.rstrip()
            return [tok.lower() for tok in re.findall(r'\w+|[^\w\s]', text)]

        members = {i.split('.')[-1]: i for i in os.listdir(path)}
        de_path = os.path.join(path, members['de'])
        en_path = os.path.join(path, members['en'])
        with open(de_path, 'r', encoding='utf-8') as de_file:
            de = de_file.readlines()[:-1]
            de = [tokenize(i) for i in de]
        with open(en_path, 'r', encoding='utf-8') as en_file:
            en = en_file.readlines()[:-1]
            en = [tokenize(i) for i in en]

        return list(zip(de, en))

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)


class Vocab:
    """Build a vocabulary from a word-frequency dictionary."""

    special_tokens = ['<unk>', '<pad>', '<bos>', '<eos>']

    def __init__(self, word_count_dict, min_freq=1):
        self.word2idx = {}
        for idx, tok in enumerate(self.special_tokens):
            self.word2idx[tok] = idx

        filted_dict = {
            w: c
            for w, c in word_count_dict.items() if c >= min_freq
        }
        for w, _ in filted_dict.items():
            self.word2idx[w] = len(self.word2idx)

        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

        self.bos_idx = self.word2idx['<bos>']
        self.eos_idx = self.word2idx['<eos>']
        self.pad_idx = self.word2idx['<pad>']
        self.unk_idx = self.word2idx['<unk>']

    def _word2idx(self, word):
        """Map a word to its integer index."""
        if word not in self.word2idx:
            return self.unk_idx
        return self.word2idx[word]

    def _idx2word(self, idx):
        """Map an integer index back to its word."""
        if idx not in self.idx2word:
            raise ValueError('input index is not in vocabulary.')
        return self.idx2word[idx]

    def encode(self, word_or_list):
        """Map a single word or list of words to integer index or list of indices."""
        if isinstance(word_or_list, list):
            return [self._word2idx(i) for i in word_or_list]
        return self._word2idx(word_or_list)

    def decode(self, idx_or_list):
        """Map a single integer index or list of indices to word or list of words."""
        if isinstance(idx_or_list, list):
            return [self._idx2word(i) for i in idx_or_list]
        return self._idx2word(idx_or_list)

    def __len__(self):
        return len(self.word2idx)


def build_vocab(dataset):
    de_words, en_words = [], []
    for de, en in dataset:
        de_words.extend(de)
        en_words.extend(en)

    de_count_dict = OrderedDict(sorted(Counter(de_words).items(), key=lambda t: t[1], reverse=True))
    en_count_dict = OrderedDict(sorted(Counter(en_words).items(), key=lambda t: t[1], reverse=True))

    return Vocab(de_count_dict, min_freq=2), Vocab(en_count_dict, min_freq=2)


class Iterator():
    """Create a batched data iterator."""
    def __init__(self, dataset, de_vocab, en_vocab, batch_size, max_len=32, drop_reminder=False):
        self.dataset = dataset
        self.de_vocab = de_vocab
        self.en_vocab = en_vocab

        self.batch_size = batch_size
        self.max_len = max_len
        self.drop_reminder = drop_reminder

        length = len(self.dataset) // batch_size
        self.len = length if drop_reminder else length + 1  # Number of batches

    def __call__(self):
        def pad(idx_list, vocab, max_len):
            """Normalize sequence lengths and record valid lengths."""
            idx_pad_list, idx_len = [], []
            for i in idx_list:
                if len(i) > max_len - 2:
                    idx_pad_list.append(
                        [vocab.bos_idx] + i[:max_len-2] + [vocab.eos_idx]
                    )
                    idx_len.append(max_len)
                else:
                    idx_pad_list.append(
                        [vocab.bos_idx] + i + [vocab.eos_idx] + [vocab.pad_idx] * (max_len - len(i) - 2)
                    )
                    idx_len.append(len(i) + 2)
            return idx_pad_list, idx_len

        def sort_by_length(src, trg):
            """Sort German/English sentence pairs by source sequence length."""
            data = zip(src, trg)
            data = sorted(data, key=lambda t: len(t[0]), reverse=True)
            return zip(*list(data))

        def encode_and_pad(batch_data, max_len):
            """Convert text in a batch to integer indices and pad to uniform length."""
            src_data, trg_data = zip(*batch_data)
            src_idx = [self.de_vocab.encode(i) for i in src_data]
            trg_idx = [self.en_vocab.encode(i) for i in trg_data]

            src_idx, trg_idx = sort_by_length(src_idx, trg_idx)
            src_idx_pad, src_len = pad(src_idx, de_vocab, max_len)
            trg_idx_pad, _ = pad(trg_idx, en_vocab, max_len)

            return src_idx_pad, src_len, trg_idx_pad

        for i in range(self.len):
            if i == self.len - 1 and not self.drop_reminder:
                batch_data = self.dataset[i * self.batch_size:]
            else:
                batch_data = self.dataset[i * self.batch_size: (i+1) * self.batch_size]

            src_idx, src_len, trg_idx = encode_and_pad(batch_data, self.max_len)
            yield mindspore.Tensor(src_idx, mindspore.int32), \
                mindspore.Tensor(src_len, mindspore.int32), \
                mindspore.Tensor(trg_idx, mindspore.int32)

    def __len__(self):
        return self.len


def forward(enc_inputs, dec_inputs):
    """Forward pass.
    enc_inputs: [batch_size, src_len]
    dec_inputs: [batch_size, trg_len]
    """
    logits, _, _, _ = model(enc_inputs, dec_inputs[:, :-1], src_pad_idx, trg_pad_idx)

    targets = dec_inputs[:, 1:].view(-1)
    loss = loss_fn(logits, targets)

    return loss


def train_step(enc_inputs, dec_inputs):
    loss, grads = grad_fn(enc_inputs, dec_inputs)
    optimizer(grads)
    return loss

def train(iterator, epoch=0):
    model.set_train(True)
    num_batches = len(iterator)
    total_loss = 0
    total_steps = 0

    with tqdm(total=num_batches) as t:
        t.set_description(f'Epoch: {epoch}')
        for src, src_len, trg in iterator():
            loss = train_step(src, trg)
            total_loss += loss.asnumpy()
            total_steps += 1
            curr_loss = total_loss / total_steps
            t.set_postfix({'loss': f'{curr_loss:.2f}'})
            t.update(1)

    return total_loss / total_steps


def evaluate(iterator):
    model.set_train(False)
    num_batches = len(iterator)
    total_loss = 0
    total_steps = 0

    with tqdm(total=num_batches) as t:
        for src, _, trg in iterator():
            loss = forward(src, trg)
            total_loss += loss.asnumpy()
            total_steps += 1
            curr_loss = total_loss / total_steps
            t.set_postfix({'loss': f'{curr_loss:.2f}'})
            t.update(1)

    return total_loss / total_steps


def inference(sentence, max_len=32):
    """Model inference: take a German sentence and output the translated English tokens.
    enc_inputs: [batch_size(1), src_len]
    """
    new_model.set_train(False)

    # Tokenize input sentence
    if isinstance(sentence, str):
        tokens = [tok.lower() for tok in re.findall(r'\w+|[^\w\s]', sentence.rstrip())]
    else:
        tokens = [token.lower() for token in sentence]

    # Add start/end tokens and pad/truncate to fixed length
    if len(tokens) > max_len - 2:
        src_len = max_len
        tokens = ['<bos>'] + tokens[:max_len - 2] + ['<eos>']
    else:
        src_len = len(tokens) + 2
        tokens = ['<bos>'] + tokens + ['<eos>'] + ['<pad>'] * (max_len - src_len)

    # Convert German tokens to integer indices and wrap as Tensor
    # enc_inputs: [1, src_len]
    indexes = de_vocab.encode(tokens)
    enc_inputs = Tensor(indexes, mstype.float32).expand_dims(0)

    # Pass source sequence through encoder
    enc_outputs, _ = new_model.encoder(enc_inputs, src_pad_idx)

    dec_inputs = Tensor([[en_vocab.bos_idx]], mstype.float32)

    # Initialize decoder input with start token <bos>
    # dec_inputs: [1, 1]
    max_len = enc_inputs.shape[1]
    for _ in range(max_len):
        dec_outputs, _, _ = new_model.decoder(dec_inputs, enc_inputs, enc_outputs, src_pad_idx, trg_pad_idx)
        dec_logits = dec_outputs.view((-1, dec_outputs.shape[-1]))

        # Select the highest-probability next token
        dec_logits = dec_logits[-1, :]
        pred = dec_logits.argmax(axis=0).expand_dims(0).expand_dims(0)
        pred = pred.astype(mstype.float32)
        # Append predicted token to decoder inputs
        dec_inputs = ops.concat((dec_inputs, pred), axis=1)
        # Stop generation once <eos> is produced
        if int(pred.asnumpy()[0, 0]) == en_vocab.eos_idx:
            break
    # Convert predicted indices back to English words
    trg_indexes = [int(i) for i in dec_inputs.view(-1).asnumpy()]
    eos_idx = trg_indexes.index(en_vocab.eos_idx) if en_vocab.eos_idx in trg_indexes else -1
    trg_tokens = en_vocab.decode(trg_indexes[1:eos_idx])

    return trg_tokens


def calculate_bleu(dataset, max_len=50):
    trgs = []
    pred_trgs = []

    samples = dataset[:10]
    started = time.perf_counter()
    for i, data in enumerate(samples, 1):
        src = data[0]
        trg = data[1]

        pred_trg = inference(src, max_len)
        pred_trgs.append(pred_trg)
        trgs.append([trg])
        print(f"[bleu] {i}/{len(samples)} translated in {time.perf_counter() - started:.1f}s", flush=True)

    return corpus_bleu(trgs, pred_trgs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the German-to-English Transformer.")
    parser.add_argument("--eval-only", action="store_true",
                        help="Translate and score the saved checkpoint without training.")
    args = parser.parse_args()
    ckpt_file_name = './transformer.ckpt'
    if args.eval_only and not os.path.isfile(ckpt_file_name):
        parser.error("No transformer.ckpt in this folder. Train Lab 5 first.")

    # The saved weights use token IDs rebuilt from the original training files.
    train_dataset = Multi30K('./Multi30K/train/')
    test_dataset = Multi30K('./Multi30K/test/')
    de_vocab, en_vocab = build_vocab(train_dataset)

    # Define hyperparameters and instantiate the model
    src_vocab_size = len(de_vocab)
    trg_vocab_size = len(en_vocab)
    src_pad_idx = de_vocab.pad_idx
    trg_pad_idx = en_vocab.pad_idx

    d_model = 512
    d_ff = 2048
    n_layers = 6
    n_heads = 8

    if not args.eval_only:
        valid_dataset = Multi30K('./Multi30K/valid/')
        train_iterator = Iterator(train_dataset, de_vocab, en_vocab, batch_size=128, max_len=32, drop_reminder=True)
        valid_iterator = Iterator(valid_dataset, de_vocab, en_vocab, batch_size=128, max_len=32, drop_reminder=False)

        for src_idx, src_len, trg_idx in train_iterator():
            print(
                f'src_idx.shape:{src_idx.shape}\n{src_idx}\nsrc_len.shape:{src_len.shape}\n{src_len}\ntrg_idx.shape:{trg_idx.shape}\n{trg_idx}')
            break

        encoder = Encoder(src_vocab_size, d_model, n_heads, d_ff, n_layers, dropout_p=0.1)
        decoder = Decoder(trg_vocab_size, d_model, n_heads, d_ff, n_layers, dropout_p=0.1)
        model = Transformer(encoder, decoder)

        # Model training
        loss_fn = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)
        optimizer = nn.Adam(model.trainable_params(), learning_rate=0.0001)
        grad_fn = mindspore.value_and_grad(forward, None, optimizer.parameters)

        num_epochs = 7
        best_valid_loss = float('inf')

        for i in range(num_epochs):
            train_loss = train(train_iterator, i)
            valid_loss = evaluate(valid_iterator)

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                save_checkpoint(model, ckpt_file_name)

    # Each generated token changes the decoder input length. Use PyNative
    # for inference to avoid compiling a new graph for every prefix length.
    print("[inference] PyNative", flush=True)
    context.set_context(mode=context.PYNATIVE_MODE)
    encoder = Encoder(src_vocab_size, d_model, n_heads, d_ff, n_layers, dropout_p=0.1)
    decoder = Decoder(trg_vocab_size, d_model, n_heads, d_ff, n_layers, dropout_p=0.1)
    new_model = Transformer(encoder, decoder)

    param_dict = load_checkpoint(ckpt_file_name)
    load_param_into_net(new_model, param_dict)

    example_idx = 0

    src = test_dataset[example_idx][0]
    trg = test_dataset[example_idx][1]
    pred_trg = inference(src)

    print(f'src = {src}')
    print(f'trg = {trg}')
    print(f"predicted trg = {pred_trg}")

    bleu_score = calculate_bleu(test_dataset)

    print(f'BLEU score = {bleu_score * 100:.2f}')
