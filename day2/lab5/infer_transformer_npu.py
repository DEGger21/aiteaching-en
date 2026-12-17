"""Load a trained Lab5 Transformer checkpoint and translate on Ascend."""
import argparse
from pathlib import Path
import re
import sys


def parse_args(argv=None):
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Load a trained Lab 5 Transformer checkpoint for German-to-English translation without training."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=base / "transformer.ckpt",
        help="Path to the trained checkpoint file (default: transformer.ckpt in the script directory)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=base / "Multi30K",
        help="Path to the Multi30K dataset directory used during training to rebuild identical vocabularies",
    )
    parser.add_argument(
        "--sentence", help="German sentence to translate; defaults to the first test sample if omitted",
    )
    parser.add_argument(
        "--max-len", type=int, default=32,
        help="Input sequence length and maximum generation steps (range: 3-100, default: 32)",
    )
    parser.add_argument(
        "--mode", choices=("pynative", "graph"), default="pynative",
        help="Execution mode (default: pynative; graph mode incurs slower first-token compilation)",
    )
    args = parser.parse_args(argv)
    if not 3 <= args.max_len <= 100:
        parser.error("--max-len must be between 3 and 100")
    if args.sentence is not None and not args.sentence.strip():
        parser.error("--sentence cannot be empty")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    if not args.checkpoint.is_file():
        parser.error(
            f"Checkpoint file not found: {args.checkpoint}. "
            "Run mindspore_transformer_application_npu.py first to train a model, "
            "or specify an existing checkpoint with --checkpoint."
        )
    required = ["train/train.de", "train/train.en"]
    if args.sentence is None:
        required.extend(["test/test2016.de", "test/test2016.en"])
    missing = [name for name in required if not (args.data_dir / name).is_file()]
    if missing:
        parser.error(f"Missing dataset files: {', '.join(missing)}; please check --data-dir")
    return args


def translate(model, sentence, de_vocab, en_vocab, max_len):
    import mindspore as ms
    from mindspore import Tensor, ops

    tokens = [
        token.lower() for token in re.findall(r"\w+|[^\w\s]", sentence.rstrip())
    ]
    source_ids = (
        [de_vocab.bos_idx]
        + de_vocab.encode(tokens[:max_len - 2])
        + [de_vocab.eos_idx]
    )
    source_ids += [de_vocab.pad_idx] * (max_len - len(source_ids))
    enc_inputs = Tensor([source_ids], ms.int32)
    enc_outputs, _ = model.encoder(enc_inputs, de_vocab.pad_idx)
    dec_inputs = Tensor([[en_vocab.bos_idx]], ms.int32)
    generated = []
    for _ in range(max_len):
        logits, _, _ = model.decoder(
            dec_inputs, enc_inputs, enc_outputs,
            de_vocab.pad_idx, en_vocab.pad_idx,
        )
        next_id = int(logits[0, -1, :].argmax(axis=0).asnumpy())
        if next_id == en_vocab.eos_idx:
            break
        generated.append(next_id)
        dec_inputs = ops.concat(
            (dec_inputs, Tensor([[next_id]], ms.int32)), axis=1
        )
    return en_vocab.decode(generated)


def main(argv=None):
    args = parse_args(argv)

    # Delay framework imports so --help and input validation work independently.
    import mindspore as ms
    from mindspore_transformer import Decoder, Encoder, Transformer
    from mindspore_transformer_application_npu import Multi30K, build_vocab

    # set_context selects Ascend on both the course image (2.4) and 2.5.
    ms.set_context(
        mode=ms.PYNATIVE_MODE if args.mode == "pynative" else ms.GRAPH_MODE
    )
    train_dataset = Multi30K(str(args.data_dir / "train"))
    de_vocab, en_vocab = build_vocab(train_dataset)
    model = Transformer(
        Encoder(len(de_vocab), 512, 8, 2048, 6, dropout_p=0.1),
        Decoder(len(en_vocab), 512, 8, 2048, 6, dropout_p=0.1),
    )
    parameters = ms.load_checkpoint(str(args.checkpoint))
    missing, unused = ms.load_param_into_net(model, parameters, strict_load=True)
    if missing or unused:
        raise ValueError(
            "Checkpoint does not match the original Lab 5 model architecture or vocabulary; "
            f"missing parameters: {len(missing)}, unused checkpoint keys: {len(unused)}"
        )
    model.set_train(False)
    sentence = args.sentence
    if sentence is None:
        samples = Multi30K(str(args.data_dir / "test"))
        if len(samples) == 0:
            raise ValueError("Test dataset is empty; please pass a German sentence via --sentence")
        sentence = " ".join(samples[0][0])

    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Device: Ascend; mode: {args.mode}", flush=True)
    print(f"Vocabulary: de={len(de_vocab)}, en={len(en_vocab)}", flush=True)
    print(f"Source: {sentence}", flush=True)
    translated = translate(model, sentence, de_vocab, en_vocab, args.max_len)
    print("Translation: " + " ".join(translated), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Inference failed: {error}", file=sys.stderr)
        raise SystemExit(1)
