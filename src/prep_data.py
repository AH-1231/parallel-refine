"""IWSLT14 De-En, cased + detokenized, fairseq split (valid = every 23rd train line).

Departs from fairseq prepare-iwslt14.sh: no lowercasing, no Moses tokenization
(so COMET / SacreBLEU are computed on natural text). Joint SentencePiece BPE 10k
fit on training data only. Also writes a two-fold split of train for cross-fitting.
"""
import os, re, random, tarfile
import sentencepiece as spm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")
SKIP = ("<url", "<talkid", "<keywords", "<speaker", "<reviewer", "<translator", "<doc", "</doc")


def read_train(lang):
    lines = []
    with open(os.path.join(RAW, "de-en", f"train.tags.de-en.{lang}"), encoding="utf-8") as f:
        for l in f:
            s = l.strip()
            if s.startswith(SKIP):
                continue
            s = re.sub(r"</?(title|description)>", "", s).strip()
            lines.append(s)
    return lines


def read_xml(name, lang):
    out = []
    with open(os.path.join(RAW, "de-en", f"IWSLT14.{name}.de-en.{lang}.xml"), encoding="utf-8") as f:
        for l in f:
            if "<seg id" in l:
                s = re.sub(r'<seg id="[0-9]+">\s*', "", l)
                s = re.sub(r"\s*</seg>\s*", "", s).replace("’", "'").strip()
                out.append(s)
    return out


def write(name, pairs):
    with open(os.path.join(OUT, f"{name}.de"), "w", encoding="utf-8") as fd, \
         open(os.path.join(OUT, f"{name}.en"), "w", encoding="utf-8") as fe:
        for d, e in pairs:
            fd.write(d + "\n"); fe.write(e + "\n")


def main():
    tgz = os.path.join(RAW, "de-en.tgz")
    if not os.path.exists(tgz):
        import urllib.request
        os.makedirs(RAW, exist_ok=True)
        urllib.request.urlretrieve("http://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz", tgz)
    if not os.path.isdir(os.path.join(RAW, "de-en")):
        tarfile.open(tgz).extractall(RAW)
    de, en = read_train("de"), read_train("en")
    assert len(de) == len(en), (len(de), len(en))
    # clean-corpus-n style: 1..175 whitespace tokens, length ratio <= 1.5
    pairs = []
    for d, e in zip(de, en):
        nd, ne = len(d.split()), len(e.split())
        if 1 <= nd <= 175 and 1 <= ne <= 175 and max(nd, ne) / min(nd, ne) <= 1.5:
            pairs.append((d, e))
    valid = [p for i, p in enumerate(pairs, 1) if i % 23 == 0]
    train = [p for i, p in enumerate(pairs, 1) if i % 23 != 0]
    test = []
    for n in ["TED.dev2010", "TEDX.dev2012", "TED.tst2010", "TED.tst2011", "TED.tst2012"]:
        d, e = read_xml(n, "de"), read_xml(n, "en")
        assert len(d) == len(e)
        test += list(zip(d, e))
    write("train", train); write("valid", valid); write("test", test)
    # two-fold split for cross-fitting (fixed seed)
    idx = list(range(len(train)))
    random.Random(0).shuffle(idx)
    half = len(idx) // 2
    for k, ids in (("A", sorted(idx[:half])), ("B", sorted(idx[half:]))):
        with open(os.path.join(OUT, f"fold{k}.idx"), "w") as f:
            f.write("\n".join(map(str, ids)) + "\n")
    print(f"train {len(train)} valid {len(valid)} test {len(test)}")
    # joint SentencePiece BPE on train only
    tmp = os.path.join(OUT, "spm_input.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        for d, e in train:
            f.write(d + "\n" + e + "\n")
    spm.SentencePieceTrainer.train(
        input=tmp, model_prefix=os.path.join(OUT, "spm"), vocab_size=10000,
        model_type="bpe", character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        input_sentence_size=1000000, shuffle_input_sentence=True, num_threads=8)
    os.remove(tmp)


if __name__ == "__main__":
    main()
