# Install the library fi
from conllu import parse

with open("ta_ttb-ud-train.conllu", "r", encoding="utf-8") as f:
    data = f.read()

sentences = parse(data)

# Access first sentence
print(sentences[0])

# Access tokens in first sentence
for token in sentences[0]:
    print(token["id"], token["form"], token["lemma"], token["upos"])

import pandas as pd

cols = ["id","form","lemma","upos","xpos","feats","head","deprel","deps","misc"]

df = pd.read_csv("ta_ttb-ud-train.conllu", 
                  sep="\t", comment="#", 
                  header=None, names=cols)
print(df.head())