# Find the Names

<!-- series -->
*Project 9 of 20 in my NLP from scratch series. Previous: [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type) · next: [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together)*
<!-- /series -->

Given *Nelson Mandela visited New York*, which words are names, where does each name start and end, and is it a person, a place or an organisation?

This project answers that with a **conditional random field** (CRF), written from scratch in NumPy. The learning step is worked out by hand and checked against small numerical nudges.

## The idea

Each word gets a label. **B** marks the first word of a name, **I** marks a word that continues it, and **O** means "not a name":

![Words, labels and the links between them](images/crf.png)

The obvious method is to look at each word and pick its best label. But labels are not independent. *I-PER* (continuing a person's name) makes no sense straight after *O*, because there is no name to continue.

A CRF adds the blue lines: a score for each label **given the one before it**. Then it picks the best row of labels as a whole.

## What a difference the links make

I trained the same model twice, with the same clues and the same data. The only change was switching the links on.

![Results](results/scores.png)

| Method | Precision | Recall | F1 | Impossible labels |
|---|---|---|---|---|
| Call every capitalised word a place | 0.12 | 0.19 | 0.15 | |
| One word at a time | 0.43 | 0.59 | 0.50 | 5,062 |
| **CRF** | **0.71** | **0.70** | **0.71** | **49** |

*Tested on 10,000 sentences. A name only counts if every word and the type are right.*

The gain is about 0.20, with a 95% interval of 0.196 to 0.212, so it is not luck. Some real examples:

| Text | One word at a time | CRF |
|---|---|---|
| Bradley Beal | organisation, then person | one person ✓ |
| Borough of Bedford | place, then person | one place ✓ |
| Wilson, Eau Claire County, Wisconsin | place, person, place | one place ✓ |

## What the links learned

Nobody told the model which combinations are impossible. It worked them out from examples:

![The learned link scores](results/links.png)

Every box with a black edge is a combination that makes no sense, and every one of them came out negative. The strongest rule of all: do not put *I-ORG* straight after *O* (−3.7).

## How the code works

### 1. Describe each word

[features.py](src/namefinder/features.py) turns each word into simple clues: the word, its neighbours, how it starts and ends, and its **shape**. *Paris* has the shape `Xx`, *NASA* is `X`, and *1990s* is `dx`. That gives 51,887 different clues.

### 2. Add up every possible row of labels, without listing them

To learn, the model needs the probability of the right row of labels, compared with **all** possible rows. With 7 labels and 8 words, there are 5.8 million of them. The forward algorithm adds them all up in one pass, in [crf.py](src/namefinder/crf.py):

```python
before[:, 0] = start + fit[:, 0]
for t in range(1, fit.shape[1]):
    before[:, t] = log_sum(before[:, t - 1, :, None] + follow, axis=1) + fit[:, t]
```

After each word, it only needs one total per label: "all the ways to get here, ending in this label". A test compares this with listing every row on small examples.

### 3. Learn from the difference

The gradient of a CRF turns out to be simple. For every score: **how often the model expects it, minus how often it is really used**. If the model expects *I-LOC* after *O* too often, that score goes down.

### 4. Find the best row

The Viterbi algorithm does this. I explain it with a picture in [name-that-word-type](https://github.com/bhargav0823aus-rgb/name-that-word-type).

## Where it goes wrong

| Kind of mistake | How many |
|---|---|
| Found the name, but with the wrong start or end | 2,009 |
| Right words, wrong type | 1,738 |
| Missed the name completely | 297 |
| Marked something that is not a name | 208 |

- **Knowing where a name ends is hard.** *Cardiff Royal Infirmary, Roath, Cardiff* is a hospital followed by its address. The model swallowed *Roath* into the hospital's name.
- **It has no knowledge of the world.** It judges from spelling and neighbours, so it cannot know that *Celtic Frost* is a band.

**Sometimes the model is right and the answer key is wrong.** The labels were made automatically from Wikipedia links, not by people. In the test data:

| Text | Answer key says | The model said |
|---|---|---|
| Sydney Theatre Company | person | organisation |
| Kevin Riley | organisation | person |
| George III | organisation | person |

So the true score is probably a little better than 0.71. How much better, I cannot say without checking the labels by hand. The key also has some odd habits: songs and films are organisations, and butterflies are places.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 25 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                 # needs no data
python download.py               # 3 MB
python -m namefinder.evaluate    # about 2 minutes on a laptop CPU
python -m namefinder.plots
```

## Limits

- English only, and Wikipedia style only. Many of the "sentences" are titles or lists.
- Three types of name. Dates, products and events are not separated.
- One random seed.

## Credits

- Lafferty, McCallum and Pereira, *Conditional Random Fields* (2001)
- WikiANN: Pan et al., *Cross-lingual Name Tagging and Linking for 282 Languages* (2017), with the splits from Rahimi et al. (2019)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. **Find the Names**: conditional random field (you are here)
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
