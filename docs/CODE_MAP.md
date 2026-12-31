# Code map: Named Entity Recognition Using a CRF

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [data.py](../src/namefinder/data.py) | Reads the sentences and their labels. | nothing else here |
| [features.py](../src/namefinder/features.py) | Describes each word with simple clues. | nothing else here |
| [crf.py](../src/namefinder/crf.py) | The conditional random field, with every gradient written out. | nothing else here |
| [evaluate.py](../src/namefinder/evaluate.py) | Trains both versions and compares whole names. | [crf.py](#crfpy), [data.py](#datapy), [features.py](#featurespy) |
| [plots.py](../src/namefinder/plots.py) | Draws the link scores and the results. | [data.py](#datapy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## data.py

Reads the sentences and their labels.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`read()`](../src/namefinder/data.py#L10) | Returns words and label numbers for each sentence<br>*Takes* `split` | Used for training, checking and testing | `main` in evaluate.py |

## features.py

Describes each word with simple clues.

The model never sees the letters of a word. It only sees this list of clues, and each clue is simply there or not there. `Features` turns the clues into column numbers, and throws away those that appear only once.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape()`](../src/namefinder/features.py#L9) | Turns a word into a pattern such as Xx or dx<br>*Takes* `word` | Names are often recognised by their capitals | `describe` |
| [`describe()`](../src/namefinder/features.py#L15) | Lists the clues for one word: itself, its neighbours, its start and end<br>*Takes* `words`, `i` | This is all that the model sees | `Features.fit`, `Features.transform` |
| [`class Features`](../src/namefinder/features.py#L31) | Gives every clue a column number | Training and test words must use the same columns | `main` in evaluate.py |
| [`.fit()`](../src/namefinder/features.py#L32) | Keeps the clues seen at least twice<br>*Takes* `sentences`, `at_least=2` | Clues seen only once teach nothing | `main` in evaluate.py |
| [`.transform()`](../src/namefinder/features.py#L38) | Turns a sentence into a sparse table, with one row for each word<br>*Takes* `words` | Each word has at most 14 clues out of 51,887, so only those are stored | `main` in evaluate.py |

## crf.py

The conditional random field, with every gradient written out.

The arrays always have the same three directions: sentence, word, label. Sentences of the same length are handled together, so the whole group is calculated in one go and not one sentence after another.

`forward` and `backward` meet in `loss_and_gradients`. Everything before a word comes from one and everything after it from the other. Together they give the chance of each label at each word, and the chance of each link.

`CRF` itself is short. It keeps the scores, asks the functions above for the gradients, and improves the scores a little with each group of sentences.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`log_sum()`](../src/namefinder/crf.py#L11) | Adds numbers that are stored as logs<br>*Takes* `x`, `axis` | The sums would be too large for the computer otherwise | `backward`, `forward` |
| [`forward()`](../src/namefinder/crf.py#L17) | Adds up the scores of all possible label rows, from left to right<br>*Takes* `fit`, `follow`, `start`, `end` | Learning needs this total, and listing the rows is impossible | `loss_and_gradients` |
| [`backward()`](../src/namefinder/crf.py#L29) | The same from right to left<br>*Takes* `fit`, `follow`, `end` | Together with forward, it gives the chance of each label at each word | `loss_and_gradients` |
| [`loss_and_gradients()`](../src/namefinder/crf.py#L38) | Measures how wrong the model is and how to improve it<br>*Takes* `fit`, `y`, `follow`, `start`, `end` | Expected counts minus true counts, for every score | `CRF.step` |
| [`best_path()`](../src/namefinder/crf.py#L55) | Finds the single best row of labels (Viterbi)<br>*Takes* `fit`, `follow`, `start`, `end` | Used after training, to make predictions | `CRF.predict` |
| [`class CRF`](../src/namefinder/crf.py#L70) | Holds the scores and learns them | Can run with or without links between labels | `train` in evaluate.py |
| [`.__init__()`](../src/namefinder/crf.py#L73) | Sets the scores for words, links, starts and ends to zero<br>*Takes* `n_features`, `n_labels`, `links=True` | links=False gives the version without the blue lines | runs when you create one |
| [`.step()`](../src/namefinder/crf.py#L81) | Learns from one group of sentences<br>*Takes* `X`, `y`, `rate`, `shrink` | One small improvement, repeated thousands of times | `train` in evaluate.py |
| [`.predict()`](../src/namefinder/crf.py#L96) | Scores every label for every word, then finds the best row for each sentence<br>*Takes* `X`, `n_words` | Used for checking during training and for the final test | `predict` in evaluate.py |

## evaluate.py

Trains both versions and compares whole names.

Both versions run through the same function `train`, with the same clues, the same order of sentences and the same number of rounds. The only difference is `links=True` or `links=False`. So the gap in the results can only come from the links.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`names_in()`](../src/namefinder/evaluate.py#L15) | Turns a row of labels into a set of names<br>*Takes* `labels` | A name only counts if its start, end and type are right | `main`, `score` |
| [`score()`](../src/namefinder/evaluate.py#L28) | Works out precision, recall and F1 for each type<br>*Takes* `truth`, `guess` | Used for every method | `main`, `train` |
| [`broken()`](../src/namefinder/evaluate.py#L42) | Counts labels that make no sense, such as I-PER after O<br>*Takes* `labels` | Shows what the links prevent | `main` |
| [`batches()`](../src/namefinder/evaluate.py#L47) | Groups sentences of the same length<br>*Takes* `items`, `size`, `rng=None` | No filler is needed, which keeps the code simple | `predict`, `train` |
| [`predict()`](../src/namefinder/evaluate.py#L62) | Labels a whole data set, one group of equal length at a time<br>*Takes* `model`, `items` | Puts the answers back in their original order at the end | `main`, `train` |
| [`train()`](../src/namefinder/evaluate.py#L70) | Trains one version and keeps its best round<br>*Takes* `items`, `val`, `n_features`, `links`, `rounds=8`, `rate=0.02`, `shrink=1e-05`, `seed=0` | Both versions get exactly the same treatment | `main` |
| [`capitals()`](../src/namefinder/evaluate.py#L84) | Calls every run of capitalised words a place<br>*Takes* `words` | The simplest baseline | `main` |
| [`main()`](../src/namefinder/evaluate.py#L92) | Runs the whole comparison and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the link scores and the results.

The table of link scores comes straight from the trained model. The black edges are added by rule: they mark the combinations that make no sense.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/namefinder/plots.py#L17) | Draws the table of link scores and the comparison | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L14) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_namefinder.py](../tests/test_namefinder.py)**

- Forward adds up every possible row of labels
- Viterbi finds the best of them
- Gradients match small nudges
- Without links it is an ordinary classifier
- Learns a rule that needs links
- Names and scores
- Features
