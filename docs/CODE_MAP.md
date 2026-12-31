# Code map: Find the Names

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)

Each box is a file. Orange boxes are the ones you run. An arrow from A to B means that A uses something from B.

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
| [`read()`](../src/namefinder/data.py#L10) | Returns words and label numbers for each sentence | Used for training, checking and testing | `main` in evaluate.py |

## features.py

Describes each word with simple clues.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape()`](../src/namefinder/features.py#L9) | Turns a word into a pattern such as Xx or dx | Names are often recognised by their capitals | `describe` |
| [`describe()`](../src/namefinder/features.py#L15) | Lists the clues for one word: itself, its neighbours, its start and end | This is all that the model sees | `Features.fit`, `Features.transform` |
| [`class Features`](../src/namefinder/features.py#L31) | Gives every clue a column number | Training and test words must use the same columns | `main` in evaluate.py |
| [`.fit()`](../src/namefinder/features.py#L32) | Keeps the clues seen at least twice | Clues seen only once teach nothing | any code that has one |
| [`.transform()`](../src/namefinder/features.py#L38) | Turns a sentence into a sparse table, with one row for each word | Each word has at most 14 clues out of 51,887, so only those are stored | any code that has one |

## crf.py

The conditional random field, with every gradient written out.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`log_sum()`](../src/namefinder/crf.py#L11) | Adds numbers that are stored as logs | The sums would be too large for the computer otherwise | `backward`, `forward` |
| [`forward()`](../src/namefinder/crf.py#L17) | Adds up the scores of all possible label rows, from left to right | Learning needs this total, and listing the rows is impossible | `loss_and_gradients` |
| [`backward()`](../src/namefinder/crf.py#L29) | The same from right to left | Together with forward, it gives the chance of each label at each word | `loss_and_gradients` |
| [`loss_and_gradients()`](../src/namefinder/crf.py#L38) | Measures how wrong the model is and how to improve it | Expected counts minus true counts, for every score | `CRF.step` |
| [`best_path()`](../src/namefinder/crf.py#L55) | Finds the single best row of labels (Viterbi) | Used after training, to make predictions | `CRF.predict` |
| [`class CRF`](../src/namefinder/crf.py#L70) | Holds the scores and learns them | Can run with or without links between labels | `train` in evaluate.py |
| [`.__init__()`](../src/namefinder/crf.py#L73) | Sets the scores for words, links, starts and ends to zero | links=False gives the version without the blue lines | runs when you create one |
| [`.step()`](../src/namefinder/crf.py#L81) | Learns from one group of sentences | One small improvement, repeated thousands of times | any code that has one |
| [`.predict()`](../src/namefinder/crf.py#L96) | Scores every label for every word, then finds the best row for each sentence | Used for checking during training and for the final test | any code that has one |

## evaluate.py

Trains both versions and compares whole names.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`names_in()`](../src/namefinder/evaluate.py#L15) | Turns a row of labels into a set of names | A name only counts if its start, end and type are right | `main`, `score` |
| [`score()`](../src/namefinder/evaluate.py#L28) | Works out precision, recall and F1 for each type | Used for every method | `main`, `train` |
| [`broken()`](../src/namefinder/evaluate.py#L42) | Counts labels that make no sense, such as I-PER after O | Shows what the links prevent | `main` |
| [`batches()`](../src/namefinder/evaluate.py#L47) | Groups sentences of the same length | No filler is needed, which keeps the code simple | `predict`, `train` |
| [`predict()`](../src/namefinder/evaluate.py#L62) | Labels a whole data set, one group of equal length at a time | Puts the answers back in their original order at the end | `main`, `train` |
| [`train()`](../src/namefinder/evaluate.py#L70) | Trains one version and keeps its best round | Both versions get exactly the same treatment | `main` |
| [`capitals()`](../src/namefinder/evaluate.py#L84) | Calls every run of capitalised words a place | The simplest baseline | `main` |
| [`main()`](../src/namefinder/evaluate.py#L92) | Runs the whole comparison and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the link scores and the results.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/namefinder/plots.py#L17) | Draws the table of link scores and the comparison | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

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
