# Named Entity Recognition Using a CRF

Given *Nelson Mandela visited New York*, which words are names, where does each name start and end, and is it a person, a place or an organisation?

This project answers that with a **conditional random field** (CRF), written from scratch in NumPy. The learning step is worked out by hand and checked against small numerical nudges.

## Where this is used

Finding names is one of the most practical tasks in the field. Its official title is *named entity recognition*.

- **Protecting privacy.** Before medical notes or court files are shared, the names in them have to be found and blacked out.
- **Following the news.** Companies want to know when they are mentioned, and in connection with whom.
- **Searching.** If you type *Paris Hilton*, a search engine should not show you hotels.
- **Filling databases.** Contracts, invoices and reports are full of people, companies and places that somebody would otherwise have to copy by hand.

**A little history.** The term "named entity" was coined for a competition in 1995. Conditional random fields were invented in 2001 and were the standard method for more than ten years. Today the clues come from large neural networks, but some systems still put the same CRF on top of them, for the reason that this project shows.

### The words used on this page

| Term | Meaning |
|---|---|
| PER, LOC, ORG | person, place (location) and organisation |
| B, I, O | beginning of a name, inside a name, and outside any name |
| Clue (feature) | one simple fact about a word, for example "it starts with a capital letter" |
| Link | the score for one label following another |
| Gradient | the direction in which a score has to change to make the model better |

## The idea

Each word gets a label. **B** marks the first word of a name, **I** marks a word that continues it, and **O** means "not a name":

![Words, labels and the links between them](images/crf.png)

The obvious method is to look at each word and pick its best label. But labels are not independent. *I-PER* (continuing a person's name) makes no sense straight after *O*, because there is no name to continue.

A CRF adds the blue lines: a score for each label **given the one before it**. Then it picks the best row of labels as a whole.

### An example that fits on paper

Take two words, *in Paris*, and only two labels: O and PLACE. Suppose the model has these scores:

- *in* fits O with 2 points and PLACE with 0.
- *Paris* fits O with 0 points and PLACE with 2.
- O after O gets 1 extra point. All other links get 0.

![Four paths through two words](images/four-paths.png)

There are four ways to label the two words. Each path adds up its points, and *e* to the power of the total says how much weight it has:

| Labels | Points | Weight | Chance |
|---|---|---|---|
| O, O | 2 + 1 + 0 = 3 | 20.1 | 24% |
| **O, PLACE** | 2 + 0 + 2 = **4** | 54.6 | **66%** |
| PLACE, O | 0 + 0 + 0 = 0 | 1.0 | 1% |
| PLACE, PLACE | 0 + 0 + 2 = 2 | 7.4 | 9% |

Together the weights are 83.1. The chance of a path is its weight divided by that sum. With two words, you can write down every path. With ten words and seven labels there are 282 million, and that is why the clever part of this project is adding them up without listing them.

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

This is everything that the model knows about *Mandela* in *Nelson Mandela visited New York*:

`word=mandela` · `shape=Xx` · `start=man` · `end=ela` · `end2=la` · `before=nelson` · `before shape=Xx` · `shape pair before=Xx Xx` · `after=visited` · `after shape=x` · `shape pair after=Xx x` · `two after=new`

If the word itself was never seen in training, the other clues still work. Two capitalised words in a row, followed by a word in small letters, look like a person who is about to do something.

### 2. Add up every possible row of labels, without listing them

To learn, the model needs the probability of the right row of labels, compared with **all** possible rows. With 7 labels and 8 words, there are 5.8 million of them. The forward algorithm adds them all up in one pass, in [crf.py](src/namefinder/crf.py):

```python
before[:, 0] = start + fit[:, 0]
for t in range(1, fit.shape[1]):
    before[:, t] = log_sum(before[:, t - 1, :, None] + follow, axis=1) + fit[:, t]
```

After each word, it only needs one total per label: "all the ways to get here, ending in this label". A test compares this with listing every row on small examples.

**The small example again.** After *in*, the totals are 2 for O and 0 for PLACE. For *Paris* the algorithm adds up both ways to get to each label:

- ending in O: `log(e^(2 + 1) + e^(0 + 0)) + 0 = 3.05`
- ending in PLACE: `log(e^(2 + 0) + e^(0 + 0)) + 2 = 4.13`

The sum of everything is `log(e^3.05 + e^4.13) = 4.42`, which is the logarithm of 83.1. That is exactly the sum from the table above, and no path was ever written down.

### 3. Learn from the difference

The gradient of a CRF turns out to be simple. For every score: **how often the model expects it, minus how often it is really used**. If the model expects *I-LOC* after *O* too often, that score goes down.

In the small example, the model gives the step from O to PLACE a chance of 66%. If *O, PLACE* is the right answer, the truth is 100%. So the score for this link goes up, in proportion to the missing 34%. The link from O to O was expected 24% of the time and is not used at all, so its score goes down.

### 4. Find the best row

The Viterbi algorithm does this. I explain it with a picture in [part-of-speech-tagging-using-hmm](https://github.com/bhargav0823aus-rgb/part-of-speech-tagging-using-hmm).

### How the score works

Only whole names count. If the text says *New York City* and the model marks only *New York*, that is **two** mistakes: one name was missed, and one was marked that does not exist. This is strict, but half a name is of little use in practice.

The three types are not equally hard:

| Type | F1 | Why |
|---|---|---|
| Person | 0.81 | two or three capitalised words, often with a well-known first name |
| Place | 0.72 | often inside other names, as in *University of Oxford* |
| Organisation | 0.59 | can look like anything: a person (*Ford*), a place (*Chelsea*) or an ordinary word (*Apple*) |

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

## Questions you might ask

**What is the difference from a hidden Markov model?** Both use links between neighbouring labels, and both find the best row with the Viterbi algorithm. A hidden Markov model has to explain how the *words* came about, which makes it hard to use overlapping clues such as "ends in *-ela*" and "starts with *man*" at the same time. A CRF only has to explain the *labels*. It can use any clue you can think of.

**Why does the version without links make 5,062 impossible labels?** It judges every word alone. In *Bradley Beal*, the first word looked like the start of an organisation to it and the second like the inside of a person. Each decision was reasonable, and together they make no sense.

**Why write the gradient by hand?** To see that there is no magic in it: expected minus true. A test nudges every score by a tiny amount, measures how the loss changes, and compares that with the formula.

**What would come next?** Better clues. The model only knows spelling and neighbours. Word vectors would tell it that *Oslo* and *Lima* are used in the same way, even if it has seen only one of them.

## Limits

- English only, and Wikipedia style only. Many of the "sentences" are titles or lists.
- Three types of name. Dates, products and events are not separated.
- One random seed.

## Credits

- Lafferty, McCallum and Pereira, *Conditional Random Fields* (2001)
- WikiANN: Pan et al., *Cross-lingual Name Tagging and Linking for 282 Languages* (2017), with the splits from Rahimi et al. (2019)
