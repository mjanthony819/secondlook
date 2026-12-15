# Second Look

A short-answer checker that reads what a student wrote, not just whether the final answer matched.
Paste a question, the reference answer and a student answer: a trained model says whether the answer
shows understanding, only partly does, or does not, and it abstains when it is not confident.

Live: https://mjanthony819.github.io/secondlook/

## What it does

- Three labels: **correct**, **partially correct**, **not correct** (contradictory, irrelevant and
  out-of-domain answers folded together).
- A confidence bar per label, and a 0.6 cutoff: under it the tool says "not sure, send to a human"
  instead of guessing.
- A short explanation: the words in the answer that pushed the decision, plus how much of the
  reference answer's vocabulary the student actually covered.
- Everything runs in the browser. The exported weights are the model: no server, no API key,
  no answer text leaving the page.

## The honest numbers

Trained on the official SemEval-2013 Task 7 training split. Scored on the official
`test-unseen-questions` split, so every scored question was new to the model.

| Model | Held-out answers | Accuracy | Macro F1 | Majority-class baseline |
|---|---|---|---|---|
| Beetle (elementary science) | 819 | 59.5% | 0.57 | 42.0% |
| SciEntsBank (science, many domains) | 733 | 48.8% | 0.46 | 41.1% |

Abstention is the point, not a footnote. On Beetle, keeping only answers the model is at least 60%
sure about leaves 74% coverage at 65% accuracy; at 80% confidence it keeps 41% and is right 74% of
the time. On SciEntsBank the gain over always guessing the biggest class is small, and the page says so.

## What it is not

- Not an autograder. It sorts answers into three coarse buckets and abstains. It never assigns marks.
- It reads wording, not reasoning. Right answer for the wrong reason can pass; a correct paraphrase in
  unfamiliar words can fail.
- Trained on science short answers. Other subjects and long essay answers are out of distribution.

## How it works

1. `01_parse.py` turns the SemEval XML into `sra.csv` (question, reference answers, student answer, label, split).
2. `02_train_eval.py` trains and evaluates: word unigrams and bigrams of the answer, the same for
   question+reference context, and six numeric overlap features (Jaccard and coverage against the
   reference, coverage against the question, log lengths, negation presence), into a multinomial
   logistic regression.
3. `03_export.py` writes the weights to `model-*.json` plus `metrics.json` for the page.
4. `04_testcases.py` dumps held-out cases used to check that the JavaScript inference reproduces the
   scikit-learn probabilities (max absolute difference 4e-5, from rounding in the export).

## Data

SemEval-2013 Task 7 student response analysis: SciEntsBank and Beetle, used under the dataset's
research licence. Nothing from the dataset is redistributed here; the scripts expect the original XML
files from https://github.com/myrosia/semeval-2013-task7.

## Built with AI assistance

Built by an AI agent working on the user's behalf, with the model training, evaluation and page code
written in this session. The dataset, the split and the numbers are real and reproducible with the
scripts above.
