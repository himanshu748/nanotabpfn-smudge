# Smudge · Silent explainer

## 0:00  Can a model learn to doubt labels?

A volunteer tags a flower incorrectly. A confident learner can copy that mistake into many future predictions.

## 0:15  Start with a line

Each table gets a different line. Dots above it normally count as positive. Hide some colors and ask the model to fill them in.

## 0:30  Where can it look?

Read across a row to connect measurements to labels. Read down columns to compare examples. Only the labeled rows can answer.

## 0:45  One change

Reverse a random subset of the labels the model sees. Give each table its own error probability between 0 and 30%.

## 1:00  Train both from scratch

Same seed and 24,000 tables per arm. Lower loss means less surprise on synthetic answers. Real examples come next.

## 1:15  Hold out the answers

Flip exactly 0, 4, 8 or 12 labels out of 40. Keep every hidden answer intact and use nested sets of edits. Each trial has 40 examples and 60 hidden answers.

## 1:30  How far off is a forecast?

A probability of 0.8 costs 0.04 if the answer is yes and 0.64 if it is no. Average these squared errors to get Brier. Lower wins.

## 1:45  Across five real datasets

At 8 flips, mean Brier went from 0.1969 to 0.1616. Smudge improved on 5 of five tasks.

## 2:00  Look inside the average

Confident errors per 60 went from 8.020 to 3.720. Bars compare Brier on each task at 8 flips.

## 2:15  What should we trust?

Lower average probability error here. Real annotators may systematically confuse one class. Random reversals cannot simulate all of that behavior.
