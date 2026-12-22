# Dyslexia Screening Model – Test Interface

Streamlit interface to the stacked ensemble model developed in the PhD thesis
"An Ensembled Machine Learning Model for Early Detection of Dyslexia" (SofTorch Personal Project, Babcock University).

**Research prototype.** The model was trained on the open Dytective dataset (Spanish-language,
Rello et al., 2020) and has not been validated on Nigerian children. Its output is a screening
estimate that needs further assessment by a qualified professional; it is not a diagnosis.

Input: a CSV file of gamified test results in the Dytective format (one row per pupil),
with no names or other identifying details.
