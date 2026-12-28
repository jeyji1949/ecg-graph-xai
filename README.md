# Explainable graph models for ECG

**Question:** when a graph neural network detects a heart abnormality on an ECG,
does its explanation point to the leads and waves that cardiology expects?

Data: CODE-15% (https://zenodo.org/records/4916206), CC BY 4.0.

## Folders
| Folder | What goes in it |
|---|---|
| data/raw | downloaded files, never edited |
| data/interim | half-processed data (for example detected waves) |
| data/processed | data ready for the models |
| docs | decisions, reading notes, protocol, roadmap |
| notebooks | exploring and plotting |
| src | reusable Python code |
| models | saved trained models |
| results | figures and tables for the report |

## Rules
1. Never edit files in data/raw.
2. No patient data in Git.
3. Write the protocol before training.
4. Split by patient, not by ECG.
