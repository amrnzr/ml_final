# Dataset documentation

## QEVD frontal depth

Source and research-use agreement

https://www.qualcomm.com/developer/software/qevd-dataset

https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Dataset-Research-License-Feb-25-2025.pdf

Raw QEVD videos are obtained from Qualcomm after accepting the applicable terms. Section 3 restricts redistribution of the original data. The public repository includes our selected clip identifiers and extracted training features.

- `ml/qevd_250_manifest.csv` gives the 250 selected training clip IDs, group and target.
- `delivery_training/qevd_train_features.csv` provides the six features and labels for training.
- `delivery_training/qevd_test_features.csv` provides the independent 40-clip test.
- `ml/pose_features.py` implements extraction.

To inspect the original clips, obtain the official dataset and locate the selected IDs in its extracted files. Put clips in the local `ml/data/qevd_review` or `ml/data/qevd_growth` directories as appropriate. The prepared training workflow runs directly from the supplied CSV files.

## Fitness-7 side view

Source

https://data.mendeley.com/datasets/kgbb3yn47p/3

Title — A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels.

Creators — Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P and Abhishek Mashetty.

DOI — 10.17632/kgbb3yn47p.3. License — Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/.

The repository contains extracted features, visual labels and original video hashes for 48 source side-view recordings. Obtain MP4 files from the source above if you want to repeat pose extraction. Training from prepared features works without the videos.

Three files duplicate other recordings byte for byte. The side training code deduplicates content and merges subject groups connected by duplicate recordings. There are 45 unique recordings.

- `ml/side_visual_annotations.csv` contains visual labels for selected repetition windows.
- `ml/output/side_view/rep_candidates.csv` contains segmentation and feature candidates.
- `ml/output/side_view/training_manifest.csv` includes the final split and label sources.
- `delivery_training/side_train_labelled_features.csv` and `side_holdout_labelled_features.csv` contain windows with at least one target label.

There are 37 labelled training and 17 holdout windows. Each head has fewer examples when a target label is missing. The heads use 33/15 hips, 25/11 chest, and 37/16 depth train/test examples.

## Earlier teammate model

`ml/teammate/dataset_landmarks.csv` and `train_side_unified.py` are the supplied frame-level dataset and training code. The serialized fallback estimator is HistGradientBoostingClassifier despite the lgbm filename. This older model supplies the live provisional counter.

## Team recording evaluation

`repetitions.csv` contains manual boundaries and broad error labels. `ml/output/side_view/own_video_replay.json` records the offline final-counter outputs. The original personal recordings are kept locally.
