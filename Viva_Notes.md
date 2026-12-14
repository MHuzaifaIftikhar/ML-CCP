# Viva Questions and Answers: Real-Time ASL Sign Language to English Translator

**Name:** Abdul Ahad
**Roll No:** 24F-AI-084
**Course:** Machine Learning (Practical), `AI-3202`, Complex Computing Activity (Lab 14)
**Institution:** Dawood University of Engineering & Technology (DUET), Karachi
**Instructor:** Engr. Hamza Farooqui

---

## Project in brief

Our system reads American Sign Language letters (A to Z) from a webcam and converts them into text, suggested sentences and spoken audio in real time.

1. The webcam streams 720p video at 30 FPS.
2. MediaPipe finds 21 3D keypoints on the hand.
3. We normalize them (wrist moved to the origin, divided by palm size) into 63 position- and size-independent numbers.
4. A tuned SVM or KNN classifies those 63 numbers into one of 26 letters in about 0.2 ms.
5. A 7-frame majority vote removes flicker.
6. Holding a letter steady adds it to the sentence, suggestions appear, and Windows text-to-speech reads the sentence aloud.
7. Holding a thumbs-up for 0.55 s switches between letter-reading mode and an AR pointer mode, where the index fingertip selects buttons.

### Key numbers

| Item | Value |
| :--- | :--- |
| Raw samples collected | 12,026 |
| Removed as noisy frames | 479 (4.0%) |
| Kept after cleaning | 11,547 |
| Train / test split | 9,237 / 2,310 (80/20, stratified, `random_state=42`) |
| Features / classes | 63 (21 points x 3 coordinates) / 26 |
| SVM (tuned) | RBF kernel, C=20, gamma=0.05, 99.70% test accuracy (baseline 96.54%) |
| KNN (tuned) | Manhattan distance, k=1, 98.96% test accuracy |
| Latency per sample | SVM 0.212 ms, KNN 0.143 ms |
| Smoothing | 7 frames, confidence at least 0.50, 3 agreeing frames |
| Thumbs-up toggle | 0.55 s hold, 2.0 s cooldown |
| AR pointer dwell | 0.80 s |
| Hold-to-add letter | 1.2 s |
| MediaPipe | 1 hand, detection and tracking confidence 0.50 |
| Automated tests | 7 of 7 pass |

---

## Part 1: Pipeline and hand landmarks

**Q1. What problem does the project solve?**
People who use sign language often cannot communicate with people who do not know it, and an interpreter is not always available. Our system recognizes the 26 ASL letters live from a webcam and converts them into text and speech.

**Q2. Why did you not train a CNN directly on the images?**
Pixel-based models are sensitive to lighting, skin tone, background and camera distance. They also need a large dataset and a heavy model. We convert the hand to 21 skeleton points first, which removes that noise, and then a light classical model (SVM or KNN) is enough. It classifies in under 0.25 ms with about 99% accuracy on our test split.

**Q3. What is MediaPipe and what does it output?**
MediaPipe HandLandmarker is Google's pretrained hand-tracking model. For every frame it returns 21 landmarks per hand, each with x, y and z. Index 0 is the wrist, 1-4 the thumb, 5-8 the index finger, 9-12 the middle finger, 13-16 the ring finger and 17-20 the pinky. The last point of each finger is its tip.

**Q4. Did you train MediaPipe?**
No, it is already pretrained. What we trained is the SVM and KNN classifier that runs on top of the landmarks.

**Q5. Why 63 features?**
There are 21 landmarks and each has 3 coordinates (x, y, z), so 21 x 3 = 63. Every column always means the same anatomical measurement, which is what SVM and KNN need.

**Q6. Explain the normalization step by step.**

1. **Translation:** subtract the wrist point from every landmark, so the wrist is always at (0, 0, 0). This removes the effect of where the hand is in the frame.
2. **Scaling:** divide every coordinate by the distance from the wrist to the middle-finger knuckle (landmark 9). This removes the effect of hand size and distance from the camera.
3. **Flattening:** turn the 21 normalized points into one 63-element vector.

$$\mathbf{p}_i'' = \frac{\mathbf{p}_i - \mathbf{p}_0}{\lVert \mathbf{p}_9 - \mathbf{p}_0 \rVert_2}$$

**Q7. Why is landmark 9 used for scaling?**
The wrist-to-middle-knuckle distance is the palm length. It stays almost the same for every letter, because the palm does not bend the way the fingers do, so it is a stable size reference.

**Q8. Why is the same normalization used in data collection and in live prediction?**
The model must see live data in exactly the same form as the training data. The same math is used in `data/collect_landmarks.py` (`_normalize_raw_landmarks`) and in `src/preprocessing.py` (`normalize_live_landmarks`), so both match.

**Q9. Does it work for both hands?**
The frame is mirrored for a natural view and all coordinates are relative to the wrist, so screen position does not matter. The model only knows the hand shapes present in our dataset, so we cannot guarantee the same accuracy on the other hand. The app tracks one hand at a time (`MP_MAX_NUM_HANDS = 1`).

**Q10. Why is z used if a webcam is 2D?**
MediaPipe estimates a relative depth for each landmark. This depth helps separate similar letters such as K, R and V, where the finger depth is different.

---

## Part 2: Data collection and preprocessing

**Q11. How did you collect the dataset?**
We built our own recorder, `data/collect_landmarks.py`. Pressing ENTER starts a 3-second countdown so we can form the sign properly, and then it records 100 frames automatically. It saves to disk every 25 frames so no data is lost. In total we collected 12,026 raw samples across the 26 letters.

**Q12. How did you keep the data clean while recording?**

- A 3-second countdown, so we do not record while the hand is still moving into position.
- A pose coach on screen for confusable letters: G vs H (turn the hand sideways), U vs V (fingers together vs spread), K (tilt about 15 degrees), M vs N (tilt the fist forward), O (angle about 30 degrees).
- Pressing C twice clears only the current letter, and a timestamped backup CSV is saved first.

**Q13. What cleaning does the preprocessing do?**

1. Fills numeric null values with column medians and drops rows with no label.
2. Removes duplicate rows.
3. Removes outlier frames per letter (see Q14).
4. Encodes the letters A to Z as 0 to 25.
5. Makes a stratified 80/20 train/test split.
6. Applies `StandardScaler`, fitted on the training data only.

**Q14. How does the outlier removal work?**
For each letter we compute the class centroid, which is the coordinate-wise median of its samples in 63-dimensional space. Then we compute the Euclidean distance of every sample from that centroid. A sample is removed if its distance is greater than median(d) + 2.2 x std(d). This removed 479 blurry or transition frames (4.0% of 12,026) and left 11,547 samples.

$$d_i = \lVert \mathbf{x}_i - \boldsymbol{\mu}_c \rVert_2, \qquad \text{drop if } d_i > \mathrm{median}(d) + 2.2\,\mathrm{std}(d)$$

**Q15. Why use the median for the centroid and not the mean?**
The median is robust to outliers. A mean would be pulled toward the bad frames we are trying to find.

**Q16. What is stratified splitting and why did you use it?**
Each letter keeps the same proportion in the train and test sets (about 80% and 20%), so no letter is missing or under-represented in the test set. We used `random_state=42` so the split can be reproduced. The result is 9,237 training and 2,310 test samples.

**Q17. What is data leakage and how did you avoid it?**
Data leakage is when information from the test set influences training. We fit `StandardScaler` only on `X_train` (`fit_transform`) and only applied `transform` to `X_test`, so the mean and standard deviation of the test set never reach the model.

**Q18. Why scale the features if they are already normalized?**
The geometric normalization removes position and size. `StandardScaler` then gives each of the 63 columns zero mean and unit variance. This matters for an RBF SVM and for KNN, because both depend on distances and are sensitive to feature scale.

**Q19. Are the classes balanced?**
The data was recorded in 100-frame batches for each letter, so the classes are roughly balanced, and the stratified split keeps each letter's share the same in train and test. Outlier removal can trim a few more frames from some letters than others, so the exact counts differ slightly.

**Q20. Did you use any other dataset?**
Yes, the app also supports a second static Kaggle dataset for comparison (`python src/train.py --dataset all`, and the D key in the app). The Kaggle importer converts 42-feature 2D data to 63 features by padding z with 0. All our main results are on our own custom dataset.

---

## Part 3: SVM, KNN, tuning and metrics

**Q21. Why SVM and KNN?**
They are the two algorithms required in our labs (Lab 06 SVM, Lab 08 KNN), and both suit a 63-dimensional numeric feature vector. SVM gives the best accuracy and KNN is the simplest and fastest.

**Q22. How does an SVM work?**
An SVM finds the boundary between classes with the largest margin, which is the widest gap to the nearest points of each class. With an RBF kernel it works in a transformed space, so it can separate classes that are not linearly separable. For 26 classes, scikit-learn's `SVC` uses one-vs-one internally.

$$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma \lVert \mathbf{x}_i - \mathbf{x}_j \rVert^2\right)$$

**Q23. What do C and gamma mean?**

- **C** is the penalty for misclassified training points. A high C fits the training data tightly (risk of overfitting); a low C allows a softer margin.
- **Gamma** controls how far the influence of one sample reaches. A high gamma gives a very local, wiggly boundary; a low gamma gives a smoother one.
- We use C=20.0 and gamma=0.05, found by grid search.

**Q24. How does KNN work?**
KNN stores all training samples. For a new hand vector it finds the k closest samples and predicts by voting. Our tuned model uses k=1 with Manhattan distance, so it simply takes the label of the single nearest training sample.

**Q25. Why Manhattan (L1) distance and k=1?**
Grid search and our K-sensitivity test (k from 1 to 11) found them best. In high dimensions like 63, L1 distance works better than L2 because it does not square large differences, so distances stay more distinct. k=1 works because our data is clean and each letter forms a tight cluster after normalization.

**Q26. What is GridSearchCV?**
It tries every combination from a grid of hyperparameters, scores each one with 5-fold stratified cross-validation, and returns the best combination. We used it in `src/tune.py`.

**Q27. What is 5-fold stratified cross-validation?**
The training set is divided into 5 parts that each have balanced classes. The model trains on 4 parts and validates on the remaining one, and this is repeated 5 times. The average score is used, so we do not pick parameters that only suit one lucky split.

**Q28. Why did the SVM improve from 96.54% to 99.70%?**
The baseline used default parameters. Tuning C and gamma matched the flexibility of the model to our data.

**Q29. Compare your two models.**

| Metric | SVM (tuned RBF) | KNN (tuned Manhattan) |
| :--- | :---: | :---: |
| Test accuracy | **99.70%** | 98.96% |
| Macro precision | **99.72%** | 99.01% |
| Macro recall | **99.69%** | 98.97% |
| Macro F1 | **99.70%** | 98.98% |
| Latency per sample | 0.212 ms | **0.143 ms** |

SVM is more accurate and KNN is faster. Both are far below the 33.3 ms available per frame at 30 FPS.

**Q30. Explain precision, recall and F1.**

- **Precision:** out of the samples predicted as a letter, how many were correct.
- **Recall:** out of the samples that really are that letter, how many we found.
- **F1:** the harmonic mean of precision and recall. "Macro" means the average over all 26 letters, with each letter counted equally.

**Q31. What is a confusion matrix and what does yours show?**
It is a 26 x 26 table of true letters against predicted letters, and the diagonal holds the correct predictions. Our matrix is almost entirely diagonal. The few remaining errors are between signs that look alike, mainly U/V, M/N, G/H and K/R.

**Q32. Why is `probability=True` set on the SVM?**
It enables Platt scaling, which gives class probabilities. We use these as the live confidence bar and for the confidence threshold in the smoother. It makes training slower but does not change the decisions much.

**Q33. Is 99.7% accuracy trustworthy? Could it be overfitting?**
The test set was never used for fitting or scaling, and the parameters were chosen by cross-validation on the training data only, so the number is honest for our dataset. However, the frames come from the same recording sessions, so neighbouring frames are very similar. Accuracy for a new person, new lighting or a new camera can be lower, and this is the main limitation of the project.

**Q34. Which model do you recommend?**
SVM, because accuracy matters most and 0.212 ms is already tiny. KNN is a good simple baseline, but it has to store the whole training set.

**Q35. Why do some results show 99.78% / 98.38% and others 99.70% / 98.96%?**
They come from two different runs. The tuning run (`src/tune.py`) used an earlier cleaned set of 11,120 samples (8,896 train / 2,224 test) and gave SVM 99.78% and KNN 98.38%. The final training run used the latest cleaned set of 11,547 samples (9,237 train / 2,310 test) and gave SVM 99.70% and KNN 98.96%. Our reported results are the final-split numbers.

---

## Part 4: Real-time use, smoothing, AR and speech

**Q36. How does the live app work?**
Each frame goes through MediaPipe, normalization, the scaler and the classifier. The prediction then goes to a smoother. When the same confident letter is held for 1.2 s (hold-to-add), it is added to the word or sentence buffer. Suggestions are made from the buffer and the sentence can be spoken.

**Q37. What is temporal smoothing and why do you need it?**
A single-frame prediction flickers while the hand moves from one letter to another. `TemporalSmoother` keeps the last 7 predictions in a FIFO `collections.deque`, ignores low-confidence ones, and takes a majority vote with `collections.Counter`. A letter is marked confident when at least 3 frames agree and the average confidence is at least 0.50.

**Q38. How does the thumbs-up toggle work?**
`is_thumbs_up` checks the hand geometry, normalized by palm size. The thumb tip (4) must be extended above the thumb joints and the index knuckles, and the four fingertips (8, 12, 16, 20) must be curled into the palm. Holding this for 0.55 s switches between Reading mode and AR Pointer mode, and a 2.0 s cooldown prevents accidental double toggles.

**Q39. Why is there a separate AR Pointer mode?**
In Reading mode every hand shape becomes a letter. If we moved the hand to press a button, the system would type random letters. Pointer mode pauses reading and uses the index fingertip (landmark 8) as a cursor.

**Q40. How is the pointer kept steady?**
We use exponential smoothing: new position = 0.55 x previous + 0.45 x current. This reduces hand tremor. Holding the pointer over a button for 0.80 s fills a ring and triggers the button (dwell selection), so no click is needed.

**Q41. How do the sentence suggestions work?**
`SentenceSuggestionEngine` has two layers.

- **Offline layer (under 1 ms):** letter-triggered phrases, shorthand expansion (for example WTR, HLP, TY, HW, GM), multi-word context scoring and fuzzy matching with `difflib`.
- **Optional online layer:** if a `GEMINI_API_KEY` is present in `.env`, a background thread asks the Gemini API and caches the result. It never blocks the video, and the app falls back to the offline layer when there is no internet.

**Q42. How does speech work without freezing the video?**
`SpeechEngine` uses a worker thread and a `queue.Queue`. The main loop puts the text in the queue and the worker calls the built-in Windows `System.Speech.Synthesis.SpeechSynthesizer`. Because it runs in a separate thread, the webcam loop is never blocked. It works offline but only on Windows.

**Q43. Is the system really real-time?**
Yes. One frame at 30 FPS gives a budget of 33.3 ms. Classification takes only 0.14 to 0.21 ms, which is over 150 times faster than needed. MediaPipe is the heavier step.

**Q44. What are the keyboard controls?**
R or thumbs-up: toggle mode. 1, 2, 3 or a mouse click: choose a suggestion. ENTER or V: speak. SPACE, BACKSPACE, A, X: add space, delete, add letter, clear. M: switch between SVM and KNN. D: switch between custom and Kaggle datasets. S: smoothing on or off. G: evaluation graphs. Q: quit.

**Q45. What tests does the project have?**
`tests/test_pipeline.py` is a 7-point automated suite and all 7 tests pass:

1. Configuration: 26 labels and 63 features.
2. Dataset integrity: 64 columns, no nulls, all 26 classes.
3. Artifact loading: SVM, KNN and scaler load and expose `predict_proba`, `predict` and `transform`.
4. Landmark normalization: output shape (1, 63) with no NaN values.
5. Model inference: SVM probabilities sum to 1.0 over 26 classes and KNN returns a valid class.
6. Temporal smoother: rejects low-confidence frames and stabilizes on a majority vote.
7. HUD rendering: frame shape stays (720, 1280, 3) and non-empty pixels are drawn.

**Q46. What is the role of `config.py`?**
It keeps all settings in one place: file paths, the 26 labels, SVM and KNN hyperparameters, the MediaPipe confidence (0.50) and the smoother settings (7 frames, 0.50 confidence, 3 stable frames).

**Q47. How is the code organized?**
There are four layers: data acquisition (`data/`), preprocessing and anomaly filtering (`src/preprocessing.py`), training and tuning (`src/train.py`, `src/tune.py`), and real-time inference with the AR HUD (`app.py`, `src/hand_tracker.py`, `src/utils.py`). `config.py` connects all of them.

**Q48. Why does `HandTracker` support two MediaPipe APIs?**
MediaPipe changed its Python API between versions. Our wrapper uses the legacy `solutions.hands` backend on older versions and the newer Tasks `HandLandmarker` on newer versions, including Python 3.14. If `models/hand_landmarker.task` is missing it is downloaded automatically. Both backends return the same 21-point output.

---

## Part 5: Tricky questions

**Q49. Your accuracy is 99.7%. Why might it fail in real use?**
Our data came from a small number of recording sessions, so the test set is very similar to the training set. A different person, hand size, skin tone, camera angle or lighting could lower the accuracy. Landmark features and normalization reduce this risk, but we have not measured it on new users. This is the main limitation, and testing on new people is the first thing we would improve.

**Q50. Which letters does the model confuse and why?**
Letters whose hand shapes look almost the same in 2D: U/V, M/N, K/R and G/H. That is why the recorder has a pose coach for them, and why the z-depth helps.

**Q51. Can it recognize J and Z?**
J and Z in ASL are motion signs that are drawn in the air. A single-frame classifier only sees a static pose, so it cannot recognize the motion properly. Recognizing them would need a sequence model, such as an LSTM, over several frames. We list this as future work.

**Q52. Is this deep learning?**
No. The deep-learning part is MediaPipe, a pretrained neural network that we use as a feature extractor. Our own models, SVM and KNN, are classical machine learning, which matches the requirements of the Machine Learning lab (AI-3202).

**Q53. What is the difference between overfitting and underfitting? Is your model either?**
Overfitting means very high training accuracy but low test accuracy. Underfitting means poor accuracy on both. Our test scores are high and the parameters were chosen by cross-validation on the training data, so we see no sign of either on our test split. The caveat is that the test split shares recording sessions with the training data (see Q33).

**Q54. What happens if there are two hands in the frame, or no hand?**
With no hand, MediaPipe returns no landmarks, the smoother receives a low-confidence "no hand" update, and nothing is added. The app is configured to track one hand (`MP_MAX_NUM_HANDS = 1`).

**Q55. Why is KNN with k=1 not too noisy?**
k=1 is noisy on messy data, which is why we removed outliers first. After cleaning, each letter forms a tight cluster, so the nearest neighbour is almost always the right letter. It can still be fragile for a new user.

**Q56. What would you improve with more time?**

- Record more people, backgrounds and lighting conditions.
- Test on a completely held-out person, not just a held-out split.
- Add a motion model for J and Z, and for whole words.
- Add cross-platform speech, since the current engine is Windows-only.
- Support two-hand signs and a word-level vocabulary.
