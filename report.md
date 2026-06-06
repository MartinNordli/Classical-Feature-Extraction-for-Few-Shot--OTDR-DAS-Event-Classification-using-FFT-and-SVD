# Classical Feature Extraction for Few-Shot Phi-OTDR/DAS Event Classification using FFT and SVD

## Abstract

Distributed Acoustic Sensing (DAS) and Phi-OTDR systems produce spatial-temporal vibration measurements that can be interpreted as waterfall plots. Modern representation learning methods, such as DAS-MAE-style masked autoencoders, are attractive for this kind of data because they can learn features from large collections of unlabeled signals. However, before using a deep representation model, it is useful to ask how far a simple classical data mining baseline can go.

This project evaluates a lightweight baseline for Phi-OTDR event classification using the open BJTUSensor dataset. The method avoids deep learning entirely. Each sample is normalized, downsampled, and represented using raw flattened signals, FFT frequency-band energy, SVD low-rank summaries, and a combined FFT+SVD feature vector. The feature sets are evaluated with k-nearest neighbor (kNN) and Linear Discriminant Analysis (LDA), both in a full-data setting and in a few-shot setting where only a small number of labeled samples per class are available.

The strongest full-data model was FFT+SVD with kNN (`k = 3`), achieving accuracy `0.9617` and macro F1-score `0.9613` on the readable test set. In the few-shot experiment, FFT+SVD also performed best, reaching mean macro F1-score `0.5729` with 5 labeled samples per class and `0.8757` with 100 labeled samples per class. The results show that frequency-domain features provide a strong and interpretable classical baseline, while SVD adds a small amount of complementary spatial-temporal structure.

## 1. Introduction

DAS and Phi-OTDR sensing systems use optical fibers as distributed vibration sensors. Instead of producing a single scalar measurement, they produce a signal over both space and time. A short event segment can therefore be viewed as a small matrix: spatial channels along one axis and time samples along the other. This matrix view is important because events such as walking, knocking, digging, watering, and shaking do not differ only in average amplitude. They differ in temporal rhythm, frequency content, spatial spread, and the way vibration energy moves through the measured channels.

The long-term motivation for this work is representation learning for DAS data. Methods such as DAS-MAE use masked reconstruction to learn representations from waterfall plots, and this is a promising direction for a thesis project. For a Data Mining course project, however, implementing a masked autoencoder would move the focus away from classical methods and toward deep learning engineering. A better course-level question is whether simple data mining tools already reveal useful structure in the data.

The central research question is therefore:

**Can classical feature extraction methods, especially FFT-based frequency features and SVD-based low-rank features, provide useful representations for few-shot Phi-OTDR/DAS event classification?**

This question matters for two reasons. First, a classical baseline gives a reference point for future deep models. If a learned representation cannot clearly outperform a compact FFT feature vector, then the added model complexity is difficult to justify. Second, classical features are interpretable. FFT features connect directly to vibration frequencies, while SVD features describe the rank structure of the spatial-temporal event matrix. These interpretations make the experiment useful even if the final performance is not state of the art.

## 2. Dataset

The experiment uses the open BJTUSensor Phi-OTDR event dataset. The dataset contains six event categories that are relevant to fiber-optic perimeter or infrastructure monitoring: background, digging, knocking, watering, shaking, and walking.

| Label | Class |
|---:|---|
| 0 | background |
| 1 | digging |
| 2 | knocking |
| 3 | watering |
| 4 | shaking |
| 5 | walking |

The local copy follows the provided train/test split with `12,335` training labels and `3,084` test labels. One local test `.mat` file was zero bytes, so it was skipped and recorded in `results/skipped_samples.csv`. The final evaluation used all `12,335` training samples and `3,083` readable test samples.

Each readable sample is stored in a MATLAB `.mat` file under the key `data`. The stored array has shape `10000 x 12`, meaning 10,000 time samples and 12 spatial channels. The loader transposes each sample to `12 x 10000` so the rest of the project consistently uses the convention `channels x time`.

![Figure 1. Example normalized waterfall samples, one per class.](figures/figure_1_waterfalls.png)

Figure 1 shows why the waterfall interpretation is natural for this dataset. The classes have visible differences in texture and energy distribution, but the distinction is not simple enough to be captured by a single amplitude statistic. Some classes contain localized bursts, while others have broader or more repeated patterns. This motivates extracting features that summarize temporal frequency content and spatial-temporal structure.

## 3. Preprocessing

The preprocessing stage is intentionally simple. A goal of this project is to evaluate classical representations, not to build a complicated signal-processing pipeline. Each sample is processed independently in three steps.

First, the signal is converted to `float32`. The raw files are stored as integer values, but the later normalization, FFT, and SVD computations require floating-point arithmetic.

Second, each spatial channel is z-score normalized over time within the same sample. This removes the channel-specific mean and scales by the channel-specific standard deviation. The reason for normalizing per sample and per channel is that the classifiers should respond to event structure rather than absolute intensity offsets. Without normalization, kNN distances could be dominated by baseline level differences that are not necessarily class-discriminative.

Third, the time axis is downsampled from 10,000 samples to 1,000 samples using average pooling. This reduces computational cost while keeping the broad temporal structure of each event. Average pooling was chosen instead of simple slicing because it gives a smoother summary of each time window and is less sensitive to the exact alignment of short spikes. The downsampled sample has shape `12 x 1000`.

This preprocessing is deliberately conservative. It keeps the matrix interpretation of the signal intact, avoids adding domain-specific assumptions, and makes the later feature comparisons easier to explain.

## 4. Feature Extraction

The project compares four feature representations. They are designed to answer different questions about the same signal: What happens if the data is used almost directly? What if only frequency structure is kept? What if only low-rank matrix structure is kept? And what if the two compact summaries are combined?

| Feature set | Description | Dimension |
|---|---|---:|
| Raw | Flatten normalized `12 x 1000` waterfall | 12000 |
| FFT | Temporal FFT power split into 20 bands per channel | 240 |
| SVD | 12 normalized singular values plus 5 cumulative energy ratios | 17 |
| FFT+SVD | Concatenated FFT and SVD features | 257 |

### 4.1 Raw Downsampled Baseline

The raw baseline flattens the normalized and downsampled `12 x 1000` matrix into a 12,000-dimensional vector. This baseline is important because it tests whether the classifiers can use the signal directly after minimal preprocessing. It is not expected to be the best representation. High-dimensional raw vectors are often difficult for kNN because distances become less meaningful, and they are also difficult for LDA because the class structure may not be close to linear in raw signal space.

Still, including the raw baseline is useful. It prevents the experiment from only comparing engineered features against each other. If FFT and SVD perform better than raw flattening, that supports the claim that feature extraction is doing meaningful work.

### 4.2 FFT Frequency-Band Features

The FFT representation is motivated by the physical nature of vibration events. Different activities can produce different temporal rhythms and frequency distributions. Walking may contain repeated impacts, knocking may contain sharper impulses, and background noise may have lower or more diffuse energy. These differences may be clearer in the frequency domain than in the raw time domain.

For each of the 12 channels, the real FFT is computed along the time axis. The DC component is removed because the preprocessing already centers each channel, and the remaining power spectrum is divided into 20 frequency bands. The mean power in each band is used as a feature. This produces `12 x 20 = 240` features per sample.

![Figure 2. Example time-domain signals and FFT magnitude spectra.](figures/figure_2_fft_examples.png)

Figure 2 illustrates the motivation for FFT features. Even when looking at a single channel, the time-domain signal and the FFT spectrum reveal differences between event types. The FFT features compress this information into a small vector while preserving the idea that class differences may appear as differences in spectral energy.

### 4.3 SVD Low-Rank Features

The SVD representation treats each event sample as a spatial-temporal matrix rather than as 12 separate time series. Singular values describe how much of the matrix energy can be explained by a small number of dominant spatial-temporal components. If an event produces a coherent pattern across channels, it may have a different singular-value profile than background noise or a more localized event.

For each sample, the singular values are computed and normalized by their sum. This makes the feature describe relative structure rather than total signal energy. The feature vector also includes cumulative energy ratios for `k = 1, 2, 3, 5, 10`, which summarize how quickly the singular-value spectrum concentrates.

![Figure 3. Average normalized singular value curves by class.](figures/figure_3_svd_curves.png)

Figure 3 shows that the average singular-value curves are not identical across classes. This suggests that SVD captures some class-dependent matrix structure. However, SVD is a very compressed summary. It keeps information about energy concentration but discards the actual temporal frequency content and much of the spatial layout. The later results confirm that SVD alone is informative but not sufficient.

### 4.4 Combined FFT+SVD Features

The combined representation concatenates FFT and SVD features. The reason for combining them is that they describe different properties of the same event. FFT features describe temporal frequency content channel by channel, while SVD features describe the global low-rank structure of the channel-time matrix. If the two summaries capture complementary information, their combination should improve performance over either representation alone.

The combined vector has only 257 features, which is still much smaller than the 12,000-dimensional raw baseline. This makes it a compact and interpretable representation.

![Figure 9. Raw, FFT, and SVD views for two representative samples.](figures/figure_9_feature_extraction_example.png)

Figure 9 shows what feature extraction does to individual samples. The raw waterfall plot keeps the full channel-time signal after preprocessing. The FFT view compresses the same sample into frequency-band energy for each channel, which is the part of the representation that contributes most strongly to classification performance. The SVD view reduces the sample even further into a curve of normalized singular values, summarizing how concentrated the spatial-temporal energy is in a few dominant matrix components. This figure is useful because it makes clear that kNN is not comparing raw waterfall images directly in the best model; it is comparing compact FFT+SVD vectors derived from these transformations.

## 5. Classifiers and Experimental Design

The experiment uses two classical classifiers: k-nearest neighbor and Linear Discriminant Analysis. These models were chosen because they test different kinds of separability.

kNN is a local classifier. It works well when samples from the same class form neighborhoods in feature space. If FFT or FFT+SVD features are meaningful, then events of the same type should be close to one another under Euclidean distance after standardization. The experiment evaluates `k = 1, 3, 5, 7` to check whether performance depends on very local decisions or a slightly smoother neighborhood vote.

LDA is a linear classifier with a generative interpretation. It assumes that classes can be separated using linear decision boundaries after estimating class means and shared covariance structure. LDA is useful here because it asks a different question from kNN: are the extracted features linearly discriminative, or do they mainly help by creating local neighborhoods?

All feature matrices are standardized before classification using `StandardScaler`. This is necessary because FFT band powers, singular values, and raw signal values are on different scales. Without standardization, features with larger numerical ranges would dominate distance and covariance calculations.

Two evaluation settings are used. The full-data experiment trains on the complete training split and evaluates on the readable test split. The few-shot experiment simulates limited labeled data by sampling only `5, 10, 25, 50, 100` training examples per class. The test set is kept fixed, and each few-shot setting is repeated with five random seeds.

The metrics are accuracy and macro F1-score. Accuracy is intuitive, but macro F1 is more important for this project because it gives equal weight to every class. This is appropriate for event classification, where good performance on smaller or harder classes should not be hidden by high performance on easier classes.

## 6. Results

### 6.1 Full-Data Classification

The full-data results show a clear separation between the feature sets. FFT-based features are far stronger than the raw flattened baseline and the SVD-only representation.

| Feature set | Classifier | Accuracy | Macro F1 |
|---|---|---:|---:|
| Raw | kNN k=1 | 0.2945 | 0.1813 |
| Raw | LDA | 0.1619 | 0.1618 |
| FFT | kNN k=7 | 0.9533 | 0.9531 |
| FFT | LDA | 0.9212 | 0.9213 |
| SVD | kNN k=7 | 0.4985 | 0.4867 |
| SVD | LDA | 0.5034 | 0.4913 |
| FFT+SVD | kNN k=3 | **0.9617** | **0.9613** |
| FFT+SVD | LDA | 0.9397 | 0.9385 |

The raw baseline performs poorly even though it has the largest number of features. This is an important result rather than just a failed baseline. It shows that more dimensions do not automatically mean more useful information for a classical classifier. The raw vector contains the event signal, but the relevant structure is not organized in a way that kNN or LDA can easily exploit.

The SVD-only representation performs better than the raw baseline but is still far below FFT. This suggests that low-rank structure exists, but the singular-value spectrum alone is too coarse. It compresses each event into only 17 values and loses detailed temporal patterns.

FFT features perform very well, with the best FFT-only kNN model reaching macro F1-score `0.9531`. This strongly supports the idea that temporal frequency content is highly discriminative for the dataset. Adding SVD features improves the best result slightly to macro F1-score `0.9613`, which indicates that SVD contributes complementary information but is not the main driver of performance.

![Figure 4. Full-data classification results.](figures/figure_4_full_results.png)

Figure 4 summarizes the full-data comparison visually. The gap between raw and FFT-based features is large, while the gap between FFT and FFT+SVD is smaller but consistent with the idea that the combined representation is the strongest classical feature set.

### 6.2 Few-Shot Classification

The few-shot experiment is important because it connects the project to the motivation behind representation learning. A good representation should not only work when many labels are available; it should also make classes separable when labeled examples are scarce.

For the few-shot table and plot, the best classifier for each feature set was selected based on mean macro F1 across the few-shot runs. This keeps the comparison focused on representations rather than forcing every representation to use the same classifier.

| Feature set | Best classifier | 5-shot F1 | 10-shot F1 | 25-shot F1 | 50-shot F1 | 100-shot F1 |
|---|---|---:|---:|---:|---:|---:|
| Raw | LDA | 0.1900 | 0.2057 | 0.2027 | 0.2112 | 0.2075 |
| FFT | kNN k=1 | 0.5541 | 0.6777 | 0.7776 | 0.8058 | 0.8575 |
| SVD | LDA | 0.3050 | 0.3901 | 0.4252 | 0.4608 | 0.4796 |
| FFT+SVD | kNN k=1 | **0.5729** | **0.7031** | **0.7915** | **0.8269** | **0.8757** |

![Figure 5. Few-shot macro F1-score.](figures/figure_5_fewshot.png)

Figure 5 shows a clear few-shot trend. The raw representation remains weak even as more labels are added. SVD improves gradually, but it remains limited. FFT and FFT+SVD start at much higher macro F1 with only five examples per class and improve steadily as the training set grows.

The difference between FFT and FFT+SVD is modest but consistent. At 5 shots, FFT+SVD reaches `0.5729` macro F1 compared with `0.5541` for FFT. At 100 shots, FFT+SVD reaches `0.8757` compared with `0.8575` for FFT. This supports the interpretation that SVD provides a small additional structural signal, while FFT provides the core discriminative power.

### 6.3 Feature-Space Visualization

The classification results give numerical evidence, but it is also useful to inspect the feature space visually. Figure 7 projects the standardized FFT+SVD test features into two dimensions using PCA. PCA is not used by the classifier; it is only a visualization tool. The projection is fitted on training features and then applied to the test set.

![Figure 7. PCA projection of FFT+SVD test features.](figures/figure_7_feature_projection.png)

Figure 7 shows that the classes form partially separated regions. Shaking and watering are especially visible in distinct areas, while background, digging, knocking, and walking overlap more. This is exactly what should be expected from a 2D projection of a 257-dimensional representation: it cannot show all discriminative dimensions, but it can reveal whether the representation has meaningful global structure. The visible overlap also explains why the model is not perfect, even though its overall macro F1 is high.

### 6.4 Confusion Matrix and Per-Class Behavior

The best model is FFT+SVD with kNN (`k = 3`). The confusion matrix shows where the remaining errors occur.

![Figure 6. Confusion matrix for the best full-data model.](figures/figure_6_confusion_matrix.png)

Figure 6 shows strong diagonal structure, meaning most samples are assigned to the correct class. The largest off-diagonal errors involve digging, knocking, and walking. This is plausible because these events can all contain impulsive or repeated vibration patterns. In contrast, shaking and watering are classified more cleanly, suggesting that their frequency and spatial-temporal signatures are more distinct in the FFT+SVD feature space.

![Figure 8. Per-class precision, recall, and F1-score for the best full-data model.](figures/figure_8_per_class_metrics.png)

Figure 8 expresses the same behavior through precision, recall, and F1-score. The per-class scores are high overall, but they are not identical. This is useful for the report because macro F1 summarizes all classes into one number, while the per-class plot shows which classes are responsible for the remaining errors. In practical event monitoring, this distinction matters: confusing walking and knocking may have a different operational meaning than confusing watering and background noise.

## 7. Discussion

The main conclusion is that the classical representation matters much more than the classifier alone. The raw representation performs poorly with both kNN and LDA, even though it contains the most direct version of the signal. This indicates that the class structure is not easy to recover from flattened time-domain samples using simple distance or linear-decision methods.

FFT features change the problem. By summarizing temporal frequency energy in each channel, they remove unnecessary time alignment detail and emphasize patterns that are more stable within each class. This is likely why kNN works well: examples from the same class become close in a compact frequency-feature space. LDA also performs strongly on FFT features, which means the representation creates not only local neighborhoods but also reasonably separable class structure.

SVD features answer a different question. They ask whether the class can be described by the rank structure of the channel-time matrix. The answer is partly yes: SVD performs better than the raw baseline and the class-average singular-value curves differ. But SVD alone discards too much information. It does not know whether energy appears at low or high frequencies, nor does it preserve detailed event timing. This explains why SVD is useful as a complement but weak as a standalone representation.

The few-shot results are the most relevant for the thesis motivation. Representation learning is often motivated by limited labeled data. This project shows that even without learned representations, a carefully chosen classical representation can substantially improve few-shot classification. FFT+SVD with only 5 labeled samples per class reaches macro F1 above 0.57, while the raw representation stays near 0.19. This gives a meaningful baseline for future work: a learned DAS representation should be compared not only against raw inputs, but also against compact spectral and matrix-based features.

## 8. Limitations

This project should be interpreted as a classical baseline, not as a final DAS classification system. The train/test split is fixed, and the experiment does not perform extensive hyperparameter tuning. The FFT representation uses a fixed number of frequency bands, and the SVD representation uses only singular values and cumulative energy ratios. More detailed signal-processing features, wavelets, or robust PCA could be explored in future work.

The PCA projection is only a visualization. It is useful for understanding feature geometry, but it compresses a 257-dimensional feature space into two dimensions and therefore cannot show all separability used by kNN.

The dataset is also treated as a set of pre-segmented event samples. Real DAS deployment would require event detection, segmentation, calibration across fibers, and robustness to changing environments. Those issues are outside the scope of this course project.

Finally, one local test file was unreadable because it was zero bytes. The project skips that file and records it for reproducibility rather than attempting to reconstruct it.

## 9. Conclusion

This project demonstrates that simple classical data mining features can provide a strong baseline for Phi-OTDR/DAS event classification. The best full-data model, FFT+SVD with kNN (`k = 3`), reached accuracy `0.9617` and macro F1-score `0.9613`. In the few-shot setting, FFT+SVD remained the strongest representation, showing that compact frequency and low-rank summaries are useful when labels are limited.

The most important lesson is not simply that FFT+SVD performed best. The broader lesson is that representation design is central to this problem. Raw flattened signals are high-dimensional but poorly organized for classical classifiers. FFT features transform the data into a compact space that captures event-specific vibration structure. SVD adds a small amount of complementary information about spatial-temporal coherence.

For future thesis work on learned DAS representations, this baseline provides a clear comparison point. A deep representation such as DAS-MAE should be evaluated against strong classical features, not only against raw signals. If a learned model improves beyond FFT+SVD, the improvement can be interpreted as evidence that it captures structure beyond simple frequency-band energy and low-rank summaries.

## References

Cao, X., Su, Y., Jin, Z., and Yu, K. (2023). An open dataset of Phi-OTDR events with two classification models as baselines. *Results in Optics*.

BJTUSensor Phi-OTDR dataset and code repository: https://github.com/BJTUSensor/Phi-OTDR_dataset_and_codes
