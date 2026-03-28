# Music Genre Classification with Deep Learning

A comparative study of six neural network architectures for classifying music genres using the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification). The project explores image-based (spectrogram) and audio-based (MFCC) approaches, along with synthetic data augmentation using WaveGAN.

## Architectures

| # | Architecture | Input | Key Features |
|---|---|---|---|
| 1 | Fully Connected Network | Spectrogram images | Baseline — flattened 180×180 images |
| 2 | CNN (Baseline) | Spectrogram images | Two convolutional blocks |
| 3 | CNN + Batch Normalization | Spectrogram images | BatchNorm after each conv layer, LR scheduling |
| 4 | CNN + RMSProp | Spectrogram images | Same as #3, comparing RMSProp vs Adam |
| 5 | LSTM | MFCC audio features | 2-layer LSTM on 40-dim MFCCs, early stopping |
| 6 | LSTM + GAN Augmentation | MFCC + synthetic noise | Data augmentation with WaveGAN-generated audio |

## Results

### Confusion Matrices (50 epochs)

<p float="left">
  <img src="confusion_matrix_net1.png" width="400" />
  <img src="confusion_matrix_net2.png" width="400" />
</p>
<p float="left">
  <img src="confusion_matrix_net3.png" width="400" />
  <img src="confusion_matrix_net4.png" width="400" />
</p>

### Confusion Matrices (100 epochs)

<p float="left">
  <img src="confusion_matrix_net1_100.png" width="400" />
  <img src="confusion_matrix_net2_100.png" width="400" />
</p>
<p float="left">
  <img src="confusion_matrix_net3_100.png" width="400" />
  <img src="confusion_matrix_net4_100.png" width="400" />
</p>

## Dataset

This project uses the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification), which contains:
- 1000 audio tracks (30 seconds each) across 10 genres
- Pre-generated spectrogram images (180×180)
- Genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock

Download the dataset and place it in a `Data/` directory:
```
Data/
├── images_original/    # spectrogram images by genre
└── genres_original/    # raw WAV files by genre
```

## Setup

```bash
pip install -r requirements.txt
```

Then open and run `run.ipynb` in Jupyter.

## Dependencies

- PyTorch (torch, torchvision, torchaudio)
- torchmetrics
- librosa
- scikit-learn
- matplotlib, seaborn
- TensorFlow (for WaveGAN synthetic audio generation)
- tqdm, numpy, Pillow
