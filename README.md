# Sentiment Analysis of IMDb Movie Reviews using Neural Networks and LSTMs

This project performs sentiment analysis on the IMDb movie review dataset. It explores two different neural network architectures: a simple feed-forward neural network and a Long Short-Term Memory (LSTM) recurrent neural network. The goal is to classify movie reviews as either positive or negative.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Implementation](#implementation)
- [Results](#results)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)

## Project Overview

This notebook walks through the process of building and training deep learning models for sentiment analysis. The key steps include:

*   **Data Loading and Exploration**: The IMDb dataset of 50,000 movie reviews is loaded and its structure is examined.
*   **Data Preprocessing**: The raw text data is cleaned by removing HTML tags, punctuation, and stopwords.
*   **Word Embeddings**: Pre-trained GloVe word embeddings are used to represent words as dense vectors, which are then used to create an embedding matrix for the model.
*   **Model Building**: Two models are constructed:
    *   A simple neural network with an embedding layer, a flatten layer, and a dense output layer.
    *   An LSTM-based recurrent neural network with an embedding layer, an LSTM layer, and a dense output layer.
*   **Model Training and Evaluation**: Both models are trained on the preprocessed data and their performance is evaluated on a test set.

## Dataset

The project utilizes the "IMDB Dataset of 50k Movie Reviews" which is available on Kaggle. This dataset contains 50,000 movie reviews evenly split into 25,000 positive and 25,000 negative reviews.

You can download the dataset from [here](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

## Implementation

The sentiment analysis pipeline is implemented in a Jupyter Notebook (`SentimentAnalysis_using_NN_LSTN.ipynb`). The notebook is structured as follows:

1.  **Importing Libraries**: Essential libraries such as pandas, numpy, re, nltk, tensorflow, and scikit-learn are imported.
2.  **Loading the Dataset**: The IMDb dataset is loaded from a CSV file.
3.  **Data Preprocessing**:
    *   HTML tags are removed using regular expressions.
    *   Punctuation and numbers are removed.
    *   Single characters and multiple spaces are eliminated.
    *   Stopwords are removed.
4.  **Preparing the Embedding Layer**:
    *   The text data is tokenized and converted into sequences of integers.
    *   The sequences are padded to a fixed length.
    *   A 100-dimensional GloVe embedding matrix is created for the words in the vocabulary.
5.  **Model Training**:
    *   **Simple Neural Network**: A sequential model is built, compiled, and trained.
    *   **Recurrent Neural Network (LSTM)**: A sequential model with an LSTM layer is built, compiled, and trained.
6.  **Model Evaluation**: The accuracy and loss of both models are plotted over epochs.


## Results

The performance of the two models on the test set is as follows:

| Model | Test Score (Loss) | Test Accuracy |
| :--- | :--- | :--- |
| Simple Neural Network | 0.568 | 74.44% |
| LSTM | 0.315 | 86.40% |

As expected, the LSTM model, which can capture sequential information in the text, outperforms the simple neural network.

## Getting Started

To run this project, you need to have Python and the necessary libraries installed.

### Prerequisites

*   Python 3.x
*   Jupyter Notebook or JupyterLab

### Installation

1.  Clone this repository:
    ```bash
    git clone https://github.com/your-username/your-repository-name.git
    ```
2.  Install the required libraries. You will need to make sure you have `scikit-learn` installed as it was missing in the initial setup.
    ```bash
    pip install pandas numpy nltk tensorflow scikit-learn seaborn matplotlib
    ```
3.  Download the NLTK stopwords:
    ```python
    import nltk
    nltk.download('stopwords')
    ```
4.  Download the GloVe pre-trained word embeddings (`glove.6B.100d.txt`) from the [Stanford NLP website](https://nlp.stanford.edu/projects/glove/). Place the file in the same directory as the notebook.

## Usage

1.  Open the Jupyter Notebook:
    ```bash
    jupyter notebook SentimentAnalysis_using_NN_LSTN.ipynb
    ```2.  Ensure that the dataset file (`IMDB_Dataset.csv`) and the GloVe embeddings file (`glove.6B.100d.txt`) are in the same directory.
3.  Run the cells in the notebook sequentially to see the data preprocessing, model training, and evaluation.
4.  The notebook also includes a section for making predictions on a sample of unseen IMDb reviews.

## Contributing

Contributions are welcome! If you have any suggestions for improvements or find any issues, please feel free to open an issue or submit a pull request.