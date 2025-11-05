# Sentiment Analysis using Neural Networks (NN, SimpleRNN, LSTM, GRU)

This project explores sentiment analysis on the IMDb movie review dataset using various neural network architectures, including a simple Neural Network (NN), a Simple Recurrent Neural Network (RNN), Long Short-Term Memory (LSTM), and Gated Recurrent Unit (GRU).

## Dataset

The project utilizes the **IMDb Dataset of 50k Movie Reviews**, which is a popular benchmark dataset for binary sentiment classification.

*   **Content**: It contains 50,000 movie reviews.
*   **Structure**: The dataset is split into 25,000 reviews for training and 25,000 for testing.
*   **Labels**: Each review is labeled as either "positive" or "negative".

The dataset can be downloaded from Kaggle: [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

---

## Methodology

### 1. Data Preprocessing

Before feeding the text data into the models, several preprocessing steps were performed to clean and prepare the reviews:
*   **Lowercasing**: All text was converted to lowercase.
*   **HTML Tag Removal**: HTML tags (like `<br />`) were removed from the review text.
*   **Punctuation and Number Removal**: All characters that are not alphabetic were removed.
*   **Stopword Removal**: Common English stopwords (e.g., "the", "a", "an") were removed as they do not contribute much to the sentiment.
*   **Tokenization**: The cleaned text was tokenized, meaning each review was split into a sequence of individual words.
*   **Padding**: All sequences were padded to a fixed length of 100 to ensure uniform input size for the models.

### 2. Word Embeddings

To represent words numerically, this project uses **GloVe (Global Vectors for Word Representation)**, a pre-trained word embedding model.
*   The 100-dimensional GloVe embeddings (`glove.6B.100d.txt`) were loaded.
*   An embedding matrix was created, which maps each word in our vocabulary to its corresponding 100-dimensional vector from GloVe. This matrix is used as the weights for the embedding layer in our neural network models.
*   The embedding layer is set to be non-trainable to leverage the pre-trained knowledge.

### 3. Model Architectures

Four different neural network models were built and compared for the sentiment analysis task.

#### a) Simple Neural Network (Baseline)

As a baseline, a simple feedforward neural network was created. This model does not consider the sequential nature of the text.
*   **Architecture**:
    1.  **Embedding Layer**: Converts the input sequences of word indices into dense vectors using the pre-trained GloVe embeddings.
    2.  **Flatten Layer**: Flattens the 3D output from the embedding layer into a 2D tensor.
    3.  **Dense Layer**: A single output neuron with a sigmoid activation function to predict the sentiment probability (positive or negative).

#### b) Recurrent Neural Networks (RNNs)

Recurrent Neural Networks (RNNs) are designed to work with sequential data. They maintain an internal "memory" or hidden state that captures information about previous elements in the sequence, making them suitable for natural language processing tasks.

<img src="https://tse2.mm.bing.net/th/id/OIP.GoGlfx61U95Mw7gaY7wOeQHaDr?rs=1&pid=ImgDetMain&o=7&rm=3" alt="Simple RNN" width="600"/>

##### **i. Simple RNN**

This is the most basic form of an RNN. The output at each timestep is a function of the current input and the hidden state from the previous timestep. While effective for short sequences, Simple RNNs suffer from the **vanishing gradient problem**, which makes it difficult for them to learn long-term dependencies in the data.
*   **Architecture**:
    1.  **Embedding Layer**
    2.  **SimpleRNN Layer**: A SimpleRNN layer with 128 units to process the sequence.
    3.  **Dense Layer**: A single output neuron with a sigmoid activation function.

##### **ii. Long Short-Term Memory (LSTM)**

LSTMs are an advanced type of RNN specifically designed to overcome the vanishing gradient problem and learn long-term dependencies. This is achieved through a more complex internal structure that includes "gates" to regulate the flow of information.


**Gates in an LSTM Cell:**
*   **Forget Gate (f<sub>t</sub>)**: Decides what information to discard from the cell state. It looks at the previous hidden state (h<sub>t-1</sub>) and the current input (x<sub>t</sub>) and outputs a number between 0 and 1 for each number in the cell state. A 1 means "completely keep this," while a 0 means "completely get rid of this."
*   **Input Gate (i<sub>t</sub>)**: Decides what new information to store in the cell state. It has two parts: a sigmoid layer that decides which values to update and a tanh layer that creates a vector of new candidate values that could be added to the state.
*   **Output Gate (o<sub>t</sub>)**: Decides what the next hidden state should be. It runs a sigmoid layer which decides what parts of the cell state to output, then puts the cell state through a tanh function and multiplies it by the output of the sigmoid gate.

*   **Architecture**:
    1.  **Embedding Layer**
    2.  **LSTM Layer**: An LSTM layer with 128 units.
    3.  **Dropout Layer**: A dropout layer with a rate of 0.2 to prevent overfitting.
    4.  **LSTM Layer**: A second LSTM layer with 100 units.
    5.  **Dense Layer**: A single output neuron with a sigmoid activation function.

##### **iii. Gated Recurrent Unit (GRU)**

GRUs are a newer and simpler variant of LSTMs. They also use gates to manage information flow but have a less complex architecture, making them computationally more efficient.

<img src="https://cdn-images-1.medium.com/max/1600/1*yBXV9o5q7L_CvY7quJt3WQ.png" alt="LSTM vs GRU Cell" width="600"/>

**Gates in a GRU Cell:**
*   **Update Gate (z<sub>t</sub>)**: This single gate serves the purpose of both the forget and input gates in an LSTM. It decides how much of the past information to keep and how much new information to let in.
*   **Reset Gate (r<sub>t</sub>)**: This gate determines how much of the past information to forget when computing the new state.

Because GRUs have fewer parameters than LSTMs, they often train faster while providing comparable performance.

*   **Architecture**:
    1.  **Embedding Layer**
    2.  **GRU Layer**: A GRU layer with 128 units.
    3.  **Dropout Layer**: A dropout layer with a rate of 0.2.
    4.  **GRU Layer**: A second GRU layer with 100 units.
    5.  **Dense Layer**: A single output neuron with a sigmoid activation function.

---

## Model Performance

The performance of each model was evaluated on the test set. The accuracy scores are summarized below.

| Model | Test Score (Loss) | Test Accuracy |
| :--- | :--- | :--- |
| **Simple Neural Network** | 0.5611 | **74.91%** |
| **Simple RNN** | 0.5766 | **70.39%** |
| **LSTM** | 0.3240 | **86.93%** |
| **GRU** | 0.3207 | **87.34%** |

### Analysis

*   The **Simple RNN** performed the worst, which is likely due to the vanishing gradient problem, making it difficult to capture long-range dependencies in the text.
*   The **Simple Neural Network** provided a decent baseline but was outperformed by the more advanced RNN architectures that can understand sequence.
*   **LSTM** and **GRU** models performed significantly better than the other two. This highlights their effectiveness in capturing the context and long-term dependencies within the movie reviews, which is crucial for sentiment analysis.
*   The **GRU** model achieved the highest accuracy, demonstrating that its simpler architecture can be just as, if not more, effective than LSTM for this particular task, with the added benefit of being computationally more efficient.

---

## How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/RAHULREDDYYSR/SentimentAnalysis_Using_NN-RNN.git
    ```
2.  **Install dependencies:**
    ```bash
    pip install pandas numpy tensorflow scikit-learn seaborn nltk matplotlib
    ```3.  **Download NLTK stopwords:**
    In a Python interpreter, run:
    ```python
    import nltk
    nltk.download('stopwords')
    ```
4.  **Download GloVe Embeddings:**
    *   Download the `glove.6B.100d.txt` file from the [GloVe website](https://nlp.stanford.edu/projects/glove/).
    *   Place it in the appropriate data directory as referenced in the notebook.
5.  **Download the Dataset:**
    *   Download the `IMDB_Dataset.csv` file from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
    *   Ensure the file path in the notebook points to the correct location of the dataset.
6.  **Run the Jupyter Notebook:**
    Launch Jupyter Notebook and open the `SentimentAnalysis_using_NN&RNN's.ipynb` file. Run the cells sequentially.

### Dependencies
*   pandas
*   numpy
*   re
*   nltk
*   tensorflow (keras)
*   scikit-learn
*   seaborn
*   matplotlib