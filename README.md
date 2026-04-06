# TensorFlow Two-Tower Recommender

An end-to-end recommendation engine built with **TensorFlow Recommenders (TFRS)** using the MovieLens 100k dataset.

## How to Run
1. **Install Dependencies:**
   `pip install -r requirements.txt`
2. **Train the Model:**
   Run the `data_preprocessing.ipynb` to clean data and `recommender_model.py` to train.
3. **Launch the Interface:**
   Run `python recommender_model.py` and enter a User ID (e.g., "42") when prompted.

## Project Structure
- `recommender_model.py`: Model architecture and ScaNN retrieval logic.
- `saved_model/`: Serialized weights for immediate deployment.
- `data_preprocessing.ipynb`: Data cleaning and vocabulary creation.