import tensorflow as tf
import tensorflow_recommenders as tfrs
import numpy as np

# --- 1. Model Definition ---
class MovieRecommenderModel(tfrs.Model):
    def __init__(self, user_model, movie_model):
        super().__init__()
        self.movie_model = movie_model
        self.user_model = user_model
        
        # Retrieval Task: FactorizedTopK measures how well our model 
        # picks the 'true' movie out of all possible candidates.
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=movies.batch(128).map(self.movie_model)
            )
        )

    def compute_loss(self, features, training=False):
        user_embeddings = self.user_model(features["user_id"])
        movie_embeddings = self.movie_model(features["movie_title"])
        return self.task(user_embeddings, movie_embeddings)

# --- 2. Interactive Interface ---
def run_interactive_prompt(index_model):
    print("\n--- AI Movie Recommendation Agent ---")
    while True:
        user_id = input("Enter User ID (or 'quit' to exit): ")
        if user_id.lower() == 'quit': break
        
        # Query the ScaNN index for the top 5 results
        scores, titles = index_model(tf.constant([user_id]))
        
        print(f"\nTop 5 Recommendations for User {user_id}:")
        for i, title in enumerate(titles[0, :5]):
            print(f"{i+1}. {title.numpy().decode('utf-8')}")
        print("-" * 30)

# Note: In the full script, we would include training loops and 
# the ScaNN indexing logic here.