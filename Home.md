## What is TensorRec?
TensorRec is a Python recommendation system that allows you to quickly develop recommendation algorithms and customize them using TensorFlow.

TensorRec lets you to customize your recommendation system's [representation functions](https://github.com/jfkirk/tensorrec/wiki/Representation-Graphs), [prediction function](https://github.com/jfkirk/tensorrec/wiki/Prediction-Graphs), and [loss function](https://github.com/jfkirk/tensorrec/wiki/Loss-Graphs) while TensorRec handles the data manipulation, scoring, and ranking to generate recommendations.

A TensorRec system consumes [three pieces of data](https://github.com/jfkirk/tensorrec/wiki/Input-Data): `user_features`, `item_features`, and `interactions`. It uses this data to learn to make and rank recommendations.

For more information, and for an outline of this project, please read [this blog post](https://medium.com/@jameskirk1/tensorrec-a-recommendation-engine-framework-in-tensorflow-d85e4f0874e8).

![TensorRec System Diagram](https://raw.githubusercontent.com/jfkirk/tensorrec/2b115973881a1ac6d5415a033493bca0ebf19ae8/examples/system_diagram.png)

## Quick Start
TensorRec can be installed via pip:
```pip install tensorrec```

### Example: Basic usage
```python
import numpy as np
import tensorrec

# Build the model with default parameters
model = tensorrec.TensorRec()

# Generate some dummy data
interactions, user_features, item_features = tensorrec.util.generate_dummy_data(
    num_users=100,
    num_items=150,
    interaction_density=.05
)

# Fit the model for 5 epochs
model.fit(interactions, user_features, item_features, epochs=5, verbose=True)

# Predict scores for all users and all items
predictions = model.predict(user_features=user_features,
                            item_features=item_features)

# Calculate and print the recall at 10
r_at_k = tensorrec.eval.recall_at_k(model, interactions,
                                    k=10,
                                    user_features=user_features,
                                    item_features=item_features)
print(np.mean(r_at_k))
```