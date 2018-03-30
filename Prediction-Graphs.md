## Prediction Graphs
TensorRec allows you to define the algorithm that will be used to compute recommendation scores from a pair of latent representations of your users and items.  
You can define a custom prediction function yourself, or you can use a pre-made prediction function that comes with TensorRec in [tensorrec.prediction_graphs](tensorrec/prediction_graphs.py). 

#### DotProductPredictionGraph
This prediction function calculates the prediction as the dot product between the user and item representations.  
`Prediction = user_repr * item_repr`

#### CosineSimilarityPredictionGraph
This prediction function calculates the prediction as the cosine between the user and item representations.  
`Prediction = cos(user_repr, item_repr)`

#### EuclidianSimilarityPredictionGraph
This prediction function calculates the prediction as the negative euclidian distance between the user and item representations.  
`Prediction = -1 * sqrt(sum((user_repr - item_repr)^2))`
