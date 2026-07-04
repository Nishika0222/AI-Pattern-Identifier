"""
AI-Powered Pattern Identifier
Author: Nishika
Description: An experimental neural model script designed to process abstract 
             spatial data matrices and evaluate deep classification accuracy parameters.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

class SpatialPatternIdentifier:
    def __init__(self, matrix_size=(8, 8), hidden_nodes=16):
        """
        Initializes the spatial matrix parameters and basic network layers.
        """
        self.matrix_height, self.matrix_width = matrix_size
        self.input_dim = self.matrix_height * self.matrix_width
        self.hidden_nodes = hidden_nodes
        
        # Initializing weights and biases with controlled random noise
        np.random.seed(42)
        self.weights_input_hidden = np.random.randn(self.input_dim, self.hidden_nodes) * 0.01
        self.weights_hidden_output = np.random.randn(self.hidden_nodes, 1) * 0.01
        self.bias_hidden = np.zeros((1, self.hidden_nodes))
        self.bias_output = np.zeros((1, 1))
        
        print(f"[INFO] Initialized AI Pattern Identifier. Processing grid size: {matrix_size}")

    def _sigmoid(self, x):
        """Activation function to handle non-linear pattern complexities."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _sigmoid_derivative(self, x):
        """Calculates gradients for backpropagation learning adjustments."""
        return x * (1 - x)

    def generate_spatial_matrices(self, n_samples=300):
        """
        Generates synthetic spatial matrices representing abstract structures:
        Class 0: Sparse boundary-dominated matrix blocks
        Class 1: Highly concentrated localized center patterns
        """
        print(f"[INFO] Generating {n_samples} abstract spatial data matrices...")
        X = []
        y = []
        
        for _ in range(n_samples):
            # Base abstract background noise matrix
            matrix = np.random.uniform(0.0, 0.3, (self.matrix_height, self.matrix_width))
            
            # Randomly pick a structural classification label
            label = np.random.choice([0, 1])
            if label == 1:
                # Inject a concentrated center "hotspot" spatial signature
                matrix[2:6, 2:6] += np.random.uniform(0.5, 0.7)
            else:
                # Inject a scattered boundary spatial signature
                matrix[0, :] += np.random.uniform(0.4, 0.6)
                matrix[-1, :] += np.random.uniform(0.4, 0.6)
                
            X.append(matrix.flatten()) # Flatten 2D spatial layout to 1D vector
            y.append(label)
            
        return np.array(X), np.array(y).reshape(-1, 1)

    def train_network(self, X_train, y_train, epochs=100, learning_rate=0.05):
        """
        Executes structural classification updates over specified training epochs.
        """
        print(f"[INFO] Commencing model optimization cycles (Epochs: {epochs})...")
        
        for epoch in range(1, epochs + 1):
            # ---- Forward Propagation ----
            hidden_activation = np.dot(X_train, self.weights_input_hidden) + self.bias_hidden
            hidden_output = self._sigmoid(hidden_activation)
            
            final_activation = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
            predicted_output = self._sigmoid(final_activation)
            
            # ---- Backward Propagation (Error Calculations) ----
            output_error = y_train - predicted_output
            output_delta = output_error * self._sigmoid_derivative(predicted_output)
            
            hidden_error = output_delta.dot(self.weights_hidden_output.T)
            hidden_delta = hidden_error * self._sigmoid_derivative(hidden_output)
            
            # Updating structural weights and biases
            self.weights_hidden_output += hidden_output.T.dot(output_delta) * learning_rate
            self.weights_input_hidden += X_train.T.dot(hidden_delta) * learning_rate
            self.bias_output += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
            self.bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate
            
            # Log progress every 20 epochs
            if epoch == 1 or epoch % 20 == 0:
                loss = np.mean(np.square(output_error))
                predictions_binary = (predicted_output > 0.5).astype(int)
                accuracy = np.mean(predictions_binary == y_train)
                print(f"       -> Epoch {epoch:03d} | Current MSE Loss: {loss:.4f} | Training Accuracy: {accuracy * 100:.1f}%")

    def evaluate(self, X_test, y_test):
        """
        Validates classification metrics across hidden test distributions.
        """
        print("\n[INFO] Running evaluation sequence against isolated testing distributions...")
        
        hidden_layer = self._sigmoid(np.dot(X_test, self.weights_input_hidden) + self.bias_hidden)
        predictions = self._sigmoid(np.dot(hidden_layer, self.weights_hidden_output) + self.bias_output)
        predictions_binary = (predictions > 0.5).astype(int)
        
        final_accuracy = np.mean(predictions_binary == y_test)
        
        print("\n================ NEURAL CLASSIFICATION REPORT ================")
        print(f" Target Matrix Dimensionality : {self.matrix_height}x{self.matrix_width} Grid Structure")
        print(f" Neural Network Framework     : Single Hidden Layer ({self.hidden_nodes} Nodes)")
        print(f" Definitive Testing Accuracy  : {final_accuracy * 100:.2f}% Match Rate")
        print("==============================================================\n")

if __name__ == "__main__":
    # Instantiate neural structure class object
    ai_identifier = SpatialPatternIdentifier(matrix_size=(8,8), hidden_nodes=16)
    
    # Run structural synthesis data loop
    features, labels = ai_identifier.generate_spatial_matrices(n_samples=400)
    
    # Split into evaluation/training sets
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.25, random_state=42)
    
    # Train neural matrices
    ai_identifier.train_network(X_train, y_train, epochs=100, learning_rate=0.03)
    
    # Run evaluation matrix checks
    ai_identifier.evaluate(X_test, y_test)