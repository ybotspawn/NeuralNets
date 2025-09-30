import numpy as np

# ============================================================================
# ACTIVATION FUNCTIONS AND THEIR DERIVATIVES
# ============================================================================

def sigmoid(z):
    """
    Sigmoid activation function: σ(z) = 1 / (1 + e^(-z))
    
    Maps any real number to (0, 1), useful for binary classification.
    """
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    """
    Derivative of sigmoid: σ'(z) = σ(z) * (1 - σ(z))
    
    This is used during backpropagation.
    Key insight: The derivative can be computed from the sigmoid output itself!
    """
    sig = sigmoid(z)
    return sig * (1 - sig)

# ============================================================================
# LOSS FUNCTIONS AND THEIR DERIVATIVES
# ============================================================================

def binary_cross_entropy(y_pred, y_true):
    """
    Binary Cross Entropy Loss: L = -[y*log(ŷ) + (1-y)*log(1-ŷ)]
    
    where:
    - y is the true label (0 or 1)
    - ŷ (y_pred) is the predicted probability
    
    This measures how far predictions are from true labels.
    Small epsilon added for numerical stability (avoid log(0)).
    """
    epsilon = 1e-15  # Prevent log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def bce_derivative(y_pred, y_true):
    """
    Derivative of BCE with respect to predictions: dL/dŷ = (ŷ - y) / (ŷ(1-ŷ))
    
    However, when combined with sigmoid, we get a simpler form (shown in backprop).
    """
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return (y_pred - y_true) / (y_pred * (1 - y_pred)) / len(y_true)

# ============================================================================
# SIMPLE NEURAL NETWORK WITH BACKPROPAGATION
# ============================================================================

class SimpleNeuralNet:
    """
    A simple 2-layer neural network for binary classification.
    
    Architecture: Input -> Hidden Layer (sigmoid) -> Output Layer (sigmoid) -> BCE Loss
    
    This implements the FULL backpropagation math manually.
    """
    
    def __init__(self, input_size, hidden_size, output_size=1, learning_rate=0.1):
        """Initialize weights randomly using Xavier initialization."""
        self.lr = learning_rate
        
        # Weights and biases for hidden layer
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, hidden_size))
        
        # Weights and biases for output layer
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2. / hidden_size)
        self.b2 = np.zeros((1, output_size))
        
        # Cache for backpropagation
        self.cache = {}
    
    def forward(self, X):
        """
        Forward pass through the network.
        
        Mathematical flow:
        1. z1 = X @ W1 + b1                    (linear transformation)
        2. a1 = sigmoid(z1)                    (activation)
        3. z2 = a1 @ W2 + b2                   (linear transformation)
        4. a2 = sigmoid(z2)                    (activation, final prediction)
        
        We cache intermediate values for backpropagation.
        """
        # Hidden layer
        z1 = X @ self.W1 + self.b1             # Shape: (batch_size, hidden_size)
        a1 = sigmoid(z1)                        # Activation
        
        # Output layer
        z2 = a1 @ self.W2 + self.b2            # Shape: (batch_size, output_size)
        a2 = sigmoid(z2)                        # Final prediction
        
        # Cache for backpropagation
        self.cache = {'X': X, 'z1': z1, 'a1': a1, 'z2': z2, 'a2': a2}
        
        return a2
    
    def backward(self, y_true):
        """
        Backward pass (backpropagation) to compute gradients.
        
        THE MATH:
        ---------
        We need to compute gradients of the loss L with respect to all parameters.
        Using the chain rule, we work backwards through the network.
        
        Key insight: When BCE is combined with sigmoid output, the derivative
        simplifies beautifully to: dL/dz2 = a2 - y_true
        
        This is one of the reasons sigmoid + BCE is popular!
        
        Full chain rule breakdown:
        1. dL/dz2 = dL/da2 * da2/dz2 = (a2 - y) (simplified form)
        2. dL/dW2 = a1.T @ dL/dz2
        3. dL/db2 = sum(dL/dz2)
        4. dL/da1 = dL/dz2 @ W2.T (gradient flows back)
        5. dL/dz1 = dL/da1 * da1/dz1 = dL/da1 * sigmoid'(z1)
        6. dL/dW1 = X.T @ dL/dz1
        7. dL/db1 = sum(dL/dz1)
        """
        X = self.cache['X']
        a1 = self.cache['a1']
        z1 = self.cache['z1']
        a2 = self.cache['a2']
        
        m = X.shape[0]  # batch size
        
        # Output layer gradients
        # dL/dz2 = a2 - y (this is the derivative of BCE w.r.t. sigmoid output)
        dz2 = (a2 - y_true) / m                           # Shape: (batch_size, output_size)
        dW2 = a1.T @ dz2                                   # Shape: (hidden_size, output_size)
        db2 = np.sum(dz2, axis=0, keepdims=True)          # Shape: (1, output_size)
        
        # Hidden layer gradients
        # Gradient flows back through W2
        da1 = dz2 @ self.W2.T                              # Shape: (batch_size, hidden_size)
        # Then through sigmoid activation
        dz1 = da1 * sigmoid_derivative(z1)                # Shape: (batch_size, hidden_size)
        dW1 = X.T @ dz1                                    # Shape: (input_size, hidden_size)
        db1 = np.sum(dz1, axis=0, keepdims=True)          # Shape: (1, hidden_size)
        
        # Store gradients
        self.gradients = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2
        }
        
        return self.gradients
    
    def update_parameters(self):
        """
        Gradient descent: θ_new = θ_old - learning_rate * gradient
        """
        self.W1 -= self.lr * self.gradients['dW1']
        self.b1 -= self.lr * self.gradients['db1']
        self.W2 -= self.lr * self.gradients['dW2']
        self.b2 -= self.lr * self.gradients['db2']
    
    def train_step(self, X, y):
        """One complete training iteration: forward -> loss -> backward -> update."""
        # Forward pass
        predictions = self.forward(X)
        
        # Compute loss
        loss = binary_cross_entropy(predictions, y)
        
        # Backward pass
        self.backward(y)
        
        # Update weights
        self.update_parameters()
        
        return loss, predictions


# ============================================================================
# EXAMPLE USAGE AND DEMONSTRATION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("NEURAL NETWORK MATH DEMONSTRATION")
    print("=" * 70)
    
    # Create simple XOR-like dataset (not linearly separable)
    np.random.seed(42)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])  # XOR pattern
    
    print("\nDataset:")
    print("X:", X)
    print("y:", y.T)
    
    # Create network
    net = SimpleNeuralNet(input_size=2, hidden_size=4, learning_rate=0.5)
    
    print("\n" + "=" * 70)
    print("TRAINING NETWORK")
    print("=" * 70)
    
    # Train for several epochs
    epochs = 5000
    for epoch in range(epochs):
        loss, predictions = net.train_step(X, y)
        
        if epoch % 1000 == 0:
            print(f"\nEpoch {epoch}:")
            print(f"  Loss: {loss:.6f}")
            print(f"  Predictions: {predictions.T}")
            print(f"  True values: {y.T}")
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    
    final_predictions = net.forward(X)
    final_loss = binary_cross_entropy(final_predictions, y)
    
    print(f"\nFinal Loss: {final_loss:.6f}")
    print("\nPredictions vs True Values:")
    for i in range(len(X)):
        print(f"  Input: {X[i]} -> Predicted: {final_predictions[i][0]:.4f}, True: {y[i][0]}")
    
    print("\n" + "=" * 70)
    print("DETAILED BACKPROPAGATION EXAMPLE")
    print("=" * 70)
    
    # Show one detailed backprop pass
    print("\nForward pass cache:")
    _ = net.forward(X[[0]])  # Just first example
    for key, val in net.cache.items():
        if key != 'X':
            print(f"  {key}: {val}")
    
    print("\nBackward pass gradients:")
    grads = net.backward(y[[0]])
    for key, val in grads.items():
        print(f"  {key} shape: {val.shape}")
        print(f"  {key}:\n{val}\n")
