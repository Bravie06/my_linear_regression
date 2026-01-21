# linear_regression_final.py
import numpy as np
import matplotlib.pyplot as plt

# ------------------------
# Linear hypothesis
# ------------------------
def h(X, theta):
    """
    Linear hypothesis: h_theta(X) = X · theta
    """
    X = np.asarray(X)
    theta = np.asarray(theta)
    if theta.ndim == 1:
        theta = theta.reshape(-1, 1)
    return X.dot(theta)

# ------------------------
# Mean Squared Error
# ------------------------
def mean_squared_error(y_pred, y_label):
    y_pred = np.asarray(y_pred).reshape(-1)
    y_label = np.asarray(y_label).reshape(-1)
    if y_pred.shape != y_label.shape:
        raise ValueError("Shapes must match for MSE calculation.")
    m = y_label.shape[0]
    return float(np.sum((y_pred - y_label) ** 2) / m)

# ------------------------
# Bias column
# ------------------------
def bias_column(X):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    m = X.shape[0]
    ones = np.ones((m, 1))
    return np.hstack([ones, X])

# ------------------------
# Least Squares Regression
# ------------------------
class LeastSquaresRegression:
    def __init__(self):
        self.theta_ = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)
        # stable closed-form solution using pseudo-inverse
        self.theta_ = np.linalg.pinv(X.T.dot(X)).dot(X.T).dot(y)
        return self

    def predict(self, X):
        if self.theta_ is None:
            raise ValueError("Model not fitted")
        return h(X, self.theta_)

# ------------------------
# Gradient Descent Optimizer
# ------------------------
class GradientDescentOptimizer:
    def __init__(self, f, fprime, start, learning_rate=0.1):
        self.f_ = f
        self.fprime_ = fprime
        # CORRECTION: Convertir start en array numpy 1D de float64
        start_array = np.asarray(start, dtype=np.float64)
        if start_array.ndim == 0:
            start_array = start_array.reshape(1)
        elif start_array.ndim > 1:
            start_array = start_array.flatten()
        # S'assurer que c'est bien un array 1D continu
        self.current_ = np.array(start_array, dtype=np.float64, copy=True).flatten()
        self.learning_rate_ = float(learning_rate)
        self.history_ = []
        self.history_.append(self.current_.copy())

    def _numeric_grad(self, x, eps=1e-6):
        x = np.asarray(x, dtype=np.float64).flatten()
        n = x.size
        grad = np.zeros(n, dtype=np.float64)
        for i in range(n):
            e = np.zeros(n, dtype=np.float64)
            e[i] = eps
            grad[i] = (self.f_(x + e) - self.f_(x - e)) / (2 * eps)
        return grad

    def _try_analytic_grad(self):
        try:
            grad_result = self.fprime_(self.current_)
            # CORRECTION: Gérer différents types de retour
            if grad_result is None:
                return None
            g = np.asarray(grad_result, dtype=np.float64)
            if g.ndim == 0:
                g = g.reshape(1)
            g = g.flatten()
            if g.size == self.current_.size and np.all(np.isfinite(g)):
                return g
        except Exception:
            pass
        return None

    def step(self):
        grad = self._try_analytic_grad()
        if grad is None:
            grad = self._numeric_grad(self.current_)
        # CORRECTION: S'assurer que le gradient a la même forme et type
        grad = np.asarray(grad, dtype=np.float64)
        if grad.ndim > 1:
            grad = grad.flatten()
        # Vérifier que les dimensions correspondent
        if grad.shape != self.current_.shape:
            raise ValueError(f"Gradient shape {grad.shape} doesn't match current shape {self.current_.shape}")
        # CORRECTION: Créer explicitement un nouveau array continu
        new_value = self.current_ - self.learning_rate_ * grad
        self.current_ = np.array(new_value, dtype=np.float64, copy=True).flatten()
        self.history_.append(self.current_.copy())

    def optimize(self, iterations=100):
        for _ in range(iterations):
            self.step()
        return self.current_.copy()

    def getCurrentValue(self):
        return self.current_.copy()

    def print_result(self):
        print("Best theta found is " + str(self.current_))
        print("Value of f at this theta: f(theta) = " + str(self.f_(self.current_)))
        print("Value of f prime at this theta: f'(theta) = " + str(self.fprime_(self.current_)))