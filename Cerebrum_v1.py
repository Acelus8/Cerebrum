
import numpy as np
import copy


# =========================
# Activations
# =========================

def leaky_relu(x):
    return np.where(x > 0, x, 0.01 * x)


def leaky_relu_derivative(x):
    return np.where(x > 0, 1.0, 0.01)


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


ACTIVATIONS = {
    "leaky_relu": (leaky_relu, leaky_relu_derivative),
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative)
}


# =========================
# Output modes
# =========================

OUTPUT_MODES = {
    "MSE": "linear",
    "CrossEntropy": "softmax"
}


# =========================
# Layer
# =========================

class Layer:
    def __init__(
        self,
        neurons,
        inputs,
        LR=0.003,
        RW=1,
        activation="leaky_relu",
        output_mode="MSE",
        optimizer="adam",
        L2=0.0001,
        CLIPPING=100
    ):
        self.learning_rate = LR
        self.L2 = L2
        self.clipping = CLIPPING

        self.activation_name = activation
        self.optimizer = optimizer
        self.output_mode = output_mode

        self.activation, self.activation_derivative = ACTIVATIONS[activation]

        self.matrix = (
            np.random.randn(neurons, inputs)
            * np.sqrt(2 / inputs)
            * RW
        )
        self.bias = np.zeros(neurons)

        # fForward cache
        self.z = np.zeros(neurons)
        self.neuron_activations = np.zeros(neurons)

        # gradients
        self.neuron_gradients = np.zeros(neurons)
        self.weight_gradients = np.zeros_like(self.matrix)
        self.bias_gradients = np.zeros_like(self.bias)

        #adam state
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0

        self.m_weights = np.zeros_like(self.matrix)
        self.v_weights = np.zeros_like(self.matrix)

        self.m_bias = np.zeros_like(self.bias)
        self.v_bias = np.zeros_like(self.bias)

    def calculate(self, inputs, End=False):
        self.z = self.matrix @ inputs + self.bias

        if End:
            if self.output_mode == "MSE":
                self.neuron_activations = self.z

            elif self.output_mode == "CrossEntropy":
                self.neuron_activations = softmax(self.z)

        else:
            self.neuron_activations = self.activation(self.z)

        return self.neuron_activations

    def learn(self):

        # L2
        dw = self.weight_gradients + 2 * self.L2 * self.matrix
        db = self.bias_gradients

        # clipping!
        dw = np.clip(dw, -self.clipping, self.clipping)
        db = np.clip(db, -self.clipping, self.clipping)

        if self.optimizer == "adam":

            self.t += 1

            self.m_weights = (
                self.beta1 * self.m_weights
                + (1 - self.beta1) * dw
            )

            self.v_weights = (
                self.beta2 * self.v_weights
                + (1 - self.beta2) * dw**2
            )

            self.m_bias = (
                self.beta1 * self.m_bias
                + (1 - self.beta1) * db
            )

            self.v_bias = (
                self.beta2 * self.v_bias
                + (1 - self.beta2) * db**2
            )

            #bias correction
            mw = self.m_weights / (1 - self.beta1**self.t)
            vw = self.v_weights / (1 - self.beta2**self.t)

            mb = self.m_bias / (1 - self.beta1**self.t)
            vb = self.v_bias / (1 - self.beta2**self.t)

            self.matrix -= self.learning_rate * (
                mw / (np.sqrt(vw) + self.epsilon)
            )

            self.bias -= self.learning_rate * (
                mb / (np.sqrt(vb) + self.epsilon)
            )

        elif self.optimizer == "sgd":

            self.matrix -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        else:
            raise ValueError("Unknown optimizer")

    def reset_optimizer(self):
        self.t = 0

        self.m_weights.fill(0)
        self.v_weights.fill(0)

        self.m_bias.fill(0)
        self.v_bias.fill(0)

    def mutate(self, chance=0.05, strength=0.1):

        mask = np.random.random(self.matrix.shape) < chance
        self.matrix += np.random.normal(
            0, strength, self.matrix.shape
        ) * mask

        mask = np.random.random(self.bias.shape) < chance
        self.bias += np.random.normal(
            0, strength, self.bias.shape
        ) * mask


# =========================
# AI
# =========================

class AI:
    def __init__(
        self,
        inputs,
        pattern=None,
        open=None,
        activation="leaky_relu",
        output_mode="MSE",
        optimizer="adam",
        LR=0.003,
        RW=1,
        L2=0.0001,
        CLIPPING=100
    ):

        if pattern is None:
            pattern = [3, 3, 3, 1]

        if activation not in ACTIVATIONS:
            raise ValueError("Unknown activation")

        if output_mode not in OUTPUT_MODES:
            raise ValueError("Unknown output mode")

        self.inputs = inputs
        self.pattern = pattern

        self.activation_name = activation
        self.output_mode = output_mode
        self.optimizer = optimizer

        self.score = 0
        self.prediction = None

        self.LR = LR
        self.RW = RW
        self.L2 = L2
        self.CLIPPING = CLIPPING

        self.layers = []

        for i, neurons in enumerate(pattern):

            if i == 0:
                layer_inputs = inputs
            else:
                layer_inputs = pattern[i - 1]

            self.layers.append(
                Layer(
                    neurons,
                    layer_inputs,
                    LR=LR,
                    RW=RW,
                    activation=activation,
                    output_mode=output_mode,
                    optimizer=optimizer,
                    L2=L2,
                    CLIPPING=CLIPPING
                )
            )

        if open:
            self.load(open)

    # forward pass
    def calculate(self, inputs):

        self.inputs = np.asarray(inputs)
        results = self.inputs

        for i, layer in enumerate(self.layers):
            End = i == len(self.layers) - 1
            results = layer.calculate(results, End)

        self.prediction = results
        return results

    #backpropagation
    def learn(self, inputs, information):

        prediction = self.calculate(inputs)
        information = np.asarray(information)

        # output gradient
        last = self.layers[-1]

        if self.output_mode == "MSE":
            delta = (
                2 * (prediction - information)
                / prediction.size
            )

        elif self.output_mode == "CrossEntropy":
            delta = prediction - information

        last.neuron_gradients = delta

        #hidden gradients
        for i in range(len(self.layers) - 2, -1, -1):

            layer = self.layers[i]
            next_layer = self.layers[i + 1]

            da = next_layer.matrix.T @ next_layer.neuron_gradients

            layer.neuron_gradients = (
                da * layer.activation_derivative(layer.z)
            )

        # Weight and bias gradients
        for i, layer in enumerate(self.layers):

            if i == 0:
                previous = self.inputs
            else:
                previous = self.layers[i - 1].neuron_activations

            layer.weight_gradients = np.outer(
                layer.neuron_gradients,
                previous
            )

            layer.bias_gradients = layer.neuron_gradients.copy()

        #update weights
        for layer in self.layers:
            layer.learn()

    def mutate(self, chance=0.05, strength=0.1):

        for layer in self.layers:
            layer.mutate(chance, strength)

    def save(self, name):

        arrays = {
            "pattern": np.array(self.pattern)
        }

        for i, layer in enumerate(self.layers):

            arrays[f"w{i}"] = layer.matrix
            arrays[f"b{i}"] = layer.bias

            arrays[f"m{i}"] = layer.m_weights
            arrays[f"v{i}"] = layer.v_weights

            arrays[f"mb{i}"] = layer.m_bias
            arrays[f"vb{i}"] = layer.v_bias

            arrays[f"t{i}"] = layer.t

        np.savez(name, **arrays)

    def load(self, name):

        data = np.load(name, allow_pickle=False)

        self.pattern = data["pattern"].tolist()
        self.layers = []

        for i, neurons in enumerate(self.pattern):

            if i == 0:
                layer_inputs = self.inputs
            else:
                layer_inputs = self.pattern[i - 1]

            layer = Layer(
                neurons,
                layer_inputs,
                LR=self.LR,
                RW=self.RW,
                activation=self.activation_name,
                output_mode=self.output_mode,
                optimizer=self.optimizer,
                L2=self.L2,
                CLIPPING=self.CLIPPING
            )

            layer.matrix = data[f"w{i}"].copy()
            layer.bias = data[f"b{i}"].copy()

            layer.m_weights = data[f"m{i}"].copy()
            layer.v_weights = data[f"v{i}"].copy()

            if f"mb{i}" in data:
                layer.m_bias = data[f"mb{i}"].copy()
                layer.v_bias = data[f"vb{i}"].copy()

            layer.t = int(data[f"t{i}"])

            self.layers.append(layer)

        data.close()


# =========================
# Evolution
# =========================

def shuffle(a, b):

    if a.pattern != b.pattern:
        raise ValueError("Different network architectures")

    c = copy.deepcopy(a)

    for i in range(len(c.layers)):

        #сrossover weights
        mask = np.random.random(a.layers[i].matrix.shape) < 0.5

        c.layers[i].matrix = np.where(
            mask,
            a.layers[i].matrix,
            b.layers[i].matrix
        )

        #сrossover biases
        mask = np.random.random(a.layers[i].bias.shape) < 0.5

        c.layers[i].bias = np.where(
            mask,
            a.layers[i].bias,
            b.layers[i].bias
        )

        # reset optimizer
        c.layers[i].reset_optimizer()

    return c


class Evolution:

    def __init__(self, number, *parameters):

        self.number = number
        self.ais = []

        for _ in range(number):
            ai = AI(*parameters)
            ai.mutate()
            self.ais.append(ai)

        self.best = []

    def rating(self, program):

        for ai in self.ais:
            ai.score = program(ai)

        self.best = sorted(
            self.ais,
            key=lambda ai: ai.score,
            reverse=True
        )[:2]

    def generation(self):

        self.ais = []

        for _ in range(self.number - 2):

            child = shuffle(self.best[0], self.best[1])
            child.mutate()

            self.ais.append(child)

        self.ais.append(self.best[0])
        self.ais.append(self.best[1])
