using System.Numerics.Tensors;

namespace Synesis.Core.Activations;

/// <summary>
/// Softmax, normalizing values into a probability distribution.
/// </summary>
/// <remarks>
/// Softmax is not element-wise, so its derivative is a Jacobian and cannot be expressed through
/// <see cref="IActivationFunction.Derivative"/>. Do not place it in an
/// <see cref="Synesis.Core.Layers.ActivationLayer"/> during training. Instead, train on raw logits with
/// <see cref="Synesis.Core.Losses.SoftmaxCrossEntropyLoss"/> (which applies softmax internally) and pass
/// this class as the <c>predictionActivation</c> of
/// <see cref="Synesis.Core.Network.NeuralNetwork"/> if probabilities are needed at inference time.
/// </remarks>
public sealed class Softmax : IActivationFunction
{
    public Tensor<float> Forward(Tensor<float> input) => Tensor.SoftMax<float>(input.AsReadOnlyTensorSpan());

    /// <exception cref="NotSupportedException">Always thrown; see the remarks on <see cref="Softmax"/>.</exception>
    public Tensor<float> Derivative(Tensor<float> input)
    {
        throw new NotSupportedException();
    }
}