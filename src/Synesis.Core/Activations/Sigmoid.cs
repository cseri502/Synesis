using System.Numerics.Tensors;

namespace Synesis.Core.Activations;

/// <summary>
/// Logistic sigmoid: <c>σ(x) = 1 / (1 + e^(-x))</c>, with derivative <c>σ(x) · (1 - σ(x))</c>.
/// Typically used as the final activation for binary classification together with
/// <see cref="Synesis.Core.Losses.BinaryCrossEntropyLoss"/>.
/// </summary>
public sealed class Sigmoid : IActivationFunction
{
    public Tensor<float> Forward(Tensor<float> input) => Tensor.Sigmoid(input.AsReadOnlyTensorSpan());

    public Tensor<float> Derivative(Tensor<float> input)
    {
        var s = Tensor.Sigmoid(input.AsReadOnlyTensorSpan());
        var diff = Tensor.Subtract(1f, s.AsReadOnlyTensorSpan());
        
        return Tensor.Multiply(s.AsReadOnlyTensorSpan(), diff.AsReadOnlyTensorSpan());
    }
}