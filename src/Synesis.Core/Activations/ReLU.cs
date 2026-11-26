using System.Numerics.Tensors;

namespace Synesis.Core.Activations;

/// <summary>
/// Rectified Linear Unit: <c>f(x) = max(0, x)</c>.
/// The derivative at exactly <c>x = 0</c> is taken to be 0.
/// </summary>
public sealed class ReLU : IActivationFunction
{
    public Tensor<float> Forward(Tensor<float> input)
        => Tensor.Max<float>(input.AsReadOnlyTensorSpan(), 0f);

    public Tensor<float> Derivative(Tensor<float> input)
    {
        var flat = new float[input.Lengths.ToArray().Aggregate(1, (a, b) => a * (int)b)];
        input.FlattenTo(flat);

        for (var i = 0; i < flat.Length; i++)
            flat[i] = flat[i] > 0f ? 1f : 0f;

        return Tensor.Create(flat, input.Lengths);
    }
}