using System.Numerics.Tensors;

namespace Synesis.Core.Activations;

/// <summary>
/// An element-wise activation function together with its derivative, used by
/// <see cref="Synesis.Core.Layers.ActivationLayer"/> during the forward and backward passes.
/// </summary>
public interface IActivationFunction
{
    /// <summary>Applies the activation <c>f(x)</c> to every element of <paramref name="input"/>.</summary>
    /// <param name="input">The pre-activation values.</param>
    /// <returns>A new tensor with the same shape as <paramref name="input"/>.</returns>
    Tensor<float> Forward(Tensor<float> input);

    /// <summary>
    /// Computes the element-wise derivative <c>f'(x)</c>, evaluated at the <b>pre-activation</b> values
    /// (i.e. the same tensor that was passed to <see cref="Forward"/>, not its output).
    /// </summary>
    /// <param name="input">The pre-activation values.</param>
    /// <returns>A new tensor with the same shape as <paramref name="input"/>.</returns>
    Tensor<float> Derivative(Tensor<float> input);
}