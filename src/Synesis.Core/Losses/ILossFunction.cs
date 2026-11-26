using System.Numerics.Tensors;

namespace Synesis.Core.Losses;

/// <summary>
/// A loss (objective) function that scores predictions against targets and provides the gradient
/// used to start back-propagation.
/// </summary>
public interface ILossFunction
{
    /// <summary>Computes the scalar loss, averaged over the batch.</summary>
    /// <param name="predictions">The network output for the batch.</param>
    /// <param name="targets">The expected values, with the same shape as <paramref name="predictions"/>.</param>
    float Compute(Tensor<float> predictions, Tensor<float> targets);

    /// <summary>
    /// Computes the gradient of <see cref="Compute"/> with respect to <paramref name="predictions"/>.
    /// </summary>
    /// <returns>A tensor with the same shape as <paramref name="predictions"/>.</returns>
    Tensor<float> Gradient(Tensor<float> predictions, Tensor<float> targets);
}