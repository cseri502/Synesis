using System.Numerics.Tensors;
using Synesis.Core.Optimizers;

namespace Synesis.Core.Layers;

/// <summary>
/// A single stage of a <see cref="Synesis.Core.Network.NeuralNetwork"/>.
/// </summary>
/// <remarks>
/// Layers are stateful: <see cref="Forward"/> caches whatever is needed for the following
/// <see cref="Backward"/> call, so the two must be called in pairs on the same batch.
/// </remarks>
public interface ILayer
{
    /// <summary>Computes the layer output for a batch.</summary>
    /// <param name="input">Input batch; the first dimension is the batch size.</param>
    /// <param name="isTraining">
    /// <see langword="true"/> during training; layers such as <see cref="DropoutLayer"/> behave differently at inference.
    /// </param>
    Tensor<float> Forward(Tensor<float> input, bool isTraining);

    /// <summary>
    /// Back-propagates the gradient through the layer, accumulating any parameter gradients internally.
    /// </summary>
    /// <param name="gradOutput">Gradient of the loss with respect to this layer's output (dL/dOutput).</param>
    /// <returns>Gradient of the loss with respect to this layer's input (dL/dInput).</returns>
    Tensor<float> Backward(Tensor<float> gradOutput);

    /// <summary>
    /// Applies the gradients computed by the last <see cref="Backward"/> call to the layer's parameters.
    /// Layers without trainable parameters implement this as a no-op.
    /// </summary>
    void UpdateParameters(IOptimizer optimizer);
}