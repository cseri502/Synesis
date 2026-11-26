namespace Synesis.Core.Optimizers;

/// <summary>
/// A gradient-based optimization algorithm that updates parameters in place.
/// </summary>
/// <remarks>
/// Implementations may keep per-parameter state (momentum, moment estimates, ...). That state is keyed
/// by the identity of the <c>parameters</c> array, so each layer must pass the same array instance on
/// every call. State is held weakly and is released together with the parameter array.
/// </remarks>
public interface IOptimizer
{
    /// <summary>Performs one optimization step, modifying <paramref name="parameters"/> in place.</summary>
    /// <param name="parameters">The parameter buffer to update.</param>
    /// <param name="gradients">The gradient of the loss for each parameter; same length as <paramref name="parameters"/>.</param>
    void Update(float[] parameters, float[] gradients);
}