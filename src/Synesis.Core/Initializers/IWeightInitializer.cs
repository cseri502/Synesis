namespace Synesis.Core.Initializers;

/// <summary>
/// Strategy for filling a layer's weight matrix with initial values.
/// </summary>
public interface IWeightInitializer
{
    /// <summary>Fills <paramref name="weights"/> in place with initial values.</summary>
    /// <param name="weights">The weight buffer to initialize.</param>
    /// <param name="fanIn">Number of inputs to the layer.</param>
    /// <param name="fanOut">Number of outputs of the layer.</param>
    /// <param name="random">Random source used to sample the values.</param>
    void Initialize(Span<float> weights, int fanIn, int fanOut, Random random);
}