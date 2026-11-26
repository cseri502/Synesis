namespace Synesis.Core.Initializers;

/// <summary>
/// Xavier (Glorot) uniform initialization: samples from
/// <c>U(-a, a)</c> where <c>a = √(6 / (fanIn + fanOut))</c>.
/// Well suited to symmetric activations such as tanh and sigmoid.
/// </summary>
public sealed class XavierInitializer : IWeightInitializer
{
    public void Initialize(Span<float> weights, int fanIn, int fanOut, Random random)
    {
        float x = MathF.Sqrt(6f / (fanIn + fanOut));

        for (int i = 0; i < weights.Length; i++)
            weights[i] = (float)(random.NextDouble() * 2.0 - 1) * x;
    }
}