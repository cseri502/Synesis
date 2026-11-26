namespace Synesis.Core.Initializers;

/// <summary>
/// He (Kaiming) normal initialization: samples from <c>N(0, 2 / fanIn)</c>.
/// Well suited to ReLU-like activations (ReLU, SiLU, GELU).
/// </summary>
public sealed class HeInitializer : IWeightInitializer
{
    public void Initialize(Span<float> weights, int fanIn, int fanOut, Random random)
    {
        float std = MathF.Sqrt(2f / fanIn);

        for (int i = 0; i < weights.Length; i++)
            weights[i] = SampleStandardGaussian(random) * std;
    }
    
    // Samples N(0, 1) using the Box–Muller transform.
    private static float SampleStandardGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble(); // (0,1]
        double u2 = random.NextDouble();
        
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }
}