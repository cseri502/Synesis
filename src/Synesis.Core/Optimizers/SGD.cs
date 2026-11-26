using System.Runtime.CompilerServices;

namespace Synesis.Core.Optimizers;

/// <summary>
/// Stochastic gradient descent with (classical) momentum:
/// <c>v = momentum · v + g</c>, <c>θ = θ - lr · v</c>.
/// Set <c>momentum</c> to 0 for plain SGD.
/// </summary>
public sealed class SGD : IOptimizer
{
    private readonly float _learningRate;
    private readonly float _momentum;
    
    private readonly ConditionalWeakTable<float[], float[]> _velocities = new();

    /// <param name="learningRate">Step size.</param>
    /// <param name="momentum">Velocity decay factor in <c>[0, 1)</c>.</param>
    public SGD(float learningRate = 0.01f, float momentum = 0.9f)
    {
        _learningRate = learningRate;
        _momentum = momentum;
    } 

    public void Update(float[] parameters, float[] gradients)
    {
        float[] velocity = _velocities.GetValue(parameters, key => new float[key.Length]);
        
        for (int i = 0; i < parameters.Length; i++)
        {
            velocity[i] = _momentum * velocity[i] + gradients[i];
            parameters[i] -= _learningRate * velocity[i];
        }
    }
}