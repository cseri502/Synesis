using System.Runtime.CompilerServices;

namespace Synesis.Core.Optimizers;

/// <summary>
/// AdamW optimizer (Loshchilov &amp; Hutter, 2017): <see cref="Adam"/> with decoupled weight decay.
/// </summary>
/// <remarks>
/// Each step first shrinks parameters by <c>θ -= lr · weightDecay · θ</c> and then applies the
/// standard Adam update. Note that decay is applied to every parameter array passed in, including biases.
/// </remarks>
public sealed class AdamW : IOptimizer
{
    private readonly float _learningRate;
    private readonly float _beta1;
    private readonly float _beta2;
    private readonly float _epsilon;
    private readonly float _weightDecay;
    
    private sealed class State(int size)
    {
        public readonly float[] FirstMoment = new float[size];
        public readonly float[] SecondMoment = new float[size];
        public int Timestep;
    }

    private readonly ConditionalWeakTable<float[], State> _states = new();
    
    /// <param name="learningRate">Step size (α).</param>
    /// <param name="beta1">Exponential decay rate for the first-moment (mean) estimate.</param>
    /// <param name="beta2">Exponential decay rate for the second-moment (uncentered variance) estimate.</param>
    /// <param name="epsilon">Small constant added to the denominator for numerical stability.</param>
    /// <param name="weightDecay">Decoupled weight decay coefficient (λ).</param>
    public AdamW(
        float learningRate = 0.001f, 
        float beta1 = 0.9f, 
        float beta2 = 0.999f, 
        float epsilon = 1e-8f, 
        float weightDecay = 0.01f)
    {
        _learningRate = learningRate;
        _beta1 = beta1;
        _beta2 = beta2;
        _epsilon = epsilon;
        _weightDecay = weightDecay;
    }
    
    public void Update(float[] parameters, float[] gradients)
    {
        var state = _states.GetValue(parameters, key => new State(key.Length));
        state.Timestep++;

        float biasCorrection1 = 1f - MathF.Pow(_beta1, state.Timestep);
        float biasCorrection2 = 1f - MathF.Pow(_beta2, state.Timestep);

        for (int i = 0; i < parameters.Length; i++)
        {
            parameters[i] -= _learningRate * _weightDecay * parameters[i];

            state.FirstMoment[i] = _beta1 * state.FirstMoment[i] + (1f - _beta1) * gradients[i];
            state.SecondMoment[i] = _beta2 * state.SecondMoment[i] + (1f - _beta2) * gradients[i] * gradients[i];

            float mHat = state.FirstMoment[i] / biasCorrection1;
            float vHat = state.SecondMoment[i] / biasCorrection2;

            parameters[i] -= _learningRate * mHat / (MathF.Sqrt(vHat) + _epsilon);
        }
    }
}