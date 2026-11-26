namespace Synesis.Core.Layers;

/// <summary>
/// A layer that owns trainable parameters which can be exported and restored
/// (used by <see cref="Synesis.Core.Serialization.ModelSerializer"/>).
/// </summary>
public interface IParameterizedLayer
{
    /// <summary>
    /// Returns the layer's named parameter buffers. The arrays are the live buffers, not copies.
    /// </summary>
    IEnumerable<(string Name, float[] Values)> GetParameters();

    /// <summary>
    /// Overwrites the layer's parameters with the given values, keyed by the names returned from
    /// <see cref="GetParameters"/>.
    /// </summary>
    /// <exception cref="KeyNotFoundException">A required parameter name is missing.</exception>
    /// <exception cref="InvalidOperationException">A parameter array has the wrong length.</exception>
    void SetParameters(IReadOnlyDictionary<string, float[]> parameters);
}