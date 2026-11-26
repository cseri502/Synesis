using System.Text.Json;
using Synesis.Core.Layers;
using Synesis.Core.Network;

namespace Synesis.Core.Serialization;

/// <summary>
/// Saves and loads the trainable parameters of a <see cref="NeuralNetwork"/> as JSON.
/// </summary>
/// <remarks>
/// Only parameter values are stored, not the architecture. To load a model, first build a network
/// with the same layer stack (same order, types and sizes), then call <see cref="Load"/>.
/// The file contains one entry per layer; layers without parameters are stored as empty objects.
/// </remarks>
public static class ModelSerializer
{
    private sealed class SerializedModel
    {
        public List<Dictionary<string, float[]>> Layers { get; set; } = new();
    }
    
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    /// <summary>Writes the parameters of every <see cref="IParameterizedLayer"/> in <paramref name="network"/> to a JSON file.</summary>
    /// <param name="network">The network to save.</param>
    /// <param name="filePath">Destination file; overwritten if it exists.</param>
    public static void Save(NeuralNetwork network, string filePath)
    {
        var layers = network.Layers
            .Select(layer => layer is IParameterizedLayer parameterized 
                ? parameterized.GetParameters().ToDictionary(p => p.Name, p => p.Values)
                : new Dictionary<string, float[]>()
            ).ToList();
        
        var model = new SerializedModel() { Layers = layers };
        File.WriteAllText(filePath, JsonSerializer.Serialize(model, JsonOptions));
    }

    /// <summary>Loads parameters from a JSON file produced by <see cref="Save"/> into an existing network.</summary>
    /// <param name="network">A network with the same architecture as the one that was saved.</param>
    /// <param name="filePath">The JSON file to read.</param>
    /// <exception cref="InvalidDataException">
    /// The file cannot be deserialized, or its layer count differs from <paramref name="network"/>'s.
    /// </exception>
    /// <exception cref="InvalidOperationException">A parameter array has the wrong size for its layer.</exception>
    public static void Load(NeuralNetwork network, string filePath)
    {
        var json = File.ReadAllText(filePath);
        var model = JsonSerializer.Deserialize<SerializedModel>(json, JsonOptions) 
                    ?? throw new InvalidDataException("Could not deserialize model.");
        
        if (model.Layers.Count != network.Layers.Count)
            throw new InvalidDataException("Layer count mismatch.");

        for (int i = 0; i < network.Layers.Count; i++)
        {
            if (network.Layers[i] is IParameterizedLayer parameterized)
                parameterized.SetParameters(model.Layers[i]);
        }
    }
}