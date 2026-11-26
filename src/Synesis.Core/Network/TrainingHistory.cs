namespace Synesis.Core.Network;

/// <summary>
/// The per-epoch loss values recorded by <see cref="NeuralNetwork.Train"/>.
/// </summary>
public sealed class TrainingHistory
{
    private readonly List<(int Epoch, float Loss)> _records = [];

    /// <summary>The recorded epochs in chronological order, each with its average training loss.</summary>
    public IReadOnlyList<(int Epoch, float Loss)> Records => _records;

    /// <summary>Appends the average loss for an epoch.</summary>
    public void RecordEpoch(int epoch, float loss) => _records.Add((epoch, loss));
}