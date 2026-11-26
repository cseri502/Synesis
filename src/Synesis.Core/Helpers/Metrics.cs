using System.Numerics.Tensors;

namespace Synesis.Core.Helpers;

/// <summary>
/// Evaluation metrics for model predictions.
/// </summary>
public static class Metrics
{
    /// <summary>
    /// Computes multi-class classification accuracy by comparing the arg-max of each prediction row
    /// with the arg-max of the corresponding (one-hot) target row.
    /// </summary>
    /// <param name="predictions">Scores, logits or probabilities of shape <c>[batch, classes]</c>.</param>
    /// <param name="targets">One-hot encoded targets of shape <c>[batch, classes]</c>.</param>
    /// <returns>The fraction of correctly classified samples, in <c>[0, 1]</c>.</returns>
    public static float Accuracy(Tensor<float> predictions, Tensor<float> targets)
    {
        int batchSize = (int)predictions.Lengths[0];
        int classCount = (int)predictions.Lengths[1];
        
        var predFlat = new float[batchSize * classCount];
        var targetFlat = new float[batchSize * classCount];
        predictions.FlattenTo(predFlat);
        targets.FlattenTo(targetFlat);

        int correct = 0;
        
        for (int b = 0; b < batchSize; b++)
        {
            int predictedClass = ArgMax(predFlat, b * classCount, classCount);
            int actualClass = ArgMax(targetFlat, b * classCount, classCount);

            if (predictedClass == actualClass)
                correct++;
        }

        return (float)correct / batchSize;
    }
    
    // Index (relative to offset) of the largest value in data[offset..offset+count); first wins on ties.
    private static int ArgMax(float[] data, int offset, int count)
    {
        int bestIndex = 0;
        float bestValue = data[offset];

        for (int i = 1; i < count; i++)
        {
            if (data[offset + i] > bestValue)
            {
                bestValue = data[offset + i];
                bestIndex = i;
            }
        }

        return bestIndex;
    }
}